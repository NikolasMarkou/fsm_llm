"""``ParallelExecutor``: the parallel kind. Pass 1 decides, ``settle`` applies.

A state with ``State.parallel`` applies several tools at once, or starts several runs, and joins
them in one record. As for the call kind (``call.py``), Pass 1 and the arrival only DECIDE: a
FINAL ``failed`` record for the whole state (``parallel_problem``), else the ``running`` record
``{status, state, mode: parallel}``. They resolve no tool and judge no branch and no approval:
``settle`` (``engine/api/parallel_run.py``) derives every branch again with ``branch_plan``,
the one derivation, and decides there.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    CallApplication,
    DataExtractionResponse,
    FSMInstance,
    ParallelStateConfig,
    State,
)
from fsm_llm.core.definitions.limits import PARALLEL_ITEM_NAME, PARALLEL_MAX_BRANCHES
from fsm_llm.core.definitions.results import form_record
from fsm_llm.core.names import NameCollisionError

from .base import RecordExecutor
from .call_inputs import call_inputs
from .call_records import chosen_target, record_response
from .primitives import (
    ToolSource,
    primitive_input_problem,
    primitive_or_none,
    tool_source,
)
from .services import _PipelineServices
from .targets import ResolvedPrimitive, TargetResolver

__all__ = [
    "PARALLEL_MODE",
    "Branch",
    "JoinTally",
    "ParallelExecutor",
    "Plan",
    "applications",
    "branch_plan",
    "has_run_branch",
    "parallel_problem",
]

#: The ``mode`` of the ``running`` record of a parallel state.
PARALLEL_MODE = "parallel"


@dataclass(frozen=True)
class Branch:
    """One branch derived from the definition and the context.

    ``inputs`` are private deep copies. ``reason`` is set when the branch cannot run:
    ``unknown_target`` (no target, a name that is no tool, two things of one name or a
    frame) or ``inputs_missing`` (a missing input, or one the tool's parameters refuse).
    The other branches run regardless.
    """

    target: str | None
    primitive: ResolvedPrimitive | None
    inputs: dict[str, Any] | None
    reason: Reason | None = None


@dataclass(frozen=True)
class Plan:
    """The tool ``source`` the branches run on, the branches in declared order and the resolved
    ``aggregate`` tool (``None`` when the state declares none). The aggregate has no inputs:
    they are the entries, known after the join."""

    source: ToolSource
    branches: list[Branch]
    aggregate: Branch | None = None


class JoinTally:
    """Counts the ``ok`` outcomes of a fan-out and says when its join is met.

    ``needed`` is the number of ``ok`` outcomes that meet the join (``None``: never met early,
    the ``all`` join). ``record()`` is called by each branch that ended ``ok``, from any
    thread.
    """

    def __init__(self, needed: int | None) -> None:
        self._needed = needed
        self._ok = 0
        self._lock = threading.Lock()

    def record(self) -> None:
        with self._lock:
            self._ok += 1

    @property
    def met(self) -> bool:
        with self._lock:
            return self._needed is not None and self._ok >= self._needed


def parallel_problem(
    config: ParallelStateConfig,
    data: Mapping[str, Any],
    source: ToolSource | None,
    *,
    runs: bool = False,
) -> Reason | None:
    """Why the WHOLE state cannot run, or ``None``.

    ``unknown_target`` for no tool ``source`` (unless *runs*: the branches are runs);
    ``inputs_missing`` for a ``map`` whose ``over`` key is no list or holds more than
    ``PARALLEL_MAX_BRANCHES`` items.
    """
    if source is None and not runs:
        return Reason.UNKNOWN_TARGET
    if config.map is not None:
        items = data.get(config.map.over)
        if not isinstance(items, list) or len(items) > PARALLEL_MAX_BRANCHES:
            return Reason.INPUTS_MISSING
    return None


def applications(
    config: ParallelStateConfig, data: Mapping[str, Any]
) -> list[tuple[CallApplication, Mapping[str, Any], Mapping[str, Any]]]:
    """Each call with the data its inputs read and the mapping its ``choose`` key is read from.

    A ``map`` reads each item as ``item`` in the input expressions and its ``choose`` reads
    its key from the item. Only for a state with no ``parallel_problem`` of its ``map``.
    """
    if config.map is None:
        return [(branch, data, data) for branch in config.branches or ()]
    return [
        (
            config.map,
            {**data, PARALLEL_ITEM_NAME: item},
            item if isinstance(item, Mapping) else {},
        )
        for item in data[config.map.over]
    ]


def has_run_branch(
    config: ParallelStateConfig,
    data: Mapping[str, Any],
    resolver: TargetResolver | None,
    conversation_id: str,
) -> bool:
    """Whether any branch of the state starts a RUN: an inline ``graph``, or a chosen target
    *resolver* answers with a frame. ``False`` for a ``map`` with no usable list."""
    if parallel_problem(config, data, None, runs=True) is not None:
        return False
    for application, _view, chooser in applications(config, data):
        if getattr(application, "graph", None) is not None:
            return True
        target = chosen_target(application, chooser)
        if resolver is None or target is None:
            continue
        try:
            if resolver.resolve_target(target, conversation_id=conversation_id):
                return True
        except NameCollisionError:  # one name, two things: a failed entry, never a run
            continue
    return False


def branch_plan(
    config: ParallelStateConfig,
    data: Mapping[str, Any],
    resolver: TargetResolver | None,
    tools: ToolSource | None,
    *,
    conversation_id: str,
) -> Plan | Reason:
    """Derive every branch of a parallel state: a ``Plan``, or the ``Reason`` the whole state
    cannot run.

    The ONE derivation, read by ``settle``. An ``aggregate`` that is no tool is
    ``unknown_target`` for the WHOLE state, so no branch runs. A branch that cannot run is a
    ``Branch`` with a ``reason``, never an exception.
    """
    source = tool_source(resolver, tools)
    if source is None:
        return Reason.UNKNOWN_TARGET
    problem = parallel_problem(config, data, source)
    if problem is not None:
        return problem
    branches = []
    for application, view, chooser in applications(config, data):
        target = chosen_target(application, chooser)
        primitive = (
            None
            if target is None
            else primitive_or_none(
                resolver, tools, target, conversation_id=conversation_id
            )
        )
        if primitive is None or target is None:
            branches.append(Branch(target, None, None, Reason.UNKNOWN_TARGET))
            continue
        inputs = call_inputs(application, view, copy_values=True)
        if inputs is None or primitive_input_problem(source, target, inputs):
            branches.append(Branch(target, primitive, None, Reason.INPUTS_MISSING))
        else:
            branches.append(Branch(target, primitive, inputs))
    aggregate = None
    if config.aggregate is not None:
        found = primitive_or_none(
            resolver, tools, config.aggregate, conversation_id=conversation_id
        )
        if found is None:
            return Reason.UNKNOWN_TARGET
        aggregate = Branch(config.aggregate, found, None)
    return Plan(source, branches, aggregate)


class ParallelExecutor(RecordExecutor):
    """The parallel kind: Pass 1 writes the request or the refusal of the whole state."""

    kind = _field = "parallel"
    _who = "ParallelExecutor"

    def _decide(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        conversation_id: str,
        state: State,
        config: ParallelStateConfig,
    ) -> DataExtractionResponse:
        data = instance.context.data
        resolver, tools = pipeline.scope_for(conversation_id)
        source = tool_source(resolver, tools)
        runs = source is None and has_run_branch(
            config, data, resolver, conversation_id
        )
        problem = parallel_problem(config, data, source, runs=runs)
        status, reason = (
            (Status.RUNNING, None) if problem is None else (Status.FAILED, problem)
        )
        return record_response(
            config.result_key,
            form_record(state.id, status, reason, mode=PARALLEL_MODE),
        )
