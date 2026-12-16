"""``ParallelExecutor``: the parallel kind. Pass 1 decides, ``settle`` applies.

A state with ``State.parallel`` applies several tools at once, or starts several runs, and joins
them in one record.
Pass 1 (and the arrival in the state) only DECIDES, as the call kind does: it refuses the whole
state with a FINAL ``failed`` record when no tool source exists or a ``map`` has no list (or a
list over ``PARALLEL_MAX_BRANCHES``), else it writes the ``running`` record
``{status, state, mode: parallel}`` as handler-only turn data, which rolls back with the turn.
It resolves no tool and judges no branch and no approval: ``settle``
(``engine/api/parallel_run.py``) derives every branch again from the parent's own definition and
context with ``branch_plan``, the one derivation, and decides there.

Interface contract:

- ``PARALLEL_MODE``: the ``mode`` of the running record.
- ``parallel_problem(config, data, source, *, runs=False)``: the reason the WHOLE state cannot
  run (no tool ``source`` and not *runs*: ``unknown_target``; a ``map`` whose ``over`` key is no
  list or holds more than ``PARALLEL_MAX_BRANCHES`` items: ``inputs_missing``), else ``None``.
  Never raises.
- ``applications(config, data)``: ``(application, view, chooser)`` per branch in order: the branch
  or the ``map``, the data its inputs read and the mapping its ``choose`` reads its key from. Only
  for a state with no ``parallel_problem`` of its ``map``.
- ``has_run_branch(config, data, resolver, conversation_id)``: whether any branch starts a RUN:
  an inline ``graph``, or a chosen target *resolver* answers with a frame. ``False`` for a
  ``map`` with no usable list. Never raises.
- ``branch_plan(config, data, resolver, tools, *, conversation_id)``: a ``Plan`` (the tool
  ``source``, one ``Branch`` per branch in order and, when the state declares an ``aggregate``,
  that tool as a ``Branch`` with no inputs: they are the entries, known after the join) or the
  ``Reason`` of ``parallel_problem``; an ``aggregate`` that is no tool (a name that is no tool,
  two things of one name or a frame) is ``unknown_target`` for the WHOLE state, so no branch runs.
  A ``Branch`` holds the resolved ``target``, its ``primitive``, its ``inputs`` (private deep
  copies) and, when it cannot run, ``reason`` (``unknown_target`` for no target, a name that is
  no tool, two things of one name or a frame; ``inputs_missing`` for a missing input or one the
  tool's parameters refuse); the others run regardless. A ``map`` reads each item as ``item`` in
  the input expressions, and a ``choose`` reads its ``key`` from the item. Never raises for a
  bad branch; with ``copy_values`` it raises what ``copy.deepcopy`` raises.
- ``ParallelExecutor``: Pass 1 as ``CallExecutor``'s (skip-if-set for a record that belongs to
  the state, a decision on arrival) with the parallel decision; it serves no frame request.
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
    FSMError,
    FSMInstance,
    ParallelStateConfig,
    State,
)
from fsm_llm.core.definitions.limits import PARALLEL_ITEM_NAME, PARALLEL_MAX_BRANCHES
from fsm_llm.core.definitions.results import form_record
from fsm_llm.core.names import NameCollisionError

from .base import AsyncExecutor
from .call_inputs import call_inputs
from .call_records import chosen_target, commit_arrival, record_belongs, record_response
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
    """One branch derived from the definition and the context (see the module contract)."""

    target: str | None
    primitive: ResolvedPrimitive | None
    inputs: dict[str, Any] | None
    reason: Reason | None = None


@dataclass(frozen=True)
class Plan:
    """The tool ``source`` the branches run on, the branches in declared order and the resolved
    ``aggregate`` tool (``None`` when the state declares none)."""

    source: ToolSource
    branches: list[Branch]
    aggregate: Branch | None = None


class JoinTally:
    """Counts the ``ok`` outcomes of a fan-out and says when its join is met.

    Interface contract: ``JoinTally(needed)`` with ``needed`` the number of ``ok`` outcomes that
    meet the join (``None``: never met early, the ``all`` join); ``record()`` is called by each
    branch that ended ``ok``, from any thread; ``met`` is true once ``needed`` were recorded.
    Thread safe; never raises.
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
    """Why the whole state cannot run, or ``None`` (see the module contract)."""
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
    """Each call with the data its inputs read and the mapping its ``choose`` key is read from."""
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
    """Whether any branch of the state starts a run (see the module contract)."""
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
    """Derive every branch of a parallel state (see the module contract)."""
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


class ParallelExecutor(AsyncExecutor):
    """The parallel kind: Pass 1 writes the request or the refusal of the whole state."""

    # Why False: the record is the one typed result of the state, committed as is (see CallExecutor).
    cleans_extracted = False
    kind = "parallel"

    async def aextract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        config = _config_of(state)
        data = instance.context.data
        if record_belongs(data.get(config.result_key), state.id):
            response = DataExtractionResponse(extracted_data={}, confidence=1.0)
        else:
            response = _decide(pipeline, data, state, config, conversation_id)
        instance.last_extraction_response = response
        return response

    async def aafter_transition(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        extraction_response: DataExtractionResponse,
        previous_state: str | None,
        new_state: State,
    ) -> None:
        """Decide ON ARRIVAL, as ``CallExecutor`` does, so the end-of-entry ``settle`` applies
        the request in the turn that entered the state."""
        config = _config_of(new_state)
        data = instance.context.data
        if record_belongs(data.get(config.result_key), new_state.id):
            return
        decided = _decide(pipeline, data, new_state, config, conversation_id)
        commit_arrival(pipeline, instance, decided.extracted_data, new_state.id)


def _config_of(state: State) -> ParallelStateConfig:
    if state.parallel is None:
        raise FSMError(
            f"ParallelExecutor needs a state with a parallel config; state "
            f"'{state.id}' has none"
        )
    return state.parallel


def _decide(
    pipeline: _PipelineServices,
    data: Mapping[str, Any],
    state: State,
    config: ParallelStateConfig,
    conversation_id: str,
) -> DataExtractionResponse:
    resolver, tools = pipeline.scope_for(conversation_id)
    source = tool_source(resolver, tools)
    runs = source is None and has_run_branch(config, data, resolver, conversation_id)
    problem = parallel_problem(config, data, source, runs=runs)
    status, reason = (
        (Status.RUNNING, None) if problem is None else (Status.FAILED, problem)
    )
    return record_response(
        config.result_key,
        form_record(state.id, status, reason, mode=PARALLEL_MODE),
    )
