"""Arrival effects of ``MessagePipeline`` (``ArrivalMixin``): what happens when a state is
entered.

A state may carry ``clear`` (keys dropped on entry) and ``set`` (keys written from JsonLogic
expressions), and the engine keeps a per-state visit counter that a gate or a ``set``
expression reads as ``visits.<state_id>``. The effects run on a transition (inside its
rollback) and for the initial state at the start of a conversation, never at a restore,
``fork`` or ``resume``. ``ended_result`` is the other end: what the ``result`` of a terminal
state says of the finished run.
"""

from __future__ import annotations

import copy
from collections.abc import Collection
from typing import Any

from fsm_llm.constants import (
    CONTEXT_KEY_LAST_REPLY,
    CONTEXT_KEY_VISITS,
    CONTEXT_KEY_VISITS_INTERNAL,
    PROVENANCE_METADATA_KEY,
    RESERVED_CONTEXT_KEYS,
    RESERVED_PUBLIC_CONTEXT_KEYS,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    CONTEXT_KEY_CUT_OFF,
    ComputedResult,
    FSMInstance,
    State,
    StateResult,
    TransitionEvaluationError,
)
from fsm_llm.core.definitions.arrival import definition_counts_visits, visit_overlay
from fsm_llm.core.definitions.results import last_failure_reason
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.core.state_kinds import CALL, LLM, PARALLEL, WAIT, kind_of
from fsm_llm.engine.kinds.call_records import is_own_record
from fsm_llm.logging import logger

from .surface import _PipelineSurface

_NOTHING = object()
_FAILURES = (Status.FAILED, Status.ABORTED)


def _refuse_unsafe(state: State, key: str, value: Any = _NOTHING) -> None:
    """Raise unless *key* (and *value*, when given) may be written or dropped by an arrival.

    The loader already refuses these names; this is the run-time guard, so a state built around
    the loader cannot reach an internal key (``_approval_granted`` included), a reserved name
    or a secret-looking entry.
    """
    unsafe = (
        has_internal_prefix(key)
        or key in RESERVED_CONTEXT_KEYS
        or key in RESERVED_PUBLIC_CONTEXT_KEYS
        or (value is not _NOTHING and is_forbidden_context_entry(key, value))
    )
    if unsafe:
        raise TransitionEvaluationError(
            f"State '{state.id}': an arrival may not write or drop {key!r} "
            "(an internal, reserved or secret-looking entry)",
            state_id=state.id,
        )


def _last_reply(instance: FSMInstance) -> dict[str, Any]:
    """The ``last_reply`` overlay: whether the last reply has ``text``, whether it was ``cut``
    at ``max_tokens``, and the extracted ``fields`` whose last extraction was cut."""
    record = instance.context.data.get(CONTEXT_KEY_CUT_OFF) or {}
    said = instance.last_response_generation
    if said is not None:
        text = said.message
    else:
        history = instance.context.conversation.exchanges
        text = next((e["system"] for e in reversed(history) if "system" in e), "")
    return {
        "text": bool(text.strip()),
        "cut": record.get("reply") is True,
        "fields": list(record.get("fields", [])),
    }


# The one reader of `State.result`: a computed verdict that cannot be read is a failure, never `ok` and never an exception.
def ended_result(
    state: State, instance: FSMInstance, entered_from: Collection[str]
) -> StateResult | None:
    """The outcome the terminal *state* gives the run of *instance*, in literals.

    A computed ``status`` or ``reason`` is evaluated over the context, ``visits`` and
    ``last_reply``, so call it after the reply of the state. An expression that raises or
    yields no end status (``ok``, ``failed``, ``aborted``) or no ``Reason`` (null is none)
    gives ``failed/unexpected_error`` and one WARNING. A failure with no reason takes that of
    the failed form record, the one of a state of *entered_from* first. Read once per run
    and kept on *instance*. Never raises.
    """
    if instance.ended_result is None:
        instance.ended_result = _read_result(state, instance, entered_from)
    return instance.ended_result


def _read_result(
    state: State, instance: FSMInstance, entered_from: Collection[str]
) -> StateResult | None:
    declared = state.result
    if isinstance(declared, ComputedResult):
        declared = _computed(state, declared, instance)
    if declared is None or declared.reason or declared.status not in _FAILURES:
        return declared
    reason = last_failure_reason(instance.context.data, entered_from=entered_from)
    return StateResult(status=declared.status, reason=reason)


def _computed(
    state: State, declared: ComputedResult, instance: FSMInstance
) -> StateResult:
    """The literals the expressions of *declared* give now; a blank text reads as missing."""
    found: dict[str, Any] = {"status": declared.status, "reason": declared.reason}
    try:
        merged = instance.context.get_merged_data()
        # a blank text is no result: whitespace would else read as an answer
        data = {
            key: value
            for key, value in merged.items()
            if not isinstance(value, str) or value.strip()
        }
        data[CONTEXT_KEY_VISITS] = visit_overlay(data)
        data[CONTEXT_KEY_LAST_REPLY] = _last_reply(instance)
        for name, expression in declared.expressions.items():
            found[name] = evaluate_logic(expression, data)
        status = Status(found["status"])
        if status not in (Status.OK, *_FAILURES):
            raise ValueError("not an end status")
        reason = None if found["reason"] is None else Reason(found["reason"])
    except Exception as error:
        logger.warning(
            f"State '{state.id}': its result cannot be read ({type(error).__name__}); "
            "the run counts as failed"
        )
        return StateResult(status=Status.FAILED, reason=Reason.UNEXPECTED_ERROR)
    return StateResult(status=status, reason=reason)


class ArrivalMixin(_PipelineSurface):
    """``clear``, ``set`` and the visit counter of the state an instance has just entered."""

    def blank_stale_record(self, instance: FSMInstance, conversation_id: str) -> None:
        """Start a new call: blank the record that the call, parallel, wait or llm state
        *instance* is in now stamped on an earlier visit.

        The record is set to ``None`` IN PLACE (the key keeps its slot),
        so the executor decides again and ``settle`` applies the call again. A record of another state, an unstamped one and a record met
        by a turn that begins in the state (a start, a restore, a fork) are untouched.
        """
        state = self.get_state(instance, conversation_id)
        spec = kind_of(state)
        if spec.name not in (
            CALL.name,
            PARALLEL.name,
            WAIT.name,
            LLM.name,
        ):
            return
        key = spec.result_key(state)
        data = instance.context.data
        if key is None or not is_own_record(data.get(key), state.id):
            return
        # In place, never popped and re-added: the key keeps its slot in the context.
        data[key] = None
        provenance = instance.context.metadata.get(PROVENANCE_METADATA_KEY)
        if provenance is not None:
            provenance.pop(key, None)

    def apply_arrival(self, instance: FSMInstance, conversation_id: str) -> None:
        """Apply the arrival effects of the current state of *instance*: ``clear``, ``set``,
        then the visit increment.

        The ``set`` expressions are evaluated in definition order over the merged context data
        plus the ``visits`` overlay, so a later one sees an earlier one's value and the counts
        as they were BEFORE this arrival. Every expression is evaluated before the first write,
        so a failing one writes nothing. An expression that yields ``None`` drops its key; a
        written value is a deep copy. The counter is kept only for a definition that reads it.

        Raises ``TransitionEvaluationError`` when an expression cannot be evaluated or a write
        is refused; the caller rolls its snapshot back, so a failed arrival is a failed
        transition.
        """
        definition = self.fsm_resolver(instance.fsm_id)
        state = self.get_state(instance, conversation_id)
        counting = definition_counts_visits(definition)
        if not (state.clear or state.set or counting):
            return

        context = instance.context
        data = context.data
        dropped: list[str] = []
        committed: dict[str, Any] = {}

        # 1. Decide every effect before the first write, on a working copy of the data.
        working = context.get_merged_data()
        for key in state.clear or ():
            _refuse_unsafe(state, key)
            working.pop(key, None)
            if key in data:
                dropped.append(key)
        if state.set:
            working[CONTEXT_KEY_VISITS] = visit_overlay(working)
            for key, expression in state.set.items():
                try:
                    value = copy.deepcopy(evaluate_logic(expression, working))
                except Exception as error:  # the evaluator's own bound or a bad operand
                    raise TransitionEvaluationError(
                        f"State '{state.id}': the set expression of {key!r} failed "
                        f"({type(error).__name__}: {error})",
                        state_id=state.id,
                    ) from error
                _refuse_unsafe(state, key, value)
                if value is None:
                    working.pop(key, None)
                    committed.pop(key, None)
                    if key in data and key not in dropped:
                        dropped.append(key)
                else:
                    working[key] = value
                    committed[key] = value

        # 2. Write: drop first, then the values (a key cleared and set again ends up set).
        provenance = context.metadata.get(PROVENANCE_METADATA_KEY)
        for key in dropped:
            data.pop(key, None)
            if provenance is not None:
                provenance.pop(key, None)
        context.update(committed)

        # 3. The visit counter (copy-on-write: a snapshot someone holds never changes).
        if counting:
            counts = dict(visit_overlay(data))
            counts[state.id] = counts.get(state.id, 0) + 1
            data[CONTEXT_KEY_VISITS_INTERNAL] = counts
