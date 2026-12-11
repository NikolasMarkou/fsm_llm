"""Arrival effects of ``MessagePipeline`` (``ArrivalMixin``): what happens when a state is
entered.

A state of definition schema 5.0 may carry ``clear`` (keys dropped on entry) and ``set`` (keys
written from JsonLogic expressions), and the engine keeps a per-state visit counter that a gate
or a ``set`` expression reads as ``visits.<state_id>``.

Interface contract:

- ``apply_arrival(instance, conversation_id)`` runs the effects of the state the instance is in
  NOW, in one fixed order: ``clear``, ``set``, then the visit increment. The ``set``
  expressions are evaluated in definition order by the one evaluator ``core.expressions`` over
  the merged context data plus the ``visits`` overlay, so a later expression sees an earlier
  one's value and the counts as they were BEFORE this arrival. Callers: the state transition of
  a turn (inside its rollback) and the start of a conversation (``FSMManager``, for the initial
  state, never for a restore, ``fork`` or ``resume``). Raises ``TransitionEvaluationError``
  when an expression cannot be evaluated or a write is refused (an internal, reserved or
  secret-looking key, a secret-looking value), and whatever a failing CONTEXT_UPDATE handler
  raises; the caller rolls its snapshot back, so a failed arrival is a failed transition.
  Every expression is evaluated before the first write, so a failing one writes nothing.
- An expression that evaluates to ``None`` drops its key (``None`` is "unset", as in a handler
  delta); a written value is a deep copy, never the object another key holds; CONTEXT_UPDATE
  handlers run once for the keys the effects wrote or dropped; the counter is kept only for a
  definition that reads it (``definition_counts_visits``), under the internal key ``_visits``.
- ``blank_stale_record(instance, conversation_id)``: a ``call``, ``parallel``, ``wait`` or ``llm``
  state entered by a TRANSITION starts a new call (a wait state waits again). The record the state itself stamped on an earlier visit is set
  to ``None`` IN PLACE (the key keeps its slot, so a prompt that shows the context keeps its
  bytes; no handler is told: it is a framework key), so the executor decides again (an llm
  state asks the model again) and ``settle`` applies the call again. The state transition calls
  it AFTER the POST_TRANSITION handlers, so a handler that already cleared the key leaves
  nothing to blank. A record of another state, an unstamped one and a record met by a turn
  that begins in the state (a start, a restore, a fork) are untouched. The visit counter is not
  read.
"""

from __future__ import annotations

import copy
from typing import Any

from fsm_llm.constants import (
    CONTEXT_KEY_VISITS,
    CONTEXT_KEY_VISITS_INTERNAL,
    PROVENANCE_METADATA_KEY,
    RESERVED_CONTEXT_KEYS,
    RESERVED_PUBLIC_CONTEXT_KEYS,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.context import commit_with_key_rollback
from fsm_llm.core.definitions import FSMInstance, State, TransitionEvaluationError
from fsm_llm.core.definitions.arrival import definition_counts_visits, visit_overlay
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.core.state_kinds import StateKindName, kind_of
from fsm_llm.engine.kinds.call_records import is_own_record
from fsm_llm.handlers import HandlerTiming
from fsm_llm.logging import logger

from .surface import _PipelineSurface

_NOTHING = object()


def _refuse_unsafe(state: State, key: str, value: Any = _NOTHING) -> None:
    """Raise unless *key* (and *value*, when given) may be written or dropped by an arrival.

    The loader already refuses these names; this is the run-time guard, so a state built around
    the loader (``model_construct``, a mutated definition) cannot reach an internal key (an
    approval-looking one such as ``_approval_granted`` included), a reserved name or a
    secret-looking entry.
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


class ArrivalMixin(_PipelineSurface):
    """``clear``, ``set`` and the visit counter of the state an instance has just entered."""

    def blank_stale_record(self, instance: FSMInstance, conversation_id: str) -> None:
        """Start a new call: blank the record that the call, parallel, wait or llm state *instance* is in now stamped
        on an earlier visit (see the module docstring). A state of another kind, no record and a
        record with no stamp or another state's are left alone. Never raises for a loaded state.
        """
        state = self.get_state(instance, conversation_id)
        spec = kind_of(state)
        if spec.name not in (
            StateKindName.CALL.value,
            StateKindName.PARALLEL.value,
            StateKindName.WAIT.value,
            StateKindName.LLM.value,
        ):
            return
        key = spec.result_key(state)
        data = instance.context.data
        if key is None or not is_own_record(data.get(key), state.id):
            return
        # In place, never popped and re-added: the key keeps its slot in the context (D-012).
        data[key] = None
        provenance = instance.context.metadata.get(PROVENANCE_METADATA_KEY)
        if provenance is not None:
            provenance.pop(key, None)

    def apply_arrival(self, instance: FSMInstance, conversation_id: str) -> None:
        """Apply the arrival effects of the current state of *instance* (see the module doc)."""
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
        touched = {*dropped, *committed}
        if touched:
            log = logger.bind(conversation_id=conversation_id)
            commit_with_key_rollback(
                context,
                committed,
                lambda: self.execute_handlers(
                    instance,
                    HandlerTiming.CONTEXT_UPDATE,
                    current_state=instance.current_state,
                    updated_keys=set(touched),
                ),
                lambda error: log.warning(
                    f"CONTEXT_UPDATE handler failed ({type(error).__name__}: {error}), "
                    f"rolling back the arrival writes of state '{state.id}'"
                ),
            )

        # 3. The visit counter (copy-on-write: a snapshot someone holds never changes).
        if counting:
            counts = dict(visit_overlay(data))
            counts[state.id] = counts.get(state.id, 0) + 1
            data[CONTEXT_KEY_VISITS_INTERNAL] = counts
