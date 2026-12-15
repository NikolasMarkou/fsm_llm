"""The pop side of ``settle``: what a popped child leaves for its parent.

``settle`` (``calls.py``) decides WHEN to pop; this module holds what it reads and merges at
that moment.

Interface contract (every function is private to the package, called only by ``calls.py``):

- ``_pushed_target(api, child, parent, target) -> ResolvedTarget | None``: what settle pushed
  as ``child`` (the mark kept at the push, else the target derived again from the parent),
  ``None`` when it cannot be proven.
- ``_child_view(api, child, state_id, *, ended, spent) -> ChildView``: the child frame as an
  executor may see it (copies and plain values only).
- ``_outcome(...) -> dict[str, Any]``: the context the pop merges into the parent (the returns
  only on ``ok``, and the final record under the result key). The status is that of the
  child's terminal ``result`` when it declares ``failed`` or ``aborted``.
- ``_handler_written(definition)`` and ``_mapped_returns(...)``: the tolerant merge of a
  target's own output map.

Nothing here raises for a bad record: a missing return is ``failed/return_keys_missing`` and a
spent budget ``aborted/budget_spent``, both as data in the returned context.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import has_internal_prefix, is_forbidden_context_entry
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    CallStateConfig,
    FSMDefinition,
    fsm_id_of,
    handler_only_names,
)
from fsm_llm.core.definitions.results import last_failure_reason
from fsm_llm.engine.kinds.call_records import chosen_target, final_record
from fsm_llm.engine.kinds.frames import ANSWER_OUTPUT
from fsm_llm.engine.kinds.requests import ChildView
from fsm_llm.engine.kinds.targets import ResolvedTarget
from fsm_llm.logging import logger

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface


def _pushed_target(
    api: _ApiSurface,
    child: FSMStackFrame,
    parent: FSMStackFrame,
    target: str | None,
) -> ResolvedTarget | None:
    """What settle pushed as ``child``: the object kept at the push, else the target derived AGAIN
    from the parent's own state and kept only when its definition is the one the child frame runs
    (``fsm_id`` equal). Never read from the record.
    """
    with api._stack_lock:
        kept = api._call_marks.pushed.get(child.conversation_id)
    if kept is not None or target is None or api._targets is None:
        return kept
    again = api._targets.resolve_target(target, conversation_id=parent.conversation_id)
    if again is not None and fsm_id_of(again.definition) == child.fsm_id:
        return again
    return None


def _child_view(
    api: _ApiSurface,
    child: FSMStackFrame,
    state_id: str,
    *,
    ended: bool,
    spent: str | None,
) -> ChildView:
    """The child frame as an executor may see it: copies and plain values only. The provider-error
    count comes from the reader taken at the push (``0`` for an executor that did not ask for
    one, or after a restart that lost it). The event-log signals are read ONCE, only when the
    child ended or spent its budget (``None`` otherwise, with the log off, and after a restart or
    a fork that lost the reader).
    """
    with api._stack_lock:
        reader = api._call_marks.errors.get(child.conversation_id)
        watch = (
            api._call_marks.signals.get(child.conversation_id)
            if ended or spent is not None
            else None
        )
    errors = 0
    if reader is not None:
        try:
            errors = reader()
        except Exception:  # the reader falls back by itself; a fault here is no outage
            errors = 0
    return ChildView(
        conversation_id=child.conversation_id,
        fsm_id=child.fsm_id,
        state_id=state_id,
        data=api.fsm_manager.copy_raw_context_data(child.conversation_id) or {},
        ended=ended,
        spent=spent,
        steps=api.fsm_manager.turn_budget_steps(child.conversation_id),
        errors=errors,
        signals=None if watch is None else watch(),
    )


def _outcome(
    api: _ApiSurface,
    child: FSMStackFrame,
    state_id: str,
    config: CallStateConfig,
    pushed: ResolvedTarget | None,
    parent_data: dict[str, Any],
    *,
    ended: bool,
    parent_definition: FSMDefinition,
) -> dict[str, Any]:
    """What the pop merges into the parent: the declared returns (only on ``ok``) and the final
    record under the result key. The target is re-derived from the parent's own state and the
    identities are those of what was pushed (``pushed``, ``None`` when unproven), never the
    record's."""
    target = chosen_target(config, parent_data)
    template = None if pushed is None else pushed.template_identity
    instance = None if pushed is None else pushed.instance_identity

    def settled(status: Status, reason: Reason | None) -> dict[str, Any]:
        return {
            config.result_key: final_record(
                state_id, status, reason, target, template, instance
            )
        }

    if not ended:  # the budget of the frame is spent: partial results are dropped
        return settled(Status.ABORTED, Reason.BUDGET_SPENT)
    # a child that ended in a state whose declared result is a failure is no success: its
    # status is the call's and nothing is merged
    peek = api.fsm_manager.peek_turn(child.conversation_id)
    state = None if peek is None else child.fsm_definition.states.get(peek[0])
    terminal = None if state is None else state.result
    child_data = api.fsm_manager.copy_raw_context_data(child.conversation_id) or {}
    if terminal is not None and terminal.status in (Status.FAILED, Status.ABORTED):
        # a terminal result is static: the step of the child that failed gives the reason
        ended_in = "" if peek is None else peek[0]
        entered_from = [
            sid
            for sid, source in child.fsm_definition.states.items()
            if any(edge.target_state == ended_in for edge in source.transitions)
        ]
        return settled(
            terminal.status,
            terminal.reason
            or last_failure_reason(child_data, entered_from=entered_from),
        )
    merged: dict[str, Any] = {}
    if config.returns:
        for parent_key, child_key in config.returns.items():
            # DECISION plan-2026-12-14T200021-f5f132be/D-008
            # Every target has one output `answer`, whatever key its document keeps it in: the
            # DECLARED answer key of the target (a strategy's solution, else an output named
            # `answer`, else the first declared output) wins over a child key that happens to be
            # named `answer` (an author key, a model extraction). Do NOT read `answer` first and the
            # declared key after: a child with its own `answer` replaced a strategy's solution.
            if child_key == ANSWER_OUTPUT and pushed is not None and pushed.answer_key:
                child_key = pushed.answer_key
            value = child_data.get(child_key)
            # a transcript (the one internal return) is written by a tool, never by a child frame
            if value is None or has_internal_prefix(parent_key):
                return settled(Status.FAILED, Reason.RETURN_KEYS_MISSING)
            merged[parent_key] = value
    elif pushed is not None and pushed.returns:
        merged = _mapped_returns(
            state_id,
            config,
            pushed.returns,
            child_data,
            handler_only_names(parent_definition),
            _handler_written(child.fsm_definition),
        )
    elif pushed is None:
        logger.warning(
            f"Call state '{state_id}' ended a child whose target cannot be proven (no mark "
            "and the registry answers another definition): its own output map is unknown, "
            "nothing is merged"
        )
    return {**merged, **settled(Status.OK, None)}


def _handler_written(definition: FSMDefinition) -> frozenset[str]:
    """The ``handler_only_keys`` of *definition* that no ``classification_extractions`` entry
    names: the listed keys only a handler (never a model) can write. A listed key stays
    classifiable, so a classified one is a model's value like any other.
    """
    classified = {
        extraction.field_name
        for state in definition.states.values()
        for extraction in state.classification_extractions or ()
    }
    return frozenset(definition.handler_only_keys) - classified


# DECISION plan-2026-11-23T122249-baa37f40/D-044
# The output map of a target is a second road to the merge that the loader refuses for a declared
# `returns` (`kind_call.check_result_edges` rule 3): a parent key the parent owns (its
# `handler_only_keys` or any result key, `handler_only_names`) takes a child value only when the
# CHILD wrote it by a handler. Do NOT drop the rule (a user strategy document could write
# `hybrid_loop_count` or `validation_result` from its model's reply) and do NOT widen the
# exception to every child key the child lists as handler-only (a listed key stays classifiable,
# so a model can still write it: `_handler_written`).
def _mapped_returns(
    state_id: str,
    config: CallStateConfig,
    mapping: Mapping[str, str],
    child_data: Mapping[str, Any],
    parent_owned: frozenset[str],
    child_handler_written: frozenset[str],
) -> dict[str, Any]:
    """The tolerant merge of the target's own output map: every non-None child value under its
    parent key. A parent key that is internal-prefixed, a secret-looking entry, the call's own
    result key, or one the parent owns (``parent_owned``) with a child key no handler wrote
    (``child_handler_written``) is dropped with one WARNING per key (the map is registry text,
    never an engine key); a key the child never wrote is simply absent.
    """
    merged: dict[str, Any] = {}
    for parent_key, child_key in mapping.items():
        value = child_data.get(child_key)
        if value is None:
            continue
        if (
            parent_key == config.result_key
            or has_internal_prefix(parent_key)
            or is_forbidden_context_entry(parent_key, value)
            or (parent_key in parent_owned and child_key not in child_handler_written)
        ):
            logger.warning(
                f"Call state '{state_id}': the output map of the target names "
                f"'{parent_key}', which is never merged into a parent context"
            )
            continue
        merged[parent_key] = value
    return merged
