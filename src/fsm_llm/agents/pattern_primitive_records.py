"""The call records of the private primitives of a graph pattern."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fsm_llm.agents.pattern_chain import raw_context
from fsm_llm.agents.pattern_primitives import (
    _PRIMITIVES,
    NATIVE_FORCED_TOOL,
    NATIVE_TURN_TOOL,
    RECORD_TOOL,
)
from fsm_llm.agents.run_guards import RunScope
from fsm_llm.core.definitions import DEFAULT_CALL_RESULT_KEY, AgentError
from fsm_llm.core.definitions.limits import DEFAULT_PARALLEL_RESULT_KEY

__all__ = ["drop_record_value", "failed_critical_call"]

#: The steps that write down what a ``parallel`` state of tools returned.
_RECORDS_A_BATCH = {RECORD_TOOL, NATIVE_TURN_TOOL, NATIVE_FORCED_TOOL}


def _record(
    api: Any,
    conversation_id: str,
    names: Sequence[str],
    key: str = DEFAULT_CALL_RESULT_KEY,
) -> dict[str, Any] | None:
    """The record under *key* of a finished call of one of *names*, else ``None``."""
    record = raw_context(api, conversation_id).get(key)
    return (
        record if isinstance(record, dict) and record.get("target") in names else None
    )


def failed_critical_call(
    api: Any,
    conversation_id: str,
    names: Sequence[str],
    scope: RunScope | None,
) -> Exception | None:
    """The error a failed call of a CRITICAL primitive ends the run with, else ``None``.

    The error its body raised (kept in *scope*), else an ``AgentError`` naming the
    target.
    """
    critical = [name for name in names if _PRIMITIVES[name].critical]
    record = _record(api, conversation_id, critical)
    if record is None or record.get("status") not in ("failed", "aborted"):
        return None
    raised = None if scope is None else scope.primitive_error
    return raised or AgentError(
        f"the step {record['target']!r} failed ({record.get('reason')})"
    )


def drop_record_value(
    api: Any,
    conversation_id: str,
    names: Sequence[str],
    key: str = DEFAULT_CALL_RESULT_KEY,
) -> None:
    """Remove ``value`` from the record (under *key*) of a finished private call.

    What the primitive returned is already in the context keys of ``returns``. For a
    step that writes down a batch the ``parallel_result`` record loses its ``value`` too.
    """
    record = _record(api, conversation_id, names, key)
    if record is None:
        return
    update: dict[str, Any] = {}
    if "value" in record:
        update[key] = {k: v for k, v in record.items() if k != "value"}
    if _RECORDS_A_BATCH & set(names):
        batch = raw_context(api, conversation_id).get(DEFAULT_PARALLEL_RESULT_KEY)
        if isinstance(batch, dict) and "value" in batch:
            update[DEFAULT_PARALLEL_RESULT_KEY] = {
                k: v for k, v in batch.items() if k != "value"
            }
    if update:
        api.update_context(conversation_id, update)
