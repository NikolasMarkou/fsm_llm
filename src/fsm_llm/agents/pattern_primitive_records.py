"""The call records of the private primitives of a graph pattern (``pattern_primitives``).

Interface contract:

- ``failed_critical_call(api, conversation_id, names, scope) -> Exception | None``: for a finished call of a
  CRITICAL primitive of *names* that did not end ``ok``, the error the run ends with: the one its body
  raised (kept in the attempt's scope) or an ``AgentError`` naming the target and the reason.
- ``drop_record_value(api, conversation_id, names, key="call_result")``: removes ``value`` from the record under *key*
  of a finished call of one of *names*. What the primitive returned is already in the context keys of
  ``returns``; the record would hold a second copy in the result's final context. For ``RECORD_TOOL``
  it also removes ``value`` from the ``parallel_result`` record of the batch the tool recorded: the
  observations hold those results cut to their cap, and a conclude reply would otherwise carry every
  result twice. Writes nothing else and nothing for another record.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fsm_llm.agents.pattern_chain import raw_context
from fsm_llm.agents.pattern_primitives import _PRIMITIVES, RECORD_TOOL
from fsm_llm.agents.run_guards import RunScope
from fsm_llm.core.definitions import DEFAULT_CALL_RESULT_KEY, AgentError
from fsm_llm.core.definitions.limits import DEFAULT_PARALLEL_RESULT_KEY

__all__ = ["drop_record_value", "failed_critical_call"]


def _record(
    api: Any,
    conversation_id: str,
    names: Sequence[str],
    key: str = DEFAULT_CALL_RESULT_KEY,
) -> dict[str, Any] | None:
    """The record under *key* (``call_result``) of a call of one of *names*, else ``None``."""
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
    """The error of a critical private call that did not end ``ok`` (see the module text)."""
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
    """Remove the returned value from the record (under *key*) of a private call (see the module text)."""
    record = _record(api, conversation_id, names, key)
    if record is None:
        return
    update: dict[str, Any] = {}
    if "value" in record:
        update[key] = {k: v for k, v in record.items() if k != "value"}
    if RECORD_TOOL in names:
        batch = raw_context(api, conversation_id).get(DEFAULT_PARALLEL_RESULT_KEY)
        if isinstance(batch, dict) and "value" in batch:
            update[DEFAULT_PARALLEL_RESULT_KEY] = {
                k: v for k, v in batch.items() if k != "value"
            }
    if update:
        api.update_context(conversation_id, update)
