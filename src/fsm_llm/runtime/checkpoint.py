"""The checkpoint set and the recovery rules of the event log.

A checkpoint event is appended and then fsynced before the thing it announces happens: the
model call (``llm/request``), a side-effecting tool call (``tool/call``), the end of a turn
(``turn/end``), the first step of a resumable run (``run/start``) and the acceptance of a
notice (``notice/send``). One fsync flushes every earlier append of the file, so the other
events cost no fsync of their own.

Recovery: a ``tool/call`` with no ``tool/result`` of the same ``call_id`` is ``unknown``
(whether the tool ran cannot be known from the log) and nothing retries it. A ``run/start``
with no ``run/end`` after it is an OPEN run. A ``notice/send`` that no ``notice/deliver``
names by ``send_seq`` is UNDELIVERED and a resume puts it back in the inbox; the deliver
follows the final record of the wait, so delivery is AT LEAST ONCE, never lost.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from fsm_llm.runtime.events import EventType

#: Event types that are a checkpoint whatever their fields. A ``tool/call`` is one when it is
#: side-effecting (see ``is_checkpoint``).
CHECKPOINT_TYPES: frozenset[EventType] = frozenset(
    {
        EventType.LLM_REQUEST,
        EventType.TURN_END,
        EventType.RUN_START,
        EventType.NOTICE_SEND,
    }
)

#: The ``status`` of a tool call the log cannot resolve.
UNKNOWN_STATUS = "unknown"


def is_checkpoint(event_type: EventType | str, fields: Mapping[str, Any]) -> bool:
    """Return True when an event of *event_type* with *fields* must be fsynced.

    ``CHECKPOINT_TYPES`` always are. A ``tool/call`` is unless its ``side_effecting`` field
    is exactly ``False``: a call that does not say is assumed to change the world. Raises
    ``ValueError`` for a type outside the vocabulary.
    """
    kind = EventType.from_string(event_type)
    if kind in CHECKPOINT_TYPES:
        return True
    return kind is EventType.TOOL_CALL and fields.get("side_effecting") is not False


def unresolved_tool_calls(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the tool calls of *events* that have no result, each with ``status: "unknown"``.

    *events* are decoded envelopes in ``seq`` order. A ``tool/result`` resolves the OLDEST
    still-open ``tool/call`` of its ``call_id``. Each report is a plain dict with ``status``,
    ``seq``, ``frame``, ``call_id``, ``name``, ``side_effecting`` and the call's
    ``arguments`` or ``arguments_ref`` when it has one, in ``seq`` order. Never executes or
    retries anything.
    """
    open_calls: dict[Any, list[Mapping[str, Any]]] = {}
    for event in events:
        kind = event.get("type")
        if kind == EventType.TOOL_CALL.value:
            open_calls.setdefault(event.get("call_id"), []).append(event)
        elif kind == EventType.TOOL_RESULT.value:
            pending = open_calls.get(event.get("call_id"))
            if pending:
                pending.pop(0)
    unresolved = [call for calls in open_calls.values() for call in calls]
    unresolved.sort(key=lambda call: call["seq"])
    return [_report(call) for call in unresolved]


def run_marks(
    events: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return the first ``run/start`` of *events* and the first ``run/end`` after it.

    Each part is a plain copy of its event, or ``None`` when absent (a log with no run, or
    an open run). Stops reading at the end it finds.
    """
    start: dict[str, Any] | None = None
    for event in events:
        kind = event.get("type")
        if start is None and kind == EventType.RUN_START.value:
            start = dict(event)
        elif start is not None and kind == EventType.RUN_END.value:
            return start, dict(event)
    return start, None


def undelivered_notices(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the ``notice/send`` events of *events* that no ``notice/deliver`` names.

    The reports are plain copies of the sends, in ``seq`` order. A deliver names its send by
    ``send_seq``; one that names no earlier send is ignored.
    """
    sends: dict[Any, dict[str, Any]] = {}
    for event in events:
        kind = event.get("type")
        if kind == EventType.NOTICE_SEND.value:
            sends[event.get("seq")] = dict(event)
        elif kind == EventType.NOTICE_DELIVER.value:
            sends.pop(event.get("send_seq"), None)
    return list(sends.values())


def _report(call: Mapping[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {
        "status": UNKNOWN_STATUS,
        "seq": call["seq"],
        "frame": call["frame"],
        "call_id": call.get("call_id"),
        "name": call.get("name"),
        "side_effecting": call.get("side_effecting") is not False,
    }
    for key in ("arguments", "arguments_ref"):
        if key in call:
            report[key] = call[key]
    return report
