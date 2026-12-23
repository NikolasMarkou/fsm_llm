"""The cut-off record of a model reply."""

from __future__ import annotations

from typing import Any

from fsm_llm.core.definitions import CONTEXT_KEY_CUT_OFF, FSMInstance


def was_cut_off(response: Any) -> bool:
    """True when ``response.truncated`` is exactly ``True`` (a provider cut-off).

    A response without the attribute (a double, a duck-typed reply) is not cut off.
    """
    return getattr(response, "truncated", False) is True


def record_cut_off(
    instance: FSMInstance, *, reply: bool = False, field: str | None = None
) -> None:
    """Note in ``context.data[CONTEXT_KEY_CUT_OFF]`` that a model reply was cut.

    ``reply=True`` records the Pass 2 reply; ``field`` appends the name of an extraction
    (a field, or an llm state's result key) once. The record is a new dict each call, so
    a snapshot a caller holds never changes. The key is internal (never in a prompt or
    ``API.get_data``) and the turn bodies remove it before they start, so it describes
    the current turn only. A streamed reply is never flagged.
    """
    # ONE cut-off key, set from the `truncated` flag of the LLM layer: do NOT re-derive the cut from text in an agent or add a second key per kind of reply.
    data = instance.context.data
    record = dict(data.get(CONTEXT_KEY_CUT_OFF) or {})
    if reply:
        record["reply"] = True
    if field is not None and field not in record.get("fields", []):
        record["fields"] = [*record.get("fields", []), field]
    data[CONTEXT_KEY_CUT_OFF] = record
