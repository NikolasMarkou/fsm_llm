"""The cut-off record of a model reply."""

from __future__ import annotations

from typing import Any

from fsm_llm.core.definitions import CONTEXT_KEY_CUT_OFF, FSMInstance


def record_cut_off(
    instance: FSMInstance, response: Any, *, field: str | None = None
) -> None:
    """Note in ``context.data[CONTEXT_KEY_CUT_OFF]`` whether *response* was cut.

    Cut is ``response.truncated`` exactly ``True``; a double without the attribute is whole.
    ``{"reply": True}`` for the last reply of Pass 2; with *field*, that name in
    ``"fields"`` for an extraction (a field, or an llm state's result key). An entry stays
    until the next reply, or the next extraction of that field, so a silent state does not
    lose the cut of the reply before it. The record is a new dict each call, so a snapshot a
    caller holds never changes. The key is internal (never in a prompt or ``API.get_data``)
    and absent when nothing is cut.
    """
    # ONE cut-off key, set from the `truncated` flag of the LLM layer: do NOT re-derive the cut from text in an agent or add a second key per kind of reply.
    data = instance.context.data
    record = dict(data.get(CONTEXT_KEY_CUT_OFF) or {})
    cut = getattr(response, "truncated", False) is True
    if field is None:
        record["reply"] = cut
    else:
        others = [name for name in record.get("fields", []) if name != field]
        record["fields"] = [*others, field] if cut else others
    kept = {name: value for name, value in record.items() if value}
    if kept:
        data[CONTEXT_KEY_CUT_OFF] = kept
    else:
        data.pop(CONTEXT_KEY_CUT_OFF, None)
