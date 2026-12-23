"""Context writes: the clear delta, the commit with key rollback and the cut-off record."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from fsm_llm.core.definitions import (
    CONTEXT_KEY_CUT_OFF,
    FSMContext,
    FSMInstance,
    checked_key_names,
)


# Leave an already unset key out of the delta (nothing to clear must give `{}`; the agents' fresh-keys handlers rely on it), and add no "keep" predicate here: that is agent semantics.
def clear_keys_delta(keys: Iterable[str], context: Mapping[str, Any]) -> dict[str, Any]:
    """The handler delta that clears ``keys`` from ``context``.

    Returns ``{key: None}`` (core deletes the key) for each key in ``keys``, in
    order, whose value in ``context`` is not None; a key that is absent or None
    is left out, so nothing to clear gives ``{}``. Raises ``ValueError`` when
    ``keys`` is not a collection of ``str`` names (``None`` or a bare ``str``).
    """
    names = checked_key_names(keys, argument="keys")
    return {key: None for key in names if context.get(key) is not None}


def commit_with_key_rollback(
    context: FSMContext,
    committed: dict[str, Any],
    notify: Callable[[], None],
    on_failure: Callable[[Exception], None],
) -> None:
    """Write ``committed`` into ``context.data``, run ``notify``, undo only those keys if
    ``notify`` raises.

    ``notify`` fires the CONTEXT_UPDATE handlers. On an ``Exception`` from it,
    ``on_failure(error)`` is called first, then each committed key is restored to its prior
    value, or removed when it had none, and the error is re-raised unchanged.

    The snapshot is SHALLOW on purpose: a value a handler mutated IN PLACE is not restored.
    Do not "fix" this with a deep copy or a full ``context.data`` restore: it would discard
    the deltas of the handlers that already succeeded. If a handler delta touched one of
    ``committed``'s keys, the rollback wins.
    """
    pre_commit = {key: context.data[key] for key in committed if key in context.data}
    context.update(committed)
    try:
        notify()
    except Exception as handler_err:
        on_failure(handler_err)
        for key in committed:
            if key in pre_commit:
                context.data[key] = pre_commit[key]
            else:
                context.data.pop(key, None)
        raise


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
