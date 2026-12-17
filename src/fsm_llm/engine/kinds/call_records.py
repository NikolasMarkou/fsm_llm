"""The records of a ``call`` state: shape, ownership, refusal and commit.

``call.py`` (``CallExecutor``) decides WHAT a call state writes; this module builds, judges
and commits the record. Import these names from here, never through ``call.py``.

Interface contract:

- ``bounded_value(value)``: a JSON-safe copy of a value a primitive (a tool) returns, capped at
  ``MAX_RETURN_VALUE_CHARS``. It is what the RECORD of a primitive call holds (prompts show
  it); the declared ``returns`` take the whole value, up to ``MAX_PRIMITIVE_RETURN_CHARS``.
- ``within_return_cap(value)``, ``branch_value_limit(count)`` and ``fitted_value(value, limit)``:
  whether a joined value is within ``MAX_PRIMITIVE_RETURN_CHARS``; the share of that cap of one
  of ``count`` branches of a ``parallel`` state; and ``(copy, cut)``, a JSON-safe copy of a
  branch value that fits the share (a text is cut with a marker, the longest texts of a dict or
  list are cut to one size, a container with nothing left to cut is the head and the end of its
  JSON), so a joined list over the cap fits it and says which entries were cut.
- ``record_belongs(record, state_id)``: whether a value at a call state's result key is a
  record of ``state_id``, the one ownership rule of the executor and of ``settle``.
- ``is_running_in_mode(record, state_id, mode)``: whether it is a ``running`` record of that
  ``mode`` that belongs to ``state_id``: the one test of the three modes ``settle`` applies.
- ``is_running_unserved(record, state_id, *modes)``: whether it is a ``running`` record of the
  state in a mode that is none of *modes*: nobody serves it, so ``settle`` fails it.
- ``shared_budget_extra(reason)`` and ``branch_entry(status, reason, value, *, cut)``: the key a
  refusal of the run ledger adds, and the entry of one branch of a ``parallel`` state.
- ``is_own_record(record, state_id)``: whether it is a record the state ITSELF stamped (an
  unstamped record is nobody's). A transition that enters the state again sets such a record to
  ``None`` in place.
- ``_identities(resolved)``: the ``template_identity`` and ``instance_identity`` keys of a
  record; private to the ``engine.kinds`` package.
- ``record_response``, ``final_record``, ``refuse``, ``commit_arrival``, ``chosen_target``:
  the builders and the commit shared by ``CallExecutor``, ``ParallelExecutor`` and
  ``settle``; each docstring states its contract.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, TypeGuard

from fsm_llm.context import commit_with_key_rollback
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    CallApplication,
    DataExtractionResponse,
    FSMInstance,
)
from fsm_llm.core.definitions.results import form_record
from fsm_llm.handlers import HandlerTiming
from fsm_llm.logging import logger
from fsm_llm.runtime import to_jsonable

from .services import _PipelineServices
from .targets import ResolvedPrimitive, ResolvedTarget

#: The most characters of the value in the RECORD of a primitive call: a text is cut at it (and
#: ends with a marker), a container over it becomes a one-line marker.
MAX_RETURN_VALUE_CHARS = 8_000

#: The most characters of JSON of one value a tool merges into the parent through ``returns``.
#: Over it nothing is merged and the call fails: a returned value is whole or absent, never cut.
MAX_PRIMITIVE_RETURN_CHARS = 1_000_000

#: What the JSON of one entry of a ``parallel`` record takes besides its value: an over-estimate
#: of ``{"status":..,"reason":..,"value":},``.
_ENTRY_OVERHEAD_CHARS = 128

__all__ = [
    "MAX_PRIMITIVE_RETURN_CHARS",
    "MAX_RETURN_VALUE_CHARS",
    "bounded_value",
    "branch_entry",
    "branch_value_limit",
    "chosen_target",
    "commit_arrival",
    "final_record",
    "fitted_value",
    "is_own_record",
    "is_running_in_mode",
    "is_running_unserved",
    "record_belongs",
    "record_response",
    "refuse",
    "shared_budget_extra",
    "within_return_cap",
]


def bounded_value(value: Any) -> Any:
    """A JSON-safe copy of a value a primitive returns, capped.

    Contract: walked iteratively with a depth cap (never a recursive dump: a small Windows
    stack). A text over ``MAX_RETURN_VALUE_CHARS`` is cut there and ends with a marker; any
    other value over it is a one-line marker naming its type and size. Never raises for a value
    ``to_jsonable`` accepts (every value).
    """
    safe = to_jsonable(value)
    if isinstance(safe, str):
        if len(safe) <= MAX_RETURN_VALUE_CHARS:
            return safe
        return f"{safe[:MAX_RETURN_VALUE_CHARS]} [cut at {MAX_RETURN_VALUE_CHARS} characters]"
    size = len(json.dumps(safe, ensure_ascii=False, separators=(",", ":")))
    if size <= MAX_RETURN_VALUE_CHARS:
        return safe
    return f"<{type(value).__name__}, {size} characters of JSON, not returned>"


def _json_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def within_return_cap(value: Any) -> bool:
    """Whether *value* is at most ``MAX_PRIMITIVE_RETURN_CHARS`` characters of JSON, measured as
    ``returns`` measures a merged value (compact, not ASCII-escaped)."""
    return _json_size(value) <= MAX_PRIMITIVE_RETURN_CHARS


#: A text whose JSON is at most this many characters is never cut (a cut marker is longer).
_MIN_CUT_CHARS = 64


def _cut_text(text: str, limit: int) -> str:
    """*text* cut in the middle so that it and its marker are at most *limit* characters of JSON.

    The end is kept: the last line of a reply is often its answer. The kept part shrinks in
    proportion to the overshoot the escapes caused, so one newline costs one character."""
    marker = f" [cut: over {limit} characters] "
    available = max(
        limit - len(marker) - 2, 0
    )  # JSON characters left for the head and the end
    keep = min(available, max(len(text) - 1, 0))
    while True:
        tail = text[len(text) - keep // 2 :] if keep // 2 else ""
        cut = text[: keep - keep // 2] + marker + tail
        used = _json_size(cut) - len(marker) - 2
        if used <= available or keep == 0:
            return cut
        keep = min(keep - 1, keep * available // used)


def _text_leaves(node: Any) -> list[tuple[Any, Any]]:
    """The ``(container, slot)`` of every text in *node* that is long enough to cut (iterative)."""
    found: list[tuple[Any, Any]] = []
    stack = [node]
    while stack:
        current = stack.pop()
        slots = (
            current.items()
            if isinstance(current, dict)
            else enumerate(current)
            if isinstance(current, list)
            else ()
        )
        for slot, child in slots:
            if isinstance(child, str):
                if _json_size(child) > _MIN_CUT_CHARS:
                    found.append((current, slot))
            else:
                stack.append(child)
    return found


def _shrunk(node: Any, limit: int) -> Any | None:
    """*node* (a dict or list this call may change) with its longest texts cut to one common size so
    that it fits *limit*, or ``None`` when no cut of its texts is enough.

    The common size is the largest one that fits (a binary search): a short text is never touched,
    the long ones are cut to the same length, so two long fields share the room. Keys, the shape
    and the JSON stay valid."""
    leaves = _text_leaves(node)
    sizes = [_json_size(container[slot]) for container, slot in leaves]
    base = _json_size(node)

    def total(size: int) -> int:
        return base - sum(max(0, own - size) for own in sizes)

    if not sizes or total(_MIN_CUT_CHARS) > limit:
        return None
    low, high = _MIN_CUT_CHARS, max(sizes)
    while low < high:  # the largest common size whose total fits
        middle = (low + high + 1) // 2
        if total(middle) <= limit:
            low = middle
        else:
            high = middle - 1
    for (container, slot), own in zip(leaves, sizes, strict=True):
        if own > low:
            container[slot] = _cut_text(container[slot], low)
    return node if _json_size(node) <= limit else None


# DECISION plan-2026-12-08T223831-e2f26d0e/D-049
# The cap of a merged return is SHARED by the branches of a `parallel` state and each branch value is
# bounded BEFORE the join. Do NOT apply `MAX_PRIMITIVE_RETURN_CHARS` to the joined list (three results
# of 400,000 characters made parallel_react and self_consistency lose the whole batch and run the
# tools again), do NOT cut when the whole list fits (what fits is returned byte for byte: the caller
# applies the share only over the cap), do NOT hide a cut (an entry and the record carry `truncated`),
# do NOT cut a dict or list as text while its texts can still shrink (its readers expect the shape),
# do NOT replace a value by a marker with no content (the last resort is the head and the end of its
# JSON), do NOT measure a text by its length (escapes count in the JSON), and do NOT keep only the
# head of a text (the last line of a sample is its answer). See decisions.md D-049 and D-053.
def branch_value_limit(count: int) -> int:
    """The most characters of JSON one of *count* branch values may take: an equal share of
    ``MAX_PRIMITIVE_RETURN_CHARS``, less the room of the entry around it. Never negative."""
    share = MAX_PRIMITIVE_RETURN_CHARS // max(count, 1)
    return max(share - _ENTRY_OVERHEAD_CHARS, 0)


def fitted_value(value: Any, limit: int) -> tuple[Any, bool]:
    """``(copy, cut)``: a JSON-safe copy of *value* of at most *limit* characters of JSON, and
    whether anything was cut.

    Contract: a value that fits is returned whole, ``cut`` false. A text over *limit* is cut in the
    middle (its head and its end stay, a marker between). A dict or list over it keeps its keys and
    its shape: its longest texts are cut to one common size (``_shrunk``). When no cut of its texts
    is enough (many short rows), it becomes the head and the end of its compact JSON text, a string
    with content. Escapes count (a control character is six characters of JSON). Never raises for
    a value ``to_jsonable`` accepts.
    """
    safe = to_jsonable(value)
    if _json_size(safe) <= limit:
        return safe, False
    if isinstance(safe, str):
        return _cut_text(safe, limit), True
    if isinstance(safe, dict | list):
        shrunk = _shrunk(safe, limit)
        if shrunk is not None:
            return shrunk, True
    text = json.dumps(safe, ensure_ascii=False, separators=(",", ":"))
    return _cut_text(text, limit), True


# DECISION plan-2026-11-23T122249-baa37f40/D-025
# A call record belongs to the state that wrote it (`state`, the id of the state whose `call`
# config decided it), and the executor and settle share THIS one rule. Do NOT skip on any
# non-None value of the result key (two call states share the default `call_result`: the second
# would see the first's final `ok`, skip, and take its success edge with no child pushed), do NOT
# read the stamp in one reader only (settle applying a record of another state pushes the wrong
# target), and do NOT clear the key on arrival INSTEAD of the stamp (an initial call state has no
# arrival, and a restore must not lose a record). A record with no stamp (a handler, a seed, an older
# snapshot) keeps the skip-if-set of D-022. A STAMPED record of the same state left by an earlier visit does not
# survive the next entry by a transition: the state transition blanks it in place (after its handlers) (`is_own_record`, plan
# 2026-12-06T190023-b6b24aef D-012, a prose note: no new anchor token), so a loop through a call
# state applies the call on every pass; a turn that BEGINS in the state still skips a record that
# belongs.
def record_belongs(record: Any, state_id: str) -> bool:
    """Whether a value at a call state's result key is a record of ``state_id``.

    Contract: ``True`` for a dict whose ``state`` is ``state_id`` or absent; ``False`` for a
    dict stamped with another id (or a stamp that is not text) and for any non-dict. Never
    raises. The executor skips only a value that belongs, and ``settle`` applies only a
    ``running`` record that belongs to the parent's current state.
    """
    if not isinstance(record, dict):
        return False
    stamp = record.get("state")
    return stamp is None or stamp == state_id


def is_running_in_mode(
    record: Any, state_id: str, mode: str
) -> TypeGuard[dict[str, Any]]:
    """Whether *record* is a ``running`` record of ``mode`` *mode* of the state ``state_id``.

    Contract: ``True`` for a dict that belongs to the state (``record_belongs``), whose ``status``
    is ``running`` and whose ``mode`` is *mode* (``frame``, ``primitive`` or ``parallel``);
    ``False`` for anything else. Never raises.
    """
    return (
        record_belongs(record, state_id)
        and record.get("status") == Status.RUNNING.value
        and record.get("mode") == mode
    )


def is_running_unserved(record: Any, state_id: str, *modes: str) -> bool:
    """Whether *record* is a ``running`` record of the state ``state_id`` whose ``mode`` is none
    of *modes* (a handler wrote it, or a version that had another mode). Never raises."""
    return (
        record_belongs(record, state_id)
        and record.get("status") == Status.RUNNING.value
        and record.get("mode") not in modes
    )


def shared_budget_extra(reason: Reason) -> dict[str, str]:
    """What a ``failed`` record or branch entry adds for *reason*: ``budget_spent`` is the run
    ledger's here, and says so."""
    return {"shared_budget": "runs"} if reason is Reason.BUDGET_SPENT else {}


def branch_entry(
    status: Status, reason: str | None, value: Any = None, *, cut: bool = False
) -> dict[str, Any]:
    """The ``{status, reason, value}`` entry of one branch of a ``parallel`` state; a value that
    was *cut* adds ``truncated: true`` (an entry that was not cut has no such key)."""
    entry: dict[str, Any] = {"status": status.value, "reason": reason, "value": value}
    if cut:
        entry["truncated"] = True
    return entry


def is_own_record(record: Any, state_id: str) -> bool:
    """Whether *record* is a dict stamped ``state: state_id`` (the state's own earlier record).

    Contract: stricter than ``record_belongs``: a record with no stamp (a handler write, a seed,
    an older snapshot) is not the state's own and is never blanked. Never raises.
    """
    return isinstance(record, dict) and record.get("state") == state_id


def _identities(
    resolved: ResolvedTarget | ResolvedPrimitive | None,
) -> dict[str, str | None]:
    # a primitive (a tool) has a template identity and no instance identity
    return {
        "template_identity": None if resolved is None else resolved.template_identity,
        "instance_identity": getattr(resolved, "instance_identity", None),
    }


def record_response(
    result_key: str, record: Mapping[str, Any]
) -> DataExtractionResponse:
    """A record as the one extracted key ``result_key`` (confidence 1.0).

    Contract: the wrapper every call-shaped record shares
    (``write_call_request``, ``refuse``); it copies nothing and checks
    nothing, so the caller hands it a record it built."""
    return DataExtractionResponse(extracted_data={result_key: record}, confidence=1.0)


def final_record(
    state_id: str,
    status: Status,
    reason: Reason | None,
    target: str | None,
    template_identity: str | None,
    instance_identity: str | None,
) -> dict[str, Any]:
    """The FINAL record of a call: the projection the loader's sample results pin
    (``CALL_SAMPLES``) plus the ``state`` stamp (``record_belongs``).

    Contract: the one builder of a final record, shared by the executor (a refusal) and by
    ``settle`` (a pop, a refusal); it copies nothing and checks nothing.
    """
    record = form_record(state_id, status, reason)
    # A call's final record keeps ``reason: null`` (an ``ok`` pop): the record is rendered into
    # the next prompt, so the key stays where it always was, before ``target``.
    record.setdefault("reason", None)
    record.update(
        target=target,
        template_identity=template_identity,
        instance_identity=instance_identity,
    )
    return record


def refuse(
    result_key: str,
    reason: Reason | str,
    *,
    state_id: str,
    target: str | None = None,
    resolved: ResolvedTarget | ResolvedPrimitive | None = None,
) -> DataExtractionResponse:
    """The FINAL ``failed`` record of a refused call, as the one extracted key ``result_key``.

    ``state_id`` is the id of the call state, stamped as ``state`` (``record_belongs``)."""
    return record_response(
        result_key,
        final_record(
            state_id,
            Status.FAILED,
            Reason.from_string(reason),
            target,
            **_identities(resolved),
        ),
    )


def commit_arrival(
    pipeline: _PipelineServices,
    instance: FSMInstance,
    committed: dict[str, Any],
    state_id: str,
) -> None:
    """Commit the record an executor decided ON ARRIVAL at ``state_id``.

    Contract: the post-transition commit shape: ``committed`` (the extracted data of the
    decision, the one result key) is written to the context, then the CONTEXT_UPDATE handlers
    run for those keys; a handler that fails undoes only them (one WARNING naming the state).
    Shared by the executors of the result-key kinds; the source state's
    ``extraction_response`` is not touched.
    """
    commit_with_key_rollback(
        instance.context,
        committed,
        lambda: pipeline.execute_handlers(
            instance,
            HandlerTiming.CONTEXT_UPDATE,
            current_state=instance.current_state,
            updated_keys=set(committed),
        ),
        lambda error: logger.warning(
            f"CONTEXT_UPDATE handler failed ({type(error).__name__}: {error}), "
            f"rolling back the call record of state '{state_id}'"
        ),
    )


def chosen_target(config: CallApplication, data: Mapping[str, Any]) -> str | None:
    """The target id a call state calls now, or ``None``.

    Contract: ``config`` is ``state.call``; ``data`` the context of the frame. The fixed
    ``target``; or, for ``choose``, the value of ``choose.key`` when it is a ``str`` in the
    closed ``targets`` list, else ``fallback`` (``None`` when there is none). Reads nothing
    else and never calls anything, so the executor and ``settle`` share ONE rule and a value
    outside the list is never an id to resolve.
    """
    choose = config.choose
    if choose is None:
        target: str | None = config.target
        return target
    value = data.get(choose.key)
    if isinstance(value, str) and value in choose.targets:
        return value
    fallback: str | None = choose.fallback
    return fallback
