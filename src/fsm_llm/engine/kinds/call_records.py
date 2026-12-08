"""The records of a ``call`` (and ``synthesize``) state: shape, ownership, refusal and commit.

Layer ``engine`` (plan 32019baf, step 16: a pure move out of ``call.py``, which had come within the
headroom of the module-size cap; every body below is byte-identical to the one it replaces).
``call.py`` (the ``CallExecutor``) decides WHAT a call state writes; this module holds the pieces
that build, judge and commit a record. The names are importable from here only, never from
``call.py`` (no shim).

Interface contract:

- ``bounded_value(value)``: a JSON-safe copy of a value a primitive (a tool) returns, capped at
  ``MAX_RETURN_VALUE_CHARS`` (8000: a text is cut with a marker, a larger container becomes a
  one-line marker). It is what the RECORD of a primitive call holds (prompts show it); the
  declared ``returns`` take the whole value, up to ``MAX_PRIMITIVE_RETURN_CHARS``.
- ``record_belongs(record, state_id)``: whether a value at a call state's result key is a record of
  ``state_id`` (the one ownership rule of the executor and of ``settle``).
- ``is_own_record(record, state_id)``: whether a value at a call state's result key is a record
  the state ITSELF stamped (an unstamped record is nobody's); the state transition blanks such a record (sets
  it to ``None`` in place) when the state is entered again by a transition.
- ``_identities(resolved)``: the ``template_identity`` and ``instance_identity`` keys of a record;
  private to the ``engine.kinds`` package (``call.py`` reads it for the request writers).
- ``record_response(result_key, record)``, ``final_record(...)``, ``refuse(...)``,
  ``commit_arrival(...)``, ``chosen_target(config, data)``: the shared builders and the commit of
  the executors of the kinds that resolve a target (``CallExecutor``, ``SynthesizeExecutor``) and
  of ``settle``; each docstring below states its contract.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from fsm_llm.context import commit_with_key_rollback
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    CallStateConfig,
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

__all__ = [
    "MAX_PRIMITIVE_RETURN_CHARS",
    "MAX_RETURN_VALUE_CHARS",
    "bounded_value",
    "chosen_target",
    "commit_arrival",
    "final_record",
    "is_own_record",
    "record_belongs",
    "record_response",
    "refuse",
]


def bounded_value(value: Any) -> Any:
    """A JSON-safe copy of a value a primitive returns, capped (D-051).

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


def is_own_record(record: Any, state_id: str) -> bool:
    """Whether *record* is a dict stamped ``state: state_id`` (the state's own earlier record).

    Contract: stricter than ``record_belongs``: a record with no stamp (a handler write, a seed,
    an older snapshot) is not the state's own and is never blanked. Never raises."""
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

    Contract: the wrapper every call-shaped record and every synthesize record shares
    (``write_call_request``, ``refuse``, ``SynthesizeExecutor``); it copies nothing and checks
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

    Contract: the one builder of a final record, shared by the executor (a refusal) and by ``settle`` (a pop, a refusal); it copies nothing and checks nothing.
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
    """Commit the record an executor decided ON ARRIVAL at ``state_id`` (D-026 (1)).

    Contract: the post-transition commit shape: ``committed`` (the extracted data of the
    decision, the one result key) is written to the context, then the CONTEXT_UPDATE handlers
    run for those keys; a handler that fails undoes only them (one WARNING naming the state).
    Shared by ``CallExecutor`` and ``SynthesizeExecutor``; the source state's
    ``extraction_response`` is not touched."""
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


def chosen_target(config: CallStateConfig, data: Mapping[str, Any]) -> str | None:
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
