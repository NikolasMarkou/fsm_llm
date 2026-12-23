"""The ``event_log`` opt-in of ``API``: setup, the turn scope, the stream scope, the start
record, the stack and restore records, the release of a finished conversation and the close.

Module-level functions taking the API, never a mixin called through ``self``: a
``self._helper()`` call resolves to a ``Mock`` under ``Mock(spec=API)``. The log is read with
``getattr(api, "_event_log", None)`` for the same reason (such a double counts as "log off").
With no log every function returns at once and binds nothing, except that a log-off API
running under ANOTHER log's scope runs detached, so its calls never enter the outer log.

A STRICT write raises (the memory changed and the caller must know). The others are best
effort, a WARNING: what they record already happened and cannot be undone. At level
``shape`` (``log.stores_values`` False) no blob is built: names, ids, counts and flags only.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import os
import uuid
from collections.abc import AsyncGenerator, Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from functools import partial
from typing import Any

from fsm_llm.aio import SYNC, asteps
from fsm_llm.core.codes import MessageSource
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.engine.events import (
    arecord_state,
    record_delta,
    record_state,
    state_ref_later,
    state_ref_of,
)
from fsm_llm.logging import logger
from fsm_llm.runtime import (
    EventLog,
    EventType,
    RedactionKind,
    TurnScope,
    activate,
    filter_context,
    warn_on_failure,
)
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.runtime.events import LogReleasedError
from fsm_llm.runtime.scope import current_scope, detach

from .budget import logged_limits
from .frame_stacks import frame_stacks
from .surface import _ApiSurface

#: One shared, reusable no-op context for the log-off path.
_NO_SCOPE: AbstractContextManager[Any] = nullcontext()


# A log-less API under another log's scope runs detached, so its calls never enter the outer log; with no scope bound it keeps the shared no-op.
def _log_off() -> AbstractContextManager[Any]:
    """The context a log-off API runs a turn in: the shared no-op, or ``detach`` under a scope."""
    return _NO_SCOPE if current_scope() is None else detach()


def open_event_log(
    event_log: EventLog | str | os.PathLike[str] | None,
) -> tuple[EventLog | None, bool]:
    """Return ``(log, owned)`` for the ``event_log`` argument of ``API``.

    ``None`` keeps the log off; an ``EventLog`` is shared and left open by ``close``; a ``str``
    or path makes an ``EventLog`` the API owns and closes; anything else is ``TypeError``.
    """
    if event_log is None or isinstance(event_log, EventLog):
        return event_log, False
    if isinstance(event_log, (str, os.PathLike)):
        return EventLog(event_log), True
    raise TypeError(
        f"event_log must be an EventLog, a str or a path, got {type(event_log).__name__}"
    )


def _scope_of(api: _ApiSurface, conversation_id: str) -> TurnScope | None:
    """The turn scope of the top frame of *conversation_id*, or ``None`` (log off, no stack)."""
    log = getattr(api, "_event_log", None)
    if log is None:
        return None
    depth = frame_stacks(api).depth(conversation_id)
    return TurnScope(log, conversation_id, depth - 1) if depth else None


def event_scope(api: _ApiSurface, conversation_id: str) -> AbstractContextManager[Any]:
    """The context manager that binds the turn scope (root *conversation_id*, frame the stack
    depth minus one) around one manager call. A no-op for an id with no stack: the caller's
    own lookup raises the public error."""
    scope = _scope_of(api, conversation_id)
    if scope is not None:
        return activate(scope)
    return _log_off() if getattr(api, "_event_log", None) is None else _NO_SCOPE


def event_stream(
    api: _ApiSurface, conversation_id: str, stream: AsyncGenerator[str, None]
) -> AsyncGenerator[str, None]:
    """Return *stream*, or ``aio.asteps`` over it when the log is on: the scope is bound only
    while the stream runs a step, so a consumer on another thread or task never resets a
    token it did not set."""
    scope = _scope_of(api, conversation_id)
    if scope is None:
        return stream
    return asteps(lambda: activate(scope), stream)


def child_event_scope(
    api: _ApiSurface, conversation_id: str
) -> AbstractContextManager[Any]:
    """The scope of the frame a push is about to add (frame = the current depth), so the
    pushed FSM's greeting is logged under its own frame."""
    log = getattr(api, "_event_log", None)
    if log is None:
        return _log_off()
    depth = frame_stacks(api).depth(conversation_id)
    return activate(TurnScope(log, conversation_id, depth)) if depth else _NO_SCOPE


def start_event_id(
    api: _ApiSurface, suppress_start: bool, given_id: str | None
) -> str | None:
    """A minted conversation id when a start must log its greeting, else ``None`` (log off,
    a restore, or an id already given)."""
    if getattr(api, "_event_log", None) is None or suppress_start or given_id:
        return None
    return str(uuid.uuid4())


@contextmanager
def start_event_scope(api: _ApiSurface, conversation_id: str | None) -> Iterator[None]:
    """Bind frame 0 of *conversation_id* around a start (a no-op for ``None``). Any failure of
    the start, a cancel included, releases the writer of the id and is re-raised, so no
    descriptor or lock stays with a conversation that never existed."""
    log = getattr(api, "_event_log", None)
    if log is None:
        with _log_off():
            yield
        return
    if conversation_id is None:
        yield
        return
    try:
        with activate(TurnScope(log, conversation_id, 0)):
            yield
    except BaseException:
        log.release(conversation_id)
        raise


def _record_stack_event(
    api: _ApiSurface, kind: EventType, conversation_id: str, depth: int, **fields: Any
) -> None:
    """Append one stack event under the parent frame (``depth - 2`` after a push, ``depth - 1``
    after a pop); a failure is a WARNING, because the stack already changed."""
    log = getattr(api, "_event_log", None)
    if log is None:
        return
    parent = depth - 2 if kind is EventType.STACK_PUSH else depth - 1
    with warn_on_failure(kind):
        log.append(conversation_id, kind, frame=max(parent, 0), depth=depth, **fields)


def _optional_field(
    fields: dict[str, Any], name: str, build: Callable[[], Any]
) -> None:
    """Set ``fields[name]`` to ``build()``; a failure leaves it out with a WARNING (type name only)."""
    try:
        fields[name] = build()
    except Exception as exc:
        logger.warning(
            f"event log: stack field {name} not recorded ({type(exc).__name__})"
        )


def _later(log: EventLog, kind: RedactionKind, body: Any) -> Callable[[], str]:
    """The call that stores *body*, read now, as a blob (it runs in the job)."""
    return lambda: log.put_json(body, kind=kind)


# Async: the push blobs and line are one lane job behind the tree's jobs, bodies read here on the loop; never await a lane call after the frame append.
def record_push(
    api: _ApiSurface,
    conversation_id: str,
    child_id: str,
    fsm_id: str,
    definition: FSMDefinition,
    depth: int,
    *,
    return_context: Mapping[str, Any],
    shared_context_keys: Sequence[str],
    preserve_history: bool,
    limits: Mapping[str, Any] | None = None,
) -> None:
    """Append ``stack/push`` for a frame just added, after the stack changed and outside
    ``_stack_lock``.

    An optional field that cannot be built (a blob, a state read) is left out with a WARNING
    and the event is still written; the fold refuses a frame it cannot restore from what is
    missing. In async mode the write is one lane job (inline when no job ever started the
    lane of the tree, and in sync mode).
    """
    log = getattr(api, "_event_log", None)
    if log is None:
        return
    fields: dict[str, Any] = {
        "child_conversation_id": child_id,
        "fsm_id": fsm_id,
        "shared_context_keys": list(shared_context_keys),
        "preserve_history": bool(preserve_history),
        **logged_limits(limits),
    }
    stores: dict[str, Any] = {}  # field name -> the call that stores its blob (the job)
    if log.stores_values:
        try:
            stores["definition_ref"] = _later(
                log, RedactionKind.DEFINITION, definition.model_dump(mode="json")
            )
        except Exception as exc:
            logger.warning(f"event log: definition not recorded ({type(exc).__name__})")
            fields["definition_unrecorded"] = True
        _optional_field(
            stores,
            "return_context_ref",
            lambda: _later(log, RedactionKind.DELTA, filter_context(return_context)),
        )
        _optional_field(
            stores,
            "state_ref",
            lambda: state_ref_later(api.fsm_manager, log, child_id),
        )

    def write() -> None:
        for name, store in stores.items():
            _optional_field(fields, name, store)
        if "definition_ref" in stores and "definition_ref" not in fields:
            fields["definition_unrecorded"] = True
        _record_stack_event(api, EventType.STACK_PUSH, conversation_id, depth, **fields)

    if SYNC.get():
        write()
    else:
        log.lane_after(
            conversation_id,
            partial(contextvars.copy_context().run, write),
            ordered=True,
        )


def record_pop(
    api: _ApiSurface,
    conversation_id: str,
    child_id: str,
    fsm_id: str | None,
    merge_strategy: str,
    merged_keys: int,
    depth: int,
    *,
    parent_id: str,
    read_parent_state: bool = True,
) -> None:
    """Append ``stack/pop`` for a frame that was just removed.

    ``read_parent_state=False`` leaves out the ``state_ref`` of the parent: for a pop that merged
    nothing and whose parent may be held by a turn, since reading a state waits for the turn."""
    log = getattr(api, "_event_log", None)
    if log is None:
        return
    fields: dict[str, Any] = {
        "child_conversation_id": child_id,
        "fsm_id": fsm_id,
        "merge_strategy": merge_strategy,
        "merged_key_count": merged_keys,
    }
    if log.stores_values and read_parent_state:
        _optional_field(
            fields, "state_ref", lambda: state_ref_of(api.fsm_manager, log, parent_id)
        )
    _record_stack_event(api, EventType.STACK_POP, conversation_id, depth, **fields)


def record_context_update(
    api: _ApiSurface, conversation_id: str, child_id: str, delta: Mapping[str, Any]
) -> None:
    """Append the ``context/record`` of an ``update_context`` write (strict)."""
    scope = _scope_of(api, conversation_id)
    if scope is None:
        return
    record_delta(api.fsm_manager, scope, child_id, delta, source="update_context")


async def arecord_started(api: _ApiSurface, conversation_id: str) -> None:
    """Append the ``start`` record of a new conversation (the first write of a silent one).
    A log that cannot be written ends the conversation and raises, so the caller never holds
    an id whose every turn would refuse."""
    log = getattr(api, "_event_log", None)
    if log is None:
        return
    try:
        await arecord_state(api.fsm_manager, log, conversation_id, source="start")
    except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
        # a cancel or an interrupt on the record hop is an abandoned start: nothing may stay
        # registered and no END handler may run (the rule of the greeting hop and of
        # `_abandon_half_restored`: a handler that sends mail must not fire on Ctrl-C)
        api._abandon_half_restored(conversation_id)
        raise
    except Exception:
        # the log cannot be written: end the conversation (END handlers run) and raise
        with suppress(Exception):
            api.end_conversation(conversation_id)
        raise


def record_restored(
    api: _ApiSurface, conversation_id: str, restored_from: str, last_seq: Any
) -> None:
    """Append the ``restore`` record of a restored conversation: its state after every seed and
    ``restored_from`` (the old id, and the last event the fold read when the session came from a
    log). The first event of the new log (strict)."""
    log = getattr(api, "_event_log", None)
    if log is None:
        return
    lineage: dict[str, Any] = {"conversation_id": restored_from}
    if isinstance(last_seq, int) and not isinstance(last_seq, bool):
        lineage["seq"] = last_seq
    record_state(
        api.fsm_manager, log, conversation_id, source="restore", restored_from=lineage
    )


def record_forked(
    api: _ApiSurface, conversation_id: str, forked_from: Mapping[str, Any]
) -> None:
    """Append the ``fork`` record of a new fork root: its state after every seed, the first
    event of the fork's log (strict)."""
    log = getattr(api, "_event_log", None)
    if log is None:
        return
    record_state(
        api.fsm_manager,
        log,
        conversation_id,
        source="fork",
        forked_from=dict(forked_from),
    )


def record_restored_frame(
    api: _ApiSurface,
    conversation_id: str,
    child_id: str,
    fsm_id: str,
    definition: FSMDefinition,
    depth: int,
    *,
    return_context: Mapping[str, Any],
    shared_context_keys: Sequence[str],
    preserve_history: bool,
    limits: Mapping[str, Any] | None = None,
) -> None:
    """Append the ``restored`` ``stack/push`` of a frame ``fork`` rebuilt, with the fields of a
    live push, so the fork's own log folds to its stack with no help from the source. Strict,
    unlike ``record_push``: a fork log that lost a frame would restore a shorter stack."""
    log = getattr(api, "_event_log", None)
    if log is None:
        return
    refs: dict[str, Any] = {}
    if log.stores_values:
        refs = {
            "definition_ref": log.put_json(
                definition.model_dump(mode="json"), kind=RedactionKind.DEFINITION
            ),
            "return_context_ref": log.put_json(
                filter_context(return_context), kind=RedactionKind.DELTA
            ),
            "state_ref": state_ref_of(api.fsm_manager, log, child_id),
        }
    log.append(
        conversation_id,
        EventType.STACK_PUSH,
        frame=depth - 2,
        depth=depth,
        restored=True,
        child_conversation_id=child_id,
        fsm_id=fsm_id,
        shared_context_keys=list(shared_context_keys),
        preserve_history=bool(preserve_history),
        **logged_limits(limits),
        **refs,
    )


def record_resumed(
    api: _ApiSurface,
    conversation_id: str,
    top_id: str,
    top_frame: int,
    resumed_from: Mapping[str, Any],
    unknown_calls: Sequence[Mapping[str, Any]],
) -> None:
    """Append the ``resume`` record (the state of the top frame) and, in one batch, a
    ``tool/result`` with ``status: "unknown"`` for each tool call the log could not resolve,
    so the next fold reports none (strict)."""
    log = getattr(api, "_event_log", None)
    if log is None:
        return
    # Write both at the top frame (a lower-frame record makes the fold drop the frames above); no closing turn/end for a killed turn; resume record before the unknown results.
    record_state(
        api.fsm_manager,
        log,
        top_id,
        source="resume",
        frame=top_frame,
        root_id=conversation_id,
        resumed_from=dict(resumed_from),
    )
    if unknown_calls:
        log.append_batch(
            conversation_id,
            [
                {
                    "type": EventType.TOOL_RESULT,
                    "name": call.get("name"),
                    "call_id": call.get("call_id"),
                    "status": "unknown",
                    "call_frame": call.get("frame"),
                }
                for call in unknown_calls
            ],
            frame=top_frame,
        )


async def arecord_run_start(
    api: _ApiSurface,
    conversation_id: str,
    *,
    record: Mapping[str, Any],
    **fields: Any,
) -> None:
    """Append ``run/start`` of a resumable run at frame 0, as one lane job. ``handle`` is
    *conversation_id*; *record* is the instantiation record. Strict: the run fails before its
    first step."""
    log = getattr(api, "_event_log", None)
    if log is None:
        return
    body = copy.deepcopy(dict(record)) if log.stores_values else None

    def write() -> None:
        refs: dict[str, Any] = {}
        if body is not None:
            refs["record_ref"] = log.put_json(body, kind=RedactionKind.DEFINITION)
        log.append(
            conversation_id,
            EventType.RUN_START,
            frame=0,
            handle=conversation_id,
            **fields,
            **refs,
        )

    await log.lane_call(conversation_id, write)


def record_run_end(log: EventLog | None, handle: str, **fields: Any) -> None:
    """Append ``run/end`` at frame 0 after a run ended (best effort; a no-op for ``None``).
    Takes the LOG, not the API, so the close of a run no API holds writes through it too."""
    if log is None:
        return
    with warn_on_failure(EventType.RUN_END):
        log.append(handle, EventType.RUN_END, frame=0, handle=handle, **fields)


def close_run(log: EventLog, handle: str, **fields: Any) -> bool:
    """Write the ``run/end`` of an open run no API holds; False when one is already there.

    Strict: the writer lock first (``LogLockedError`` while another holder has it, nothing
    written), then the read under it, then the line, then the release.
    """
    log.open_existing(handle)  # the lock before the read
    try:
        if run_marks(log.read(handle))[1] is not None:
            return False
        log.append(handle, EventType.RUN_END, frame=0, handle=handle, **fields)
        return True
    finally:
        log.release(handle)


async def arecord_notice_send(
    api: _ApiSurface, conversation_id: str, entry: Mapping[str, Any], size: int
) -> int | None:
    """Append ``notice/send`` of an inbox *entry* at frame 0 and return its ``seq`` (strict).

    One lane job (inline in sync mode). The ``source`` logged is the entry's own, never the
    message-source scope. ``None`` with the log off, or when the conversation left the API
    before the job ran (nothing written).
    """
    log: EventLog | None = getattr(api, "_event_log", None)
    if log is None:
        return None
    body = (  # built here, on the caller's thread, before the job takes it
        filter_context(
            {"payload": entry["payload"], "correlation": entry["correlation"]}
        )
        if log.stores_values
        else None
    )

    # Append with held=True so a release on another thread cannot be undone by a late line; never hold the inbox lock across the write.
    def write() -> int | None:
        with api._inbox_lock:  # a leaf: one dict read
            if conversation_id not in api.conversation_stacks:
                return None  # ended or detached meanwhile: a line now would reopen its writer
        refs: dict[str, Any] = {}
        if body is not None:
            refs["payload_ref"] = log.put_json(body, kind=RedactionKind.DELTA)
        try:  # `held` is the check and the append in one step against a release
            return log.append(
                conversation_id,
                EventType.NOTICE_SEND,
                frame=0,
                held=True,
                notice=entry["notice"],
                source=MessageSource(entry["source"]).value,
                payload_chars=size,
                **refs,
            )
        except LogReleasedError:
            return None  # the writer was released since the check above

    return await log.lane_call(conversation_id, write)


def record_notice_deliver(
    api: _ApiSurface, conversation_id: str, frame: int, **fields: Any
) -> None:
    """Append ``notice/deliver`` at *frame*, after the final record of the wait that took the
    notice (best effort: a failed write is a WARNING)."""
    log = getattr(api, "_event_log", None)
    if log is None:
        return
    with warn_on_failure(EventType.NOTICE_DELIVER):
        log.append(conversation_id, EventType.NOTICE_DELIVER, frame=frame, **fields)


def release_event_writer(api: _ApiSurface, conversation_id: str) -> None:
    """Close the writer of a finished root conversation (a no-op with the log off)."""
    log = getattr(api, "_event_log", None)
    if log is not None:
        log.release(conversation_id)


def close_event_log(api: _ApiSurface) -> None:
    """Close the log when the API owns it (a log passed in stays open)."""
    log = getattr(api, "_event_log", None)
    if log is not None and getattr(api, "_owns_event_log", False):
        log.close()
