"""The engine's side of the event log: the state blob and the turn boundary.

``FSMManager`` calls ``open_turn``, ``abegin_turn`` and ``aend_turn`` around every turn it runs,
so the log's boundary is not in the pipeline; the ``API`` calls ``record_state`` for the records
it writes out of any turn. With no scope bound (a manager no ``API`` drives) ``open_turn`` is one
``ContextVar`` read and nothing is built or written.

A turn reads the state twice (before it and after it) and most context entries are the
same both times, so ``StateMemo`` keeps what the last blob of a conversation held and
``filter_context`` runs again only for an entry that changed.

Privacy: at level ``shape`` (``log.stores_values`` is False) no producer here STORES a blob. A
turn keeps the DIGEST of its start and end state so ``rolled_back`` and ``abandoned`` stay
distinct, and the digest is never written. At level ``values`` every blob is stored with its
``RedactionKind`` for the user's hook.

Imports ``core``, ``runtime`` and ``engine.fsm.snapshots`` only; never the pipeline or the API.
"""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

from fsm_llm.aio import run_sync
from fsm_llm.constants import CONTEXT_KEY_VISITS_INTERNAL, CONTEXT_KEY_WAIT_ARRIVALS
from fsm_llm.core.codes import current_message_source
from fsm_llm.core.definitions import FSMError
from fsm_llm.core.definitions.arrival import definition_counts_visits
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.runtime import (
    EventLog,
    EventType,
    RedactionKind,
    TurnOutcome,
    TurnScope,
    current_scope,
    filter_context,
    to_jsonable,
    warn_on_failure,
)

from .fsm.snapshots import snapshot_from_instance

if TYPE_CHECKING:
    from fsm_llm.core.definitions import (
        FSMDefinition,
        FSMInstance,
        RunBudgetExceededError,
    )

    from .fsm.manager import FSMManager

#: The context keys a kind config may declare as transcript or response-format holders.
_KIND_KEY_FIELDS = ("messages_key", "response_format_key")


#: Leaf types whose equal values of one type always filter and encode to the same thing.
_PLAIN = frozenset({str, int, bool, bytes, type(None)})
#: The nodes ``_same`` compares in one context entry before it calls the entry changed.
_SAME_NODES = 10_000
_ABSENT: Any = object()


def _same(old: Any, new: Any) -> bool:
    """True when *new* is *old* down to the type of every node and the order of every key.

    Stricter than ``==``: ``1`` is not ``True`` and ``0.0`` is not ``-0.0``. A leaf of any
    other type (it may have changed in place), a key that is not a ``str`` and a value past
    ``_SAME_NODES`` are never the same.
    """
    stack = [(old, new)]
    for _ in range(_SAME_NODES):
        if not stack:
            return True
        old, new = stack.pop()
        kind = type(new)
        if type(old) is not kind:
            return False
        if kind in _PLAIN:
            if old != new:
                return False
        elif kind is float:
            if old.hex() != new.hex():
                return False
        elif kind is dict:
            if len(old) != len(new):
                return False
            for (old_key, old_value), (key, value) in zip(
                old.items(), new.items(), strict=True
            ):
                if type(key) is not str or type(old_key) is not str or old_key != key:
                    return False
                stack.append((old_value, value))
        elif kind is list or kind is tuple:
            if len(old) != len(new):
                return False
            stack.extend(zip(old, new, strict=True))
        else:
            return False
    return False


class StateMemo:
    """The context entries the last state blob of one conversation held, raw and filtered.

    Read and written only while the conversation's ``conv_lock`` is held (a turn or
    ``_read_under_lock``).
    """

    __slots__ = ("raw", "safe")

    def __init__(self) -> None:
        self.raw: dict[Any, Any] = {}
        self.safe: dict[str, Any] = {}

    # Reuse only an entry whose raw value is the same as last time: a changed or new entry always passes `filter_context`, never a cheaper check.
    def filtered(self, raw: dict[Any, Any]) -> dict[str, Any]:
        """Return ``filter_context(raw)`` and keep *raw* (the caller must not change it).

        An entry ``_same`` as the one the last call saw takes its filtered form from that
        call. A key that is not a ``str`` filters the whole mapping afresh: two keys may
        then meet in one name.
        """
        last_raw, last_safe = self.raw, self.safe
        changed: dict[str, Any] = {}
        for key, value in raw.items():
            if type(key) is not str:
                self.raw, self.safe = {}, {}
                return filter_context(raw)
            old = last_raw.get(key, _ABSENT)
            kind = type(value)
            if type(old) is not kind or (
                old != value if kind in _PLAIN else not _same(old, value)
            ):
                changed[key] = value
        fresh = filter_context(changed) if changed else {}
        safe: dict[str, Any] = {}
        for key in raw:
            source = fresh if key in changed else last_safe
            if key in source:
                safe[key] = source[key]
        self.raw, self.safe = raw, safe
        return safe


class _TurnManager(Protocol):
    """What ``open_turn`` reads of the manager (``TurnsMixin`` declares them for mypy)."""

    instances: dict[str, FSMInstance]
    _state_memos: dict[str, StateMemo]

    def get_fsm_definition(self, fsm_id: str) -> FSMDefinition: ...


@dataclass
class TurnHandle:
    """What ``open_turn`` remembers for ``abegin_turn`` and ``aend_turn``; ``start_ref`` stays
    ``None`` until ``turn/start`` is written, so a turn that did not start gets no ``turn/end``."""

    scope: TurnScope
    instance: FSMInstance
    definition: FSMDefinition
    start_blob: dict[str, Any]
    message: str | None
    fields: dict[str, Any]
    memo: StateMemo
    start_ref: str | None = None


def declared_internal_keys(definition: FSMDefinition) -> tuple[str, ...]:
    """The internal context keys the log and a restore may carry for *definition*: the
    transcript and response format keys of its llm states, the visit counter when the
    definition counts visits, and the long arrivals of a several-notice wait when it has one.

    Read through the kind registry (``kind_of(state).config_field``), so the engine never
    names a kind config. Order is the definition's, duplicates dropped.
    """
    # The log carries internal keys only by this allow-list read from the running definition, never by prefix or a deny-list (a blob could forge a grant at restore).
    names: list[str] = []
    for state in definition.states.values():
        field = kind_of(state).config_field
        config = getattr(state, field, None) if field else None
        for attribute in _KIND_KEY_FIELDS:
            name = getattr(config, attribute, None)
            if isinstance(name, str) and name and name not in names:
                names.append(name)
    # The visit counter is carried only for a definition that reads it, so any other keeps
    # its tuple and its log blobs. A restore re-checks its shape (`arrival.checked_visits`).
    if definition_counts_visits(definition):
        names.append(CONTEXT_KEY_VISITS_INTERNAL)
    # the arrivals a several-notice wait keeps whole (`engine/api/notices.py`): a framework key
    if any(
        getattr(getattr(state, "wait", None), "is_multi", False)
        for state in definition.states.values()
    ):
        names.append(CONTEXT_KEY_WAIT_ARRIVALS)
    return tuple(names)


def _working_memory(memory: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The buffers of a ``WorkingMemory.to_dict()`` through ``filter_context``, one by one.

    Each buffer is filtered on its own: the filter would drop an internal-prefixed buffer
    name, and the ``_hidden_buffers`` list ``to_dict`` adds is not a buffer.
    """
    if memory is None:
        return None
    return {
        name: filter_context(buffer)
        if isinstance(buffer, Mapping)
        else to_jsonable(buffer)
        for name, buffer in memory.items()
        if name != "_hidden_buffers"
    }


def _instance_of(manager: _TurnManager, conversation_id: str) -> FSMInstance:
    """The instance of *conversation_id*, or ``FSMError`` when it is gone.

    Read through ``dict.get`` (atomic), never through ``manager._lock``: ``open_turn`` runs
    under a ``conv_lock`` and ``_lock`` taken under one breaks the lock order.
    """
    instance = manager.instances.get(conversation_id)
    if instance is None:
        raise FSMError(f"Conversation not found: {conversation_id}")
    return instance


def state_blob(
    instance: FSMInstance, definition: FSMDefinition, memo: StateMemo | None = None
) -> dict[str, Any]:
    """Return the JSON-safe state of *instance* for the log.

    Context, working memory and provenance go through ``filter_context`` (secret-looking
    values redacted); ``internal`` holds the values of ``declared_internal_keys`` and
    NOTHING else. With *memo* (the conversation's own) the context entries that did not
    change since its last blob are not filtered again; the result is the same either way.
    The caller holds the instance's ``conv_lock`` or owns the instance.
    """
    snapshot = snapshot_from_instance(instance)
    keys = declared_internal_keys(definition)
    data = instance.context.data
    context = snapshot["context_data"]
    blob: dict[str, Any] = {
        "fsm_id": instance.fsm_id,
        "current_state": snapshot["current_state"],
        "context_data": filter_context(context)
        if memo is None
        else memo.filtered(context),
        "conversation_history": snapshot["conversation_history"],
        "conversation_summary": snapshot["conversation_summary"],
        "working_memory": _working_memory(snapshot["working_memory"]),
        "hidden_buffers": snapshot["hidden_buffers"],
        "provenance": filter_context(snapshot["provenance"]),
        "internal": filter_context(
            {key: data[key] for key in keys if key in data}, keep_internal=keys
        ),
    }
    safe: dict[str, Any] = to_jsonable(blob)
    return safe


def delta_blob(delta: Mapping[str, Any], definition: FSMDefinition) -> dict[str, Any]:
    """Return the log-safe form of an out-of-turn context write.

    ``{"context": ..., "internal": ...}``: ``context`` holds the public keys through
    ``filter_context``, ``internal`` only the keys of ``declared_internal_keys``. A ``None``
    value stays ``None`` (the write keeps the key).
    """
    keys = declared_internal_keys(definition)
    blob: dict[str, Any] = to_jsonable(
        {
            "context": filter_context(
                {name: value for name, value in delta.items() if name not in keys}
            ),
            "internal": filter_context(
                {name: delta[name] for name in keys if name in delta},
                keep_internal=keys,
            ),
        }
    )
    return blob


def record_delta(
    manager: _TurnManager,
    scope: TurnScope,
    child_id: str,
    delta: Mapping[str, Any],
    *,
    source: str,
) -> int:
    """Append the ``context/record`` of an out-of-turn write to conversation *child_id*.

    Fields: ``source``, ``keys`` (the written key names, sorted) and, at level ``values``,
    ``delta_ref``. The manager's tables are read here, so the ``API`` modules stay off them.
    """
    definition = manager.get_fsm_definition(_instance_of(manager, child_id).fsm_id)
    fields: dict[str, Any] = {}
    if scope.log.stores_values:
        fields["delta_ref"] = scope.log.put_json(
            delta_blob(delta, definition), kind=RedactionKind.DELTA
        )
    return scope.log.append(
        scope.root_id,
        EventType.CONTEXT_RECORD,
        frame=scope.frame,
        source=source,
        keys=sorted(str(name) for name in delta),
        **fields,
    )


def _ref(log: EventLog, blob: Mapping[str, Any]) -> str:
    """The reference of a state blob: stored at level ``values``, only its digest at ``shape``."""
    if log.stores_values:
        return log.put_json(blob, kind=RedactionKind.STATE)
    return log.digest_json(blob)


def open_turn(
    manager: _TurnManager, conversation_id: str, message: str | None
) -> TurnHandle | None:
    """Build what ``turn/start`` needs; ``None`` with no scope bound.

    Runs with ``conv_lock`` held, BEFORE the user message is added, and builds the pre-turn
    state blob ON THE LOOP: it reads the live instance, which an orphan lane job must never do.
    """
    scope = current_scope()
    if scope is None:
        return None
    instance = manager.instances[conversation_id]
    definition = manager.get_fsm_definition(instance.fsm_id)
    fields: dict[str, Any] = {
        "state": instance.current_state,
        "has_user_message": message is not None,
    }
    if message is not None:
        fields["source"] = current_message_source().value
    memo = manager._state_memos.setdefault(conversation_id, StateMemo())
    start = state_blob(instance, definition, memo)
    return TurnHandle(scope, instance, definition, start, message, fields, memo)


def _write_start(handle: TurnHandle) -> None:
    """Store the start state and the message, append ``turn/start`` (one lane job)."""
    log = handle.scope.log
    start_ref = _ref(log, handle.start_blob)
    fields = {"state_ref": start_ref, **handle.fields}  # at shape the digest: dropped
    if handle.message is not None and log.stores_values:
        fields["user_message_ref"] = log.put_json(
            handle.message, kind=RedactionKind.USER_MESSAGE
        )
    log.append(
        handle.scope.root_id, EventType.TURN_START, frame=handle.scope.frame, **fields
    )
    handle.start_ref = start_ref


async def abegin_turn(handle: TurnHandle | None) -> None:
    """Append ``turn/start``: ONE lane job (the first writer open included). A failing write
    raises (``EventLogError``) and the turn does not start."""
    if handle is not None:
        await handle.scope.log.lane_call(handle.scope.root_id, _write_start, handle)


def _outcome(error: type[BaseException] | None, unchanged: bool) -> TurnOutcome:
    """The outcome of a turn, from its error type and whether the state blob is unchanged.

    No error is ``committed``; an interrupt is ``interrupted``; ``GeneratorExit`` (a stream
    closed early) is ``abandoned``; any other error is ``rolled_back`` when the end state
    equals the start one and ``abandoned`` when it does not (a partial Pass 1 commit the
    pipeline keeps). The compare covers the whole blob, history and summary included.
    """
    if error is None:
        return TurnOutcome.COMMITTED
    if issubclass(error, (KeyboardInterrupt, SystemExit)):
        return TurnOutcome.INTERRUPTED
    if issubclass(error, GeneratorExit):
        return TurnOutcome.ABANDONED
    return TurnOutcome.ROLLED_BACK if unchanged else TurnOutcome.ABANDONED


def _write_end(
    handle: TurnHandle, end_blob: dict[str, Any], error: type[BaseException] | None
) -> None:
    """Store the end state and append ``turn/end`` (one lane job); nothing if it never started."""
    if handle.start_ref is None:
        return
    log = handle.scope.log
    end_ref = _ref(log, end_blob)
    outcome = _outcome(error, end_ref == handle.start_ref)
    # The type name of the exception that ended the turn, never its text; a cancel, an interrupt and a closed stream are told by `outcome` alone.
    failed: dict[str, Any] = {}
    if error is not None and issubclass(error, Exception):
        failed["error_type"] = error.__name__
    log.append(
        handle.scope.root_id,
        EventType.TURN_END,
        frame=handle.scope.frame,
        outcome=outcome.value,
        state_ref=end_ref,
        **failed,
    )


async def aend_turn(
    handle: TurnHandle | None, error: type[BaseException] | None
) -> None:
    """Append ``turn/end`` for the turn that ran; never raises an ``Exception``.

    The end state is read here, on the loop, AFTER the manager's rollback arms and with no
    manager lock; the write is ONE lane job behind ``turn/start``. A write that fails is a
    WARNING: this runs in a ``finally`` that must release the lock and must not replace the
    turn's own result.
    """
    if handle is None:
        return
    with warn_on_failure(EventType.TURN_END):
        end_blob = state_blob(handle.instance, handle.definition, handle.memo)
        # A cancel that lands on this write raises with the turn committed; never swallow it, re-raise it later or shield the whole `finally`.
        await handle.scope.log.lane_call(
            handle.scope.root_id, _write_end, handle, end_blob, error
        )


def end_closed_turn(handle: TurnHandle | None) -> None:
    """``aend_turn`` for a turn whose coroutine is being closed, which may not await.

    The line is the one a cancel at the same point writes, queued behind the lane jobs the
    turn left running and never waited for: the closing thread is usually the event loop's.
    Never raises an ``Exception``.
    """
    if handle is None:
        return
    with warn_on_failure(EventType.TURN_END):
        end_blob = state_blob(handle.instance, handle.definition, handle.memo)
        handle.scope.close_requests()
        # Queue this `turn/end` behind the turn's lane jobs with `ordered=True`, never inline and never waited for; `GeneratorExit` is not passed as the error.
        handle.scope.log.lane_after(
            handle.scope.root_id,
            partial(
                contextvars.copy_context().run,
                _write_end,
                handle,
                end_blob,
                asyncio.CancelledError,
            ),
            ordered=True,
        )


def record_budget_spent(error: RunBudgetExceededError) -> None:
    """Append the ``decision`` of a turn the lifetime budget refused; a no-op with no scope bound.

    The event holds ``budget``, ``limit`` and ``steps_done`` of *error* and no user text. It
    runs outside every manager lock and never raises: a write that fails is a WARNING.
    """
    scope = current_scope()
    if scope is None:
        return
    with warn_on_failure(EventType.DECISION):
        scope.log.append(
            scope.root_id,
            EventType.DECISION,
            frame=scope.frame,
            kind="budget_spent",
            budget=error.budget,
            limit=error.limit,
            steps_done=error.steps_done,
        )


def _read_state_blob(manager: FSMManager, conversation_id: str) -> dict[str, Any]:
    """The ``state_blob`` of *conversation_id*, read under ONE ``conv_lock`` hold.

    The definition is resolved BEFORE the hold (``_read_under_lock`` forbids resolving inside
    it). The blob is built at level ``shape`` too: ``record_state`` reads ``current_state``
    from it.
    """
    definition = manager.get_fsm_definition(
        _instance_of(manager, conversation_id).fsm_id
    )
    memos = (
        manager._state_memos
    )  # the memo is made under the hold, so never for a gone id
    return manager._read_under_lock(
        conversation_id,
        lambda inst: state_blob(
            inst, definition, memos.setdefault(conversation_id, StateMemo())
        ),
    )


def state_ref_later(
    manager: FSMManager, log: EventLog, conversation_id: str
) -> Callable[[], str]:
    """Read the state of *conversation_id* now; the returned call stores its blob (a reference)."""
    blob = _read_state_blob(manager, conversation_id)
    return lambda: log.put_json(blob, kind=RedactionKind.STATE)


def state_ref_of(manager: FSMManager, log: EventLog, conversation_id: str) -> str:
    """Store the current state of *conversation_id* as a blob and return its reference."""
    return state_ref_later(manager, log, conversation_id)()


async def arecord_state(
    manager: FSMManager,
    log: EventLog,
    conversation_id: str,
    *,
    source: str,
    frame: int = 0,
    root_id: str | None = None,
    **fields: Any,
) -> int:
    """Append a ``context/record`` with the current state of *conversation_id*; return its ``seq``.

    For a record written out of any turn. The state is read under one ``conv_lock`` hold on the
    loop; the blob and the line are ONE lane job. *conversation_id* is the id the MANAGER knows;
    the event goes to the log of *root_id* (default: the same id) at *frame*.
    """
    root = conversation_id if root_id is None else root_id
    blob = _read_state_blob(manager, conversation_id)

    def write() -> int:
        refs: dict[str, Any] = {}
        if log.stores_values:
            refs["state_ref"] = log.put_json(blob, kind=RedactionKind.STATE)
        return log.append(
            root,
            EventType.CONTEXT_RECORD,
            frame=frame,
            source=source,
            state=blob["current_state"],
            **refs,
            **fields,
        )

    return await log.lane_call(root, write)


def record_state(
    manager: FSMManager,
    log: EventLog,
    conversation_id: str,
    *,
    source: str,
    frame: int = 0,
    root_id: str | None = None,
    **fields: Any,
) -> int:
    """The sync name of ``arecord_state`` (a ``run_sync`` wrapper: the write runs inline)."""
    return run_sync(
        arecord_state(
            manager,
            log,
            conversation_id,
            source=source,
            frame=frame,
            root_id=root_id,
            **fields,
        )
    )
