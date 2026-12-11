"""The notices of ``API`` (``NoticesMixin``): the inbox, ``notify`` and the wait part of ``settle``.

A ``wait`` state (``engine/kinds/wait.py``) only DECIDES, in Pass 1 or on arrival: a ``running``
record of ``mode: wait``. A NOTICE comes from outside the graph through ``API.notify`` and waits in
the inbox of the root conversation until a waiting state takes it in ``settle`` (``calls.py``),
after the turn committed. A notice is data: it never becomes a user message, a history entry or an
approval answer, and its payload reaches the context only through the declared ``returns`` and
the record.

Interface contract (``api`` is an ``API``, ``root_id`` a root conversation id):

- The inbox: one ``deque`` of ``{notice, payload, correlation, seq}`` per root in arrival order,
  in ``api._inbox`` under ``api._inbox_lock``, a LEAF lock (one dict or deque operation per hold,
  nothing taken under it), bounded by ``MAX_NOTICE_INBOX``; ``drop_inbox`` drops it. ``seq`` is
  ``None`` with the event log off. With the log on (D-032) an entry holds its place as PENDING
  (never taken) until its ``notice/send`` checkpoint is written, then ``seq`` is that line's;
  ``rebuilt_inbox(log, root_id)`` reads the sends with no deliver back (``LogCorruptError`` for
  one the log cannot give back) and ``restore_inbox`` puts them in front of the inbox
  (``API.resume`` calls both; ``fork`` and ``restore_session`` carry no notice). The rebuilt inbox
  may pass the cap (lines of cancelled ``anotify`` calls): none is dropped, new ones are refused.
- ``settle_wait(api, root_id, frames, state, config, data) -> bool``: ``True`` when it wrote a
  FINAL record. A ``running`` record of the state in another mode ends ``failed/unknown_target``;
  a set cancel token of the API's run context ends the wait ``aborted/cancelled`` (the notice
  stays queued); else the FIRST queued notice that matches (the name; with a ``correlation_key``,
  the value of that key, same type) is taken: ONE ``update_context`` of the ``returns`` (the
  primitive rule, ``primitive_run.returned``) and the final record (``ok`` with the payload as
  ``value``, cut by ``bounded_value``, or ``failed/return_keys_missing``), written only while the
  frame is the idle top (``frame_is_top``); then its ``notice/deliver`` (log on) and the notice
  leaves the inbox. A ``BaseException`` propagates with the record ``running`` and the notice
  queued.
- ``suspension_of(api, conversation_id)``: ``Reason.AWAITING_NOTICE`` when the top frame is a wait
  state with its own ``running`` record, ``Reason.AWAITING_APPROVAL`` when it is a ``call`` state
  whose own primitive record waits for its approver (``primitive_run.awaits_approval``, D-033),
  else ``None``; reads through ``_stack_lock``, ``peek_turn`` and ``copy_raw_context_data``
  only, so it never waits for a turn. ``notify`` settles only the first: a notice never asks an
  approver, and nothing here answers one.
- ``awaited(api, conversation_id)``: the ``WaitStateConfig`` of a top that waits for a notice and
  ``{correlation_key: value}`` (empty with no key), else ``None``; ``notice_entry(notice, payload,
  correlation)`` checks a notice as ``notify`` does (``ValueError``); ``matches(entry, config,
  data)`` is THE rule of which wait takes which notice. The ``Runner`` reads all three (D-034).
- ``NoticesMixin``: ``notify``, ``anotify`` and ``get_suspension`` (their docstrings).
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fsm_llm.aio import run_sync
from fsm_llm.constants import MAX_NOTICE_INBOX, MAX_NOTICE_PAYLOAD_CHARS
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMError, State, WaitStateConfig
from fsm_llm.core.definitions.limits import (
    ASCII_IDENTIFIER_PATTERN,
    WAIT_NOTICE_MAX_LENGTH,
)
from fsm_llm.core.definitions.results import form_record
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.engine.kinds.call_records import (
    _json_size,
    bounded_value,
    is_running_in_mode,
    record_belongs,
)
from fsm_llm.engine.kinds.wait import WAIT_MODE
from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog, EventPayloadError, LogCorruptError, to_jsonable
from fsm_llm.runtime.checkpoint import undelivered_notices

from .events import arecord_notice_send, record_notice_deliver
from .primitive_approval import cancelled, holds_run
from .primitive_run import awaits_approval, frame_is_top, returned
from .surface import _ApiSurface

if TYPE_CHECKING:
    from .stack import FSMStackFrame

__all__ = [
    "NoticesMixin",
    "awaited",
    "drop_inbox",
    "matches",
    "notice_entry",
    "rebuilt_inbox",
    "restore_inbox",
    "settle_wait",
    "suspension_of",
]

#: The longest text a correlation may be.
_CORRELATION_MAX = 256
#: The ``seq`` of an entry whose ``notice/send`` is not written yet: no settle takes it.
_PENDING: Any = object()


def _is_name(notice: object) -> bool:
    """True for a notice name: an ASCII identifier of at most ``WAIT_NOTICE_MAX_LENGTH``."""
    return (
        isinstance(notice, str)
        and len(notice) <= WAIT_NOTICE_MAX_LENGTH
        and re.fullmatch(ASCII_IDENTIFIER_PATTERN, notice) is not None
    )


def notice_entry(
    notice: object, payload: object, correlation: object
) -> dict[str, Any]:
    """The inbox entry of a notice (the payload a JSON-safe copy); ``ValueError`` naming what
    ``notify`` refuses."""
    if not _is_name(notice):
        raise ValueError(
            "notice must be an ASCII identifier of at most "
            f"{WAIT_NOTICE_MAX_LENGTH} characters"
        )
    text = isinstance(correlation, str) and 0 < len(correlation) <= _CORRELATION_MAX
    number = isinstance(correlation, int) and not isinstance(correlation, bool)
    if not (correlation is None or text or number):
        raise ValueError(
            f"correlation must be None, an int or 1 to {_CORRELATION_MAX} chars"
        )
    # exactly JSON data: a leaf JSON cannot hold, a tuple, a key that is no text, a cycle or a depth
    # over the encoder's cap comes back changed
    safe = to_jsonable(payload)
    if safe != payload or _json_size(safe) > MAX_NOTICE_PAYLOAD_CHARS:
        raise ValueError(
            "payload must be JSON data (dict, list, str, int, float, bool, None) of at "
            f"most {MAX_NOTICE_PAYLOAD_CHARS} characters"
        )
    return {"notice": notice, "payload": safe, "correlation": correlation}


def matches(
    entry: Mapping[str, Any], config: WaitStateConfig, data: Mapping[str, Any]
) -> bool:
    """Whether the waiting state takes a queued notice (see the module docstring)."""
    if entry.get("seq") is _PENDING or entry["notice"] != config.notice:
        return False
    if config.correlation_key is None:
        return True
    want, have = entry["correlation"], data.get(config.correlation_key)
    return want is not None and type(want) is type(have) and want == have


def drop_inbox(api: _ApiSurface, root_id: str) -> None:
    """Forget the inbox of a conversation that ends or is detached (its notices go with it)."""
    with api._inbox_lock:
        api._inbox.pop(root_id, None)


def _forget(api: _ApiSurface, root_id: str, entry: Mapping[str, Any]) -> None:
    """Take *entry* itself (never an equal one) out of the inbox of *root_id*, if it is there."""
    with api._inbox_lock:
        box = api._inbox.get(root_id)
        found = [index for index, queued in enumerate(box or ()) if queued is entry]
        if box is not None and found:
            del box[found[0]]


# DECISION plan-2026-12-11T071623-9ee64bbc/D-032
# With an event log a notice is DURABLE before it can be taken: its entry holds its place in the
# inbox as pending, its `notice/send` checkpoint is written, and only then does the entry get the
# send's `seq`, which `settle_wait` names in the `notice/deliver` it writes AFTER the final record.
# Do NOT let a settle take a pending entry (a death would lose an accepted notice and its deliver
# could name no send), do NOT write the deliver before the record (a death between them would lose
# the notice; this order delivers it again: at least once), do NOT read the message-source scope
# for the `source` (one reader, D-012 of plan 3f4530d3), and do NOT write through any log but the
# API's own (a log-off API writes nothing, under any scope). See decisions.md D-032.
async def _durable(api: _ApiSurface, root_id: str, entry: dict[str, Any]) -> None:
    """Log the PENDING *entry* (its ``notice/send``), then give it the line's ``seq``; on a failure
    or a cancel the entry leaves the inbox and the error propagates (``notify`` queued nothing)."""
    try:
        seq = await arecord_notice_send(
            api, root_id, entry, _json_size(entry["payload"])
        )
    except BaseException:
        _forget(api, root_id, entry)
        raise
    if seq is None:  # ended or detached before the line: nothing was logged or queued
        _forget(api, root_id, entry)
        raise ValueError(f"Unknown conversation ID: {root_id}")
    with api._inbox_lock:
        entry["seq"] = seq  # only now may a settle take it


# DECISION plan-2026-12-11T071623-9ee64bbc/D-037
# A resume gives back what `notify` ACCEPTED as its line holds it: the blob is the REDACTED body (a
# secret-looking value became `<redacted>`; the host's hook may lengthen or reshape it). Do NOT
# re-apply the payload cap or the correlation shape here (every later resume of the run would fail
# with `LogCorruptError`) and do NOT drop an accepted notice; refuse only what the log cannot give
# back (a bad name, a missing blob, no reference). See decisions.md D-037.
def rebuilt_inbox(log: EventLog, root_id: str) -> list[dict[str, Any]]:
    """The notices a resume gives back (see the module docstring), as their lines hold them."""
    entries = []
    for send in undelivered_notices(log.read(root_id)):
        try:
            body = log.get_json(send["payload_ref"])
            if not _is_name(send.get("notice")):
                raise ValueError("a bad notice name")
            entry = {
                "notice": send["notice"],
                "payload": body["payload"],
                "correlation": body["correlation"],
                "seq": send["seq"],
            }
        except (KeyError, TypeError, ValueError, EventPayloadError):
            raise LogCorruptError(
                f"notice/send event {send.get('seq')} cannot be given back to the inbox"
            ) from None
        entries.append(entry)
    return entries


def restore_inbox(
    api: _ApiSurface, root_id: str, entries: list[dict[str, Any]]
) -> None:
    """Put rebuilt *entries* in front of the inbox of *root_id* (they were sent first)."""
    if entries:
        with api._inbox_lock:
            api._inbox.setdefault(root_id, deque()).extendleft(reversed(entries))


# DECISION plan-2026-12-11T071623-9ee64bbc/D-029
# A notice is taken in `settle`, AFTER the turn committed, by the waiting state whose own running
# record is at the idle top of the stack, and it leaves the inbox only once its final record is
# written. Do NOT take it in Pass 1 or on arrival (a rolled back turn would lose it), do NOT read
# the name, the correlation key or the returns from the record (from the state's own config), do
# NOT remove the notice before the write (a cancel or a refused write would lose it), do NOT hold
# the inbox lock across the write or any other lock (it is a leaf), and do NOT let a notice become a
# user message, a history entry or an approval answer. See decisions.md D-029.
async def settle_wait(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    config: WaitStateConfig,
    data: Mapping[str, Any],
) -> bool:
    """Apply the waiting record at the top of the stack (see the module docstring)."""
    top, key = frames[-1], config.result_key
    record: Any = data.get(key)

    def write(
        status: Status, reason: Reason | None, value: Any = None, merged: Any = None
    ) -> bool:
        if not frame_is_top(api, root_id, top, state.id):
            return False  # moved on, or a turn claimed it: the next settle looks again
        final = form_record(state.id, status, reason, value, mode=WAIT_MODE)
        api.update_context(root_id, {**(merged or {}), key: final})
        return True

    if not is_running_in_mode(record, state.id, WAIT_MODE):
        if (
            record_belongs(record, state.id)
            and record.get("status") == Status.RUNNING.value
        ):
            return write(Status.FAILED, Reason.UNKNOWN_TARGET)  # a mode no one serves
        return False
    # a queued notice stays queued; a held leg leaves the wait as it is (D-049)
    if cancelled(api):
        return False if holds_run(api) else write(Status.ABORTED, Reason.CANCELLED)
    with api._inbox_lock:
        queued = list(api._inbox.get(root_id) or ())
    entry = next((e for e in queued if matches(e, config, data)), None)
    if entry is None:
        return False
    payload = entry["payload"]
    merged = returned(state.id, config.notice, config.returns, payload)
    if merged is None:
        done = write(Status.FAILED, Reason.RETURN_KEYS_MISSING)
    else:
        done = write(Status.OK, None, bounded_value(payload), merged)
    if done:  # only now: a cancel or a refused write leaves the notice queued
        if entry.get("seq") is not None:  # logged: the deliver follows the record
            record_notice_deliver(
                api,
                root_id,
                len(frames) - 1,
                notice=entry["notice"],
                send_seq=entry["seq"],
                state=state.id,
            )
        _forget(api, root_id, entry)
    return done


def _waiting(api: _ApiSurface, conversation_id: str) -> tuple[Reason, Any, Any] | None:
    """``(reason, config, data)`` of a top frame that waits on a record of its own, or ``None``:
    the reads of ``suspension_of`` and ``awaited``."""
    with api._stack_lock:
        frames = list(api.conversation_stacks.get(conversation_id) or ())
    if not frames:
        return None
    top = frames[-1]
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    state = top.fsm_definition.states.get(peek[0]) if peek else None
    if state is None:
        return None
    kind = kind_of(state).name
    config = state.wait if kind == "wait" else state.call if kind == "call" else None
    if config is None:
        return None
    data = api.fsm_manager.copy_raw_context_data(top.conversation_id) or {}
    record = data.get(config.result_key)
    if kind == "wait" and is_running_in_mode(record, state.id, WAIT_MODE):
        return Reason.AWAITING_NOTICE, config, data
    if kind == "call" and awaits_approval(record, state.id):
        return Reason.AWAITING_APPROVAL, config, data
    return None


def suspension_of(api: _ApiSurface, conversation_id: str) -> Reason | None:
    """Why the top frame waits on a record of its own, or ``None`` (see the module docstring)."""
    found = _waiting(api, conversation_id)
    return None if found is None else found[0]


def awaited(
    api: _ApiSurface, conversation_id: str
) -> tuple[WaitStateConfig, dict[str, Any]] | None:
    """What a top that waits for a notice takes, or ``None`` (see the module docstring)."""
    found = _waiting(api, conversation_id)
    if found is None or found[0] is not Reason.AWAITING_NOTICE:
        return None
    config, data = found[1], found[2]
    key = config.correlation_key
    return config, ({} if key is None else {key: data.get(key)})


class NoticesMixin(_ApiSurface):
    """The notices of one ``API``: ``notify``, ``anotify`` and ``get_suspension``."""

    def notify(
        self,
        conversation_id: str,
        notice: str,
        payload: Any = None,
        *,
        correlation: str | int | None = None,
    ) -> None:
        """Send a NOTICE to a conversation: data from outside the graph a ``wait`` state takes.

        The notice joins the conversation's inbox in arrival order. It is taken at once when the
        top of the stack is a wait state that waits for it (the name; with a ``correlation_key``,
        the value of that key, same type) and no turn is in flight: the record becomes ``ok`` with
        the payload as ``value`` and the ``returns`` merge; the next step routes on it. Otherwise
        the end of the turn in flight, a later arrival at such a state or the next entry takes
        it. Never waits for a turn. ``payload`` is JSON data of at most
        ``MAX_NOTICE_PAYLOAD_CHARS`` characters (a copy is kept); ``correlation`` is ``None``, an
        int or a text of 1 to 256 characters. With an event log the notice is durable before it
        can be taken (its ``notice/send`` checkpoint) and ``API.resume`` gives back a notice that
        was not delivered: delivery is at least once after a crash.

        Raises:
            ValueError: a bad name (an ASCII identifier of at most 64 characters), payload or
                correlation, or a conversation this API does not hold; nothing is queued.
            FSMError: the inbox holds ``MAX_NOTICE_INBOX`` notices; nothing is queued or dropped.
                With the log on, a ``notice/send`` that cannot be written raises its
                ``EventLogError`` and nothing is queued.

        ``run_sync`` over ``anotify``. Taking it at once is best effort: an ``FSMError`` there (the
        frame got busy) is one WARNING and the notice stays queued.
        """
        run_sync(
            self.anotify(conversation_id, notice, payload, correlation=correlation)
        )

    async def anotify(
        self,
        conversation_id: str,
        notice: str,
        payload: Any = None,
        *,
        correlation: str | int | None = None,
    ) -> None:
        """The async twin of ``notify``."""
        entry = notice_entry(notice, payload, correlation)
        logged = self._event_log is not None
        # with the log on the entry is PENDING (its place held, never taken) until it is durable
        entry["seq"] = _PENDING if logged else None
        with self._inbox_lock:
            # a dict read under the leaf lock only: an end or a detach removes the stack and THEN
            # drops the inbox under this lock, so no notice is left in the inbox of a gone one
            held = conversation_id in self.conversation_stacks
            box = self._inbox.setdefault(conversation_id, deque()) if held else None
            full = box is not None and len(box) >= MAX_NOTICE_INBOX
            if box is not None and not full:
                box.append(entry)
        if box is None:
            raise ValueError(f"Unknown conversation ID: {conversation_id}")
        if full:
            raise FSMError(
                f"The notice inbox of conversation {conversation_id} is full "
                f"({MAX_NOTICE_INBOX} notices): notice {notice!r} is refused"
            )
        if logged:
            await _durable(self, conversation_id, entry)
        if suspension_of(self, conversation_id) is not Reason.AWAITING_NOTICE:
            # nothing waits for a notice now (a pending approval is its approver's alone, D-033):
            # a later arrival or the end of a turn takes it
            return
        from .calls import settle  # here: `calls` imports this module (`settle_wait`)

        try:
            await settle(self, conversation_id, wake=True, waiting_only=True)
        except FSMError as error:
            logger.warning(
                f"Notice {notice!r} for conversation {conversation_id} stays queued "
                f"({type(error).__name__})"
            )

    def get_suspension(self, conversation_id: str) -> Reason | None:
        """Why the conversation waits on a record of its own, or ``None``.

        ``Reason.AWAITING_NOTICE`` while the top frame of its stack is a ``wait`` state with its
        own ``running`` record (a run loop returns with it; ``notify`` wakes it).
        ``Reason.AWAITING_APPROVAL`` while it is a ``call`` state whose approver answered that
        the decision is pending (its record ``running`` with ``awaiting: "approval"`` and no
        ``started`` marker): the next entry asks the approver again, and nothing else answers
        it. ``None`` when it does not wait so: it runs, it ended, it was closed, or this ``API``
        does not hold it.
        ``needs_user_input`` is never returned: it is an observation of one run loop (the dwell
        rule, ``AdvanceResult.suspended``), never a stored state. Never waits for a turn.
        """
        return suspension_of(self, conversation_id)
