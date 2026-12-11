"""The notices of ``API`` (``NoticesMixin``): the inbox, ``notify`` and the wait part of ``settle``.

A ``wait`` state (``engine/kinds/wait.py``) only DECIDES, in Pass 1 or on arrival: a ``running``
record of ``mode: wait``. A NOTICE comes from outside the graph through ``API.notify`` and waits in
the inbox of the root conversation until a waiting state takes it in ``settle`` (``calls.py``),
after the turn committed. A notice is data: it never becomes a user message, a history entry or an
approval answer, and its payload reaches the context only through the declared ``returns`` and
the record.

Interface contract (``api`` is an ``API``, ``root_id`` a root conversation id):

- The inbox: one ``deque`` of ``{notice, payload, correlation}`` per root in arrival order, in
  ``api._inbox`` under ``api._inbox_lock``, a LEAF lock (one dict or deque operation per hold,
  nothing taken under it), bounded by ``MAX_NOTICE_INBOX``, in memory; ``drop_inbox`` drops it.
- ``settle_wait(api, root_id, frames, state, config, data) -> bool``: ``True`` when it wrote a
  FINAL record. A ``running`` record of the state in another mode ends ``failed/unknown_target``;
  a set cancel token of the API's run context ends the wait ``aborted/cancelled`` (the notice
  stays queued); else the FIRST queued notice that matches (the name; with a ``correlation_key``,
  the value of that key, same type) is taken: ONE ``update_context`` of the ``returns`` (the
  primitive rule, ``primitive_run.returned``) and the final record (``ok`` with the payload as
  ``value``, cut by ``bounded_value``, or ``failed/return_keys_missing``), written only while the
  frame is the idle top (``frame_is_top``); then the notice leaves the inbox. A ``BaseException``
  propagates with the record ``running`` and the notice queued.
- ``suspension_of(api, conversation_id)``: ``Reason.AWAITING_NOTICE`` when the top frame is a wait
  state with its own ``running`` record, else ``None``; reads through ``_stack_lock``,
  ``peek_turn`` and ``copy_raw_context_data`` only, so it never waits for a turn.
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
from fsm_llm.runtime import to_jsonable

from .primitive_approval import cancelled
from .primitive_run import frame_is_top, returned
from .surface import _ApiSurface

if TYPE_CHECKING:
    from .stack import FSMStackFrame

__all__ = ["NoticesMixin", "drop_inbox", "settle_wait", "suspension_of"]

#: The longest text a correlation may be.
_CORRELATION_MAX = 256


def _entry(notice: object, payload: object, correlation: object) -> dict[str, Any]:
    """The inbox entry of a notice (the payload a JSON-safe copy); ``ValueError`` naming what
    ``notify`` refuses."""
    if not (
        isinstance(notice, str)
        and len(notice) <= WAIT_NOTICE_MAX_LENGTH
        and re.fullmatch(ASCII_IDENTIFIER_PATTERN, notice)
    ):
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


def _matches(
    entry: Mapping[str, Any], config: WaitStateConfig, data: Mapping[str, Any]
) -> bool:
    """Whether the waiting state takes a queued notice (see the module docstring)."""
    if entry["notice"] != config.notice:
        return False
    if config.correlation_key is None:
        return True
    want, have = entry["correlation"], data.get(config.correlation_key)
    return want is not None and type(want) is type(have) and want == have


def drop_inbox(api: _ApiSurface, root_id: str) -> None:
    """Forget the inbox of a conversation that ends or is detached (its notices go with it)."""
    with api._inbox_lock:
        api._inbox.pop(root_id, None)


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
    if cancelled(api):
        return write(Status.ABORTED, Reason.CANCELLED)  # a queued notice stays queued
    with api._inbox_lock:
        queued = list(api._inbox.get(root_id) or ())
    entry = next((e for e in queued if _matches(e, config, data)), None)
    if entry is None:
        return False
    payload = entry["payload"]
    merged = returned(state.id, config.notice, config.returns, payload)
    if merged is None:
        done = write(Status.FAILED, Reason.RETURN_KEYS_MISSING)
    else:
        done = write(Status.OK, None, bounded_value(payload), merged)
    if done:  # only now: a cancel or a refused write leaves the notice queued
        with api._inbox_lock:  # the first equal entry is this one (only settle removes)
            box = api._inbox.get(root_id)
            if box is not None and entry in box:
                box.remove(entry)
    return done


def suspension_of(api: _ApiSurface, conversation_id: str) -> Reason | None:
    """Why the top frame waits on a record of its own, or ``None`` (see the module docstring)."""
    with api._stack_lock:
        frames = list(api.conversation_stacks.get(conversation_id) or ())
    if not frames:
        return None
    top = frames[-1]
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    state = top.fsm_definition.states.get(peek[0]) if peek else None
    if state is None or kind_of(state).name != "wait" or state.wait is None:
        return None
    data = api.fsm_manager.copy_raw_context_data(top.conversation_id) or {}
    if is_running_in_mode(data.get(state.wait.result_key), state.id, WAIT_MODE):
        return Reason.AWAITING_NOTICE
    return None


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
        int or a text of 1 to 256 characters.

        Raises:
            ValueError: a bad name (an ASCII identifier of at most 64 characters), payload or
                correlation, or a conversation this API does not hold; nothing is queued.
            FSMError: the inbox holds ``MAX_NOTICE_INBOX`` notices; nothing is queued or dropped.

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
        entry = _entry(notice, payload, correlation)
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
        if suspension_of(self, conversation_id) is None:
            return  # nothing waits now: a later arrival or the end of a turn takes it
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
        own ``running`` record (a run loop returns with it; ``notify`` wakes it). ``None`` when it
        does not wait so: it runs, it ended, it was closed, or this ``API`` does not hold it.
        ``needs_user_input`` is never returned: it is an observation of one run loop (the dwell
        rule, ``AdvanceResult.suspended``), never a stored state. Never waits for a turn.
        """
        return suspension_of(self, conversation_id)
