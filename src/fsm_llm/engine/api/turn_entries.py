"""The turn entries of ``API`` (``TurnEntriesMixin``): ``start_conversation``, ``converse``,
``advance`` and the two streams, their async twins, and the helpers every entry shares.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing, contextmanager
from typing import Any

from fsm_llm.aio import acall, acall_stream, iterate_sync, run_sync
from fsm_llm.core.definitions import AdvanceResult, FSMError
from fsm_llm.logging import logger

from .budget import budget_kwargs
from .calls import Settled, settle, upkeep_before_turn
from .events import (
    arecord_started,
    event_scope,
    event_stream,
    start_event_id,
    start_event_scope,
)
from .helpers import _unexpected_error, refuse_stopped_context
from .notices import suspension_of
from .run import _stamped
from .stack import FSMStackFrame
from .surface import _ApiSurface

# The two helpers below are module-level functions, not API methods (a self call is a Mock under `Mock(spec=API)`), and stay two: the sync turn saves on success, the stream in a `finally`.


@contextmanager
def _turn_errors(doing: str, do: str) -> Iterator[None]:
    """Map what escapes a turn entry of ``API`` to the public error contract.

    ``ValueError`` and ``FSMError`` pass through unchanged; any other ``Exception`` is
    logged and re-raised as ``FSMError`` chained from it; a ``BaseException`` is untouched.
    """
    try:
        yield
    except (ValueError, FSMError):
        raise
    except Exception as e:
        raise _unexpected_error(
            e, f"Error {doing} message", f"Failed to {do} message"
        ) from e


def _with_greetings(
    reply: str | None, before: list[str], after: list[str]
) -> str | None:
    """The reply of a step between the greetings of the children a call state pushed.

    ``before`` are the greetings of the START settle and ``after`` those of the END settle;
    all are joined by one newline.
    """
    if not before and not after:
        return reply
    return "\n".join([*before, *([reply] if reply else []), *after])


# An Exception of the END settle never loses the committed turn: save the session before the settle, and never catch a cancel here.
async def _settle_after(api: _ApiSurface, conversation_id: str) -> Settled:
    """The END settle of a turn entry, after the committed turn was saved.

    Returns the greetings of the children pushed (empty when settle raised an ``Exception``,
    which is a WARNING) and saves the session again when settle changed something. A root
    another entry settles is not refused: its holder looks again (``wake``).
    """
    try:
        settled = await settle(api, conversation_id, wake=True)
    except Exception as error:
        logger.warning(
            f"Post-turn settle of conversation {conversation_id} failed; the next entry "
            "re-requests a call that never started, ends a tool call that did start "
            "(run_lost) and retries the pop of a frame call that ended: "
            f"{type(error).__name__}: {error}"
        )
        return Settled()
    if settled.changed:
        _auto_save_session(api, conversation_id)
    return settled


def _auto_save_session(api: _ApiSurface, conversation_id: str) -> None:
    """Save the session after a turn when ``api`` has a session store. A failed save is a
    WARNING and the turn's result stands."""
    if api._session_store is None:
        return
    try:
        api.save_session(conversation_id)
    except Exception as e:
        logger.warning(f"Auto-save session failed: {e!s}")


def _open_stream(
    api: _ApiSurface,
    conversation_id: str,
    doing: str,
    do: str,
    manager_name: str,
    *args: Any,
) -> AsyncGenerator[str, None]:
    """The one stream entry of ``API``: the eager id check, then the lazy async generator.

    The id is resolved NOW (``ValueError`` if unknown), so a stream never iterated holds
    nothing. The generator saves the session in its ``finally`` (also when closed early).
    """
    with _turn_errors(doing, do):
        # _get_current_fsm_conversation_id already refreshed _last_accessed.
        current_fsm_id = api._get_current_fsm_conversation_id(conversation_id)

    # The conversation gate is taken lazily in the stream's first step (an abandoned stream leaks nothing); this stays a module-level generator, never a self-dispatched method.
    async def _stream() -> AsyncGenerator[str, None]:
        with _turn_errors(doing, do):
            try:
                sent = False
                frame_id = current_fsm_id
                # A pending request (an abandoned stream, a restore, a resume, a failed
                # greeting) is applied BEFORE the frame is read, so the message goes to the
                # child it pushes; its greetings come first.
                started = await settle(api, conversation_id)
                started = await upkeep_before_turn(api, conversation_id, started)
                for greeting in started:
                    yield greeting
                    sent = True
                if started.changed:
                    frame_id = api._get_current_fsm_conversation_id(conversation_id)
                lead = "\n" if sent else ""
                async with aclosing(
                    event_stream(
                        api,
                        conversation_id,
                        acall_stream(api.fsm_manager, manager_name, frame_id, *args),
                    )
                ) as chunks:
                    async for chunk in chunks:
                        if not chunk:
                            # an empty delta carries no text: it spends neither the lead
                            # newline nor `sent` (a later settle greeting would get a
                            # newline with nothing before it)
                            yield chunk
                            continue
                        yield lead + chunk
                        lead = ""
                        sent = True
                # Only at the NORMAL end (never in the `finally`: an abandoned or cancelled
                # stream defers to the next entry's settle). A pushed child's greeting is one
                # more chunk. See the settle comment in `calls.py`.
                for greeting in await _settle_after(api, conversation_id):
                    yield f"\n{greeting}" if sent else greeting
                    sent = True
            finally:
                # Auto-save session after stream completes or is abandoned
                _auto_save_session(api, conversation_id)

    return _stream()


class TurnEntriesMixin(_ApiSurface):
    """The turn entries of ``API``: start a conversation and run one turn, sync, as a stream."""

    def start_conversation(
        self,
        initial_context: dict[str, Any] | None = None,
        *,
        max_steps: int | None = None,
        max_seconds: float | None = None,
        _suppress_start: bool = False,
        _conversation_id: str | None = None,
    ) -> tuple[str, str]:
        """Start a new conversation; return ``(conversation_id, initial_response)``.

        The response is the empty string when the initial state is silent (empty
        ``response_instructions``): no LLM call, nothing in the history.

        ``max_steps`` and ``max_seconds`` are the lifetime turn budget of this
        conversation, instead of the ``API`` default (``ValueError`` when invalid).
        ``_suppress_start`` and ``_conversation_id`` are internal: a restore skips
        the START_CONVERSATION handlers and the greeting, a resume keeps its id.

        Raises ``FSMError`` when ``initial_context`` is neither ``None`` nor a dict,
        or the start failed (any other unexpected error is wrapped in it).
        """
        return run_sync(
            self.astart_conversation(
                initial_context,
                max_steps=max_steps,
                max_seconds=max_seconds,
                _suppress_start=_suppress_start,
                _conversation_id=_conversation_id,
            )
        )

    async def astart_conversation(
        self,
        initial_context: dict[str, Any] | None = None,
        *,
        max_steps: int | None = None,
        max_seconds: float | None = None,
        _suppress_start: bool = False,
        _conversation_id: str | None = None,
    ) -> tuple[str, str]:
        """The async twin of ``start_conversation``: the greeting awaits its model call."""
        try:
            if not _suppress_start:  # a stopped context makes no greeting call
                refuse_stopped_context(self._context)
            # Start conversation using enhanced FSM manager
            # a logged start mints its id here so the greeting can be logged (start_event_id)
            minted = start_event_id(self, _suppress_start, _conversation_id)
            given = _conversation_id or minted
            kept_id: dict[str, Any] = (
                {} if given is None else {"conversation_id": given}
            )
            with start_event_scope(self, minted):
                conversation_id, response = await acall(
                    self.fsm_manager,
                    "start_conversation",
                    self.fsm_id,
                    initial_context=initial_context,
                    suppress_start=_suppress_start,
                    **kept_id,
                    **budget_kwargs(self, max_steps, max_seconds),
                )

            # Track conversation and initialize stack
            with self._stack_lock:
                self.conversation_stacks[conversation_id] = [
                    FSMStackFrame(
                        fsm_definition=self.fsm_definition,
                        conversation_id=conversation_id,
                        fsm_id=self.fsm_id,
                    )
                ]
                self._last_accessed[conversation_id] = time.monotonic()

            if not _suppress_start:  # a restore writes its own record (restore_session)
                await arecord_started(self, conversation_id)
            return conversation_id, response

        except (ValueError, FSMError):
            raise
        except Exception as e:
            raise _unexpected_error(
                e, "Error starting conversation", "Failed to start conversation"
            ) from e

    def converse(self, user_message: str, conversation_id: str) -> str:
        """Process one user message with the 2-pass turn and return the reply.

        The reply is the empty string when the turn ended on a silent state
        (empty ``response_instructions``), which makes no Pass-2 call and records
        the user message only. A second turn on a busy conversation raises
        ``FSMError`` and never waits.
        """
        return run_sync(self.aconverse(user_message, conversation_id))

    async def aconverse(self, user_message: str, conversation_id: str) -> str:
        """The async twin of ``converse``: the event loop runs other tasks while the model
        calls are awaited. A second turn on a busy conversation is refused, never waited for."""
        with _turn_errors("processing", "process"):
            # A call state's request (a cancelled settle, a restore) is applied BEFORE the turn
            # resolves its frame, so the message goes to the child it pushes.
            before = await settle(self, conversation_id)
            before = await upkeep_before_turn(self, conversation_id, before)
            # _get_current_fsm_conversation_id already refreshed _last_accessed.
            current_fsm_id = self._get_current_fsm_conversation_id(conversation_id)
            with event_scope(self, conversation_id):
                response: str = await acall(
                    self.fsm_manager, "process_message", current_fsm_id, user_message
                )
            # Auto-save session if store is configured: the committed turn is saved BEFORE
            # the end settle (an error or a cancel there must not skip it), see `_settle_after`
            _auto_save_session(self, conversation_id)
            after = await _settle_after(self, conversation_id)
            joined = _with_greetings(response, before, after)
            return response if joined is None else joined

    def advance(self, conversation_id: str) -> AdvanceResult:
        """Run one step of the current state with no user message.

        The same turn as ``converse`` (handlers, extraction, transition
        evaluation, Pass 2 from the post-transition state, session auto-save),
        resolved on the top of the FSM stack; nothing is appended to the history
        for a user and prompts carry no user message.

        Returns an ``AdvanceResult``: the state before and after, the transition
        outcome, the reply (``None`` for a silent state), ``ended`` and
        ``suspended`` (``Reason.AWAITING_NOTICE`` or ``Reason.AWAITING_APPROVAL``
        when the step left the conversation waiting).

        Raises ``ValueError`` for an unknown conversation ID and ``FSMError`` when
        the conversation has ended, a turn is already running for it, or the step
        failed. A Pass-2 or POST_PROCESSING failure restores the whole turn; a
        failure in a Pass-1 handler keeps what Pass 1 already committed.
        """
        return run_sync(self.aadvance(conversation_id))

    async def aadvance(self, conversation_id: str) -> AdvanceResult:
        """The async twin of ``advance`` (see ``aconverse``)."""
        with _turn_errors("advancing without a", "advance without a"):
            before = await settle(self, conversation_id)
            before = await upkeep_before_turn(self, conversation_id, before)
            current_fsm_id = self._get_current_fsm_conversation_id(conversation_id)
            with event_scope(self, conversation_id):
                result: AdvanceResult = await acall(
                    self.fsm_manager, "advance", current_fsm_id
                )
            _auto_save_session(self, conversation_id)
            after = await _settle_after(self, conversation_id)
            if before or after:
                result = result.model_copy(
                    update={"response": _with_greetings(result.response, before, after)}
                )
            waiting = None if result.ended else suspension_of(self, conversation_id)
            return result if waiting is None else _stamped(result, waiting)

    def converse_stream(self, user_message: str, conversation_id: str) -> Iterator[str]:
        """Process a message, streaming the reply.

        Pass 1 (extraction and transitions) runs fully, then Pass 2 yields the
        reply chunks as they arrive; nothing when the turn ended on a silent
        state. The conversation id is resolved at CALL time (``ValueError`` if
        unknown, and the idle timer is refreshed), so a stream that was created
        and not yet iterated cannot skip validation or be reaped as stale.
        """
        return iterate_sync(
            _open_stream(
                self,
                conversation_id,
                "streaming",
                "stream",
                "process_message_stream",
                user_message,
            )
        )

    def aconverse_stream(
        self, user_message: str, conversation_id: str
    ) -> AsyncGenerator[str, None]:
        """The async twin of ``converse_stream``: a plain function (the id is checked now)
        that returns a lazy async generator; ``async for`` over it yields the same chunks."""
        return _open_stream(
            self,
            conversation_id,
            "streaming",
            "stream",
            "process_message_stream",
            user_message,
        )

    def advance_stream(self, conversation_id: str) -> Iterator[str]:
        """Run one step of the current state with no user message, streaming
        the reply.

        The stream form of ``advance``: the same turn, resolved on the top of
        the FSM stack at CALL time (``ValueError`` for an unknown ID), run
        lazily. A silent state yields no chunk. Read the outcome afterwards
        with ``get_current_state`` and ``has_conversation_ended``. The
        conversation is claimed at the first ``next()`` (``FSMError`` when it
        has ended or a turn is already running) and released when the stream
        finishes, fails or is closed; a stream closed early keeps the partial
        reply in the history and keeps the step.
        """
        return iterate_sync(
            _open_stream(
                self,
                conversation_id,
                "streaming a step without a",
                "stream a step without a",
                "advance_stream",
            )
        )

    def aadvance_stream(self, conversation_id: str) -> AsyncGenerator[str, None]:
        """The async twin of ``advance_stream`` (see ``aconverse_stream``)."""
        return _open_stream(
            self,
            conversation_id,
            "streaming a step without a",
            "stream a step without a",
            "advance_stream",
        )
