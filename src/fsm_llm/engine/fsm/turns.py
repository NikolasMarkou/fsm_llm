"""The turn path of ``FSMManager`` (``TurnsMixin``): the turn guard, the locked turn (an
``async def`` body, the sync names drive it through ``run_sync``), the lazy locked stream and
the ERROR handlers. ``conv_lock`` is only ever taken non-blocking here.
"""

from __future__ import annotations

import asyncio
import threading
import traceback
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator
from contextlib import aclosing, contextmanager
from typing import TYPE_CHECKING, Any, TypeVar

from fsm_llm.aio import acall, acall_stream, iterate_sync, run_sync
from fsm_llm.core.definitions import (
    AdvanceResult,
    FSMError,
    FSMInstance,
    RunBudgetExceededError,
)
from fsm_llm.engine.events import (
    StateMemo,
    abegin_turn,
    aend_turn,
    end_closed_turn,
    open_turn,
    record_budget_spent,
)
from fsm_llm.handlers import HandlerTiming

from .helpers import (
    _conversation_entry,
    _unexpected_turn_failure,
    with_conversation_context,
)

if TYPE_CHECKING:
    from fsm_llm.core.definitions import FSMDefinition, State
    from fsm_llm.engine.turn import MessagePipeline

    from .budget import TurnBudget
    from .gate import GateTicket, TurnGate


# Return type of one turn: ``str`` for a message, ``AdvanceResult`` for a step.
_TurnT = TypeVar("_TurnT")


def _claim_turn(
    manager: TurnsMixin, conversation_id: str
) -> tuple[TurnGate, GateTicket | None]:
    """Claim ``conversation_id`` for one turn under ``manager._lock``; return ``(conv_lock, ticket)``.

    The one claim of a turn and of a stream's first step. ``_lock`` is held for the claim
    only. The ticket goes to ``_release_turn``, so the release does not depend on the
    Context it runs in. A turn the lifetime budget refuses leaves nothing claimed and
    writes one ``decision`` event outside every manager lock.
    """
    try:
        with manager._lock:
            _, conv_lock = _conversation_entry(
                manager, conversation_id, missing_lock="keyerror"
            )
            ticket = manager._enter_turn(conversation_id, conv_lock)
    except RunBudgetExceededError as refused:
        record_budget_spent(refused)
        raise
    return conv_lock, ticket


def _release_turn(
    manager: TurnsMixin,
    conversation_id: str,
    conv_lock: TurnGate,
    ticket: GateTicket | None,
) -> None:
    """Undo ``_claim_turn``: drop the id from ``_active_turns`` (taking no lock), then release
    by ticket (any Context, any thread), or plainly for a bare lock."""
    manager._active_turns.discard(conversation_id)
    if ticket is None:
        conv_lock.release()
    else:
        conv_lock.release(ticket)


@contextmanager
def _turn_arms(
    manager: TurnsMixin, conversation_id: str, message: str | None, log: Any
) -> Iterator[FSMInstance]:
    """The terminal check, the user message and the error arms of one locked turn or stream.

    The caller holds ``conv_lock`` and runs its pipeline entry in the block. A terminal state
    raises ``FSMError`` before anything is added. ``message`` is added as the user exchange
    and popped again by whatever leaves the block with an exception, unless a reply follows
    it by then. An ``FSMError`` is re-raised as it is and any other ``Exception`` as an
    ``FSMError`` chained from it, both after the ERROR handlers; an interrupt, a cancel and
    a ``GeneratorExit`` are re-raised bare with no handler.
    """
    instance = manager.instances[conversation_id]
    if not manager.resolve_state_definition(instance, conversation_id).transitions:
        raise FSMError(
            f"Conversation has ended - current state '{instance.current_state}' is terminal"
        )

    if message is not None:
        instance.context.conversation.add_user_message(message)

    try:
        yield instance
    except FSMError as e:
        manager._rollback_user_message(instance, message, log)
        # An FSMError fires the ERROR handlers like any other failure, then is re-raised unwrapped; never restore the bare rollback-and-raise.
        manager._fire_error_handlers(instance, e, log)
        raise
    except (KeyboardInterrupt, SystemExit, GeneratorExit, asyncio.CancelledError):
        # Stay before `except Exception` and re-raise bare (never wrap in FSMError, never run ERROR handlers); the pop removes a trailing user message only, a kept partial reply stays.
        manager._rollback_user_message(instance, message, log)
        raise
    except Exception as e:
        failure = _unexpected_turn_failure(log, message, e)
        manager._rollback_user_message(instance, message, log)
        manager._fire_error_handlers(instance, e, log)
        raise failure from e


class TurnsMixin:
    """The turn path of ``FSMManager``: claim the conversation, run one turn or streamed turn,
    release it."""

    if TYPE_CHECKING:
        # Provided by ``FSMManager`` (declared for mypy only).
        _lock: threading.Lock
        _conversation_locks: dict[str, TurnGate]
        _active_turns: set[str]
        _out_of_turn_handlers: set[str]
        _turn_budgets: dict[str, TurnBudget]
        _state_memos: dict[str, StateMemo]
        instances: dict[str, FSMInstance]
        _pipeline: MessagePipeline

        def resolve_state_definition(
            self, instance: FSMInstance, conversation_id: str | None = None
        ) -> State: ...

        def get_fsm_definition(self, fsm_id: str) -> FSMDefinition: ...

    def _enter_turn(
        self, conversation_id: str, conv_lock: TurnGate
    ) -> GateTicket | None:
        """Claim ``conversation_id`` for one turn; caller holds ``self._lock``.

        Raises ``FSMError`` when a turn is already in flight for this conversation on ANY
        thread or task (same-thread re-entry included, which the gate alone would let
        through) or when ``conv_lock`` is held elsewhere. On success the caller MUST undo
        the claim in a ``finally`` through ``_release_turn``, with the returned ticket
        (``None`` for a lock that is not a ``TurnGate``). The lifetime budget is charged
        here and nowhere else: a spent one raises ``RunBudgetExceededError`` with the
        claim UNDONE.
        """
        # Turn-level guard against a handler that nests `converse` on its own conversation; never make `conv_lock` a plain lock or take `_lock` in the release path.
        if conversation_id in self._active_turns:
            raise FSMError(f"Conversation {conversation_id} is already being processed")
        # The same rule for the two timings with no turn in flight: update_context and
        # end_conversation dispatch handlers under the gate with nothing in
        # ``_active_turns`` (so ``peek_turn`` keeps reporting "no turn"), and the gate
        # lets their thread back in. A second set, never ``_active_turns`` itself.
        if conversation_id in self._out_of_turn_handlers:
            raise FSMError(
                f"Conversation {conversation_id} is already being processed "
                "by an update_context or end_conversation handler"
            )
        if not conv_lock.acquire(blocking=False):
            raise FSMError(
                f"Conversation {conversation_id} is already being processed by another thread"
            )
        ticket = getattr(conv_lock, "current_ticket", lambda: None)()
        self._active_turns.add(conversation_id)
        # A spent budget undoes the claim before raising; no event log write under `_lock`.
        budget = self._turn_budgets.get(conversation_id)
        if budget is not None:
            try:
                budget.charge(self.instances[conversation_id].current_state)
            except BaseException:
                _release_turn(self, conversation_id, conv_lock, ticket)
                raise
        return ticket

    @contextmanager
    def _handlers_out_of_turn(self, conversation_id: str) -> Iterator[None]:
        """Mark ``conversation_id`` while handlers run with no turn in flight.

        While the mark is set ``_enter_turn`` refuses a turn on the id. Takes no lock. Only
        the call that set the mark clears it, so a nested dispatch leaves it.
        """
        outermost = conversation_id not in self._out_of_turn_handlers
        self._out_of_turn_handlers.add(conversation_id)
        try:
            yield
        finally:
            if outermost:
                self._out_of_turn_handlers.discard(conversation_id)

    @with_conversation_context
    def process_message(
        self, conversation_id: str, message: str, log: Any = None
    ) -> str:
        """Process a user message with the 2-pass turn and return the reply.

        Pass 1 extracts data, evaluates transitions and moves the state; Pass 2 writes
        the reply from the final state. Raises ``FSMError`` for an unknown conversation,
        a turn already in flight, a terminal state or a failed turn.
        """
        reply: str = run_sync(self.aprocess_message(conversation_id, message, log=log))
        return reply

    @with_conversation_context
    async def aprocess_message(
        self, conversation_id: str, message: str, log: Any = None
    ) -> str:
        """The async twin of ``process_message`` and the one body. The pipeline entry goes
        through ``acall``, so a patch of ``process`` still intercepts in sync mode."""
        return await self._run_locked_turn(
            conversation_id,
            message,
            log,
            lambda instance: acall(
                self._pipeline, "process", instance, message, conversation_id
            ),
        )

    @with_conversation_context
    def advance(self, conversation_id: str, log: Any = None) -> AdvanceResult:
        """Run one turn of the current state with no user message.

        The same locked turn as ``process_message`` (it raises the same way), with no user
        exchange appended to the history.
        """
        step: AdvanceResult = run_sync(self.aadvance(conversation_id, log=log))
        return step

    @with_conversation_context
    async def aadvance(self, conversation_id: str, log: Any = None) -> AdvanceResult:
        """The async twin of ``advance``: the same locked turn with no user message."""
        return await self._run_locked_turn(
            conversation_id,
            None,
            log,
            lambda instance: acall(
                self._pipeline, "advance", instance, conversation_id
            ),
        )

    async def _run_locked_turn(
        self,
        conversation_id: str,
        message: str | None,
        log: Any,
        run: Callable[[FSMInstance], Awaitable[_TurnT]],
    ) -> _TurnT:
        """Claim the conversation, run one turn through ``run`` (the pipeline entry), release
        it. ``message`` of ``None`` is a turn with no user message."""
        # One locked turn for a message turn and a message-free step; never copy this block for the no-message case.
        conv_lock, ticket = _claim_turn(self, conversation_id)
        # The event log's turn boundary lives here, not in the pipeline; the error is captured as its type by `except BaseException`, never read from `sys.exc_info()`.
        turn = None
        error: type[BaseException] | None = None
        try:
            turn = open_turn(self, conversation_id, message)
            await abegin_turn(turn)
            return await self._process_message_locked(
                conversation_id, message, log, run
            )
        except BaseException as exc:
            error = type(exc)
            raise
        finally:
            try:
                # a coroutine being closed may not suspend
                if error is GeneratorExit:
                    end_closed_turn(turn)
                else:
                    await aend_turn(turn, error)
            finally:
                _release_turn(self, conversation_id, conv_lock, ticket)

    @with_conversation_context
    def process_message_stream(
        self, conversation_id: str, message: str, log: Any = None
    ) -> Iterator[str]:
        """Process a user message, streaming the Pass 2 response.

        Pass 1 (extraction and transitions) runs fully, then Pass 2 yields reply chunks
        as they arrive. Raises ``FSMError`` at CALL time for an unknown conversation;
        the returned lazy iterator claims the conversation at its first ``next()`` and
        raises there for a turn already in flight, a terminal state or a failed turn.
        """
        return iterate_sync(
            self.aprocess_message_stream(conversation_id, message, log=log)
        )

    @with_conversation_context
    def aprocess_message_stream(
        self, conversation_id: str, message: str, log: Any = None
    ) -> AsyncGenerator[str, None]:
        """The async twin of ``process_message_stream``: the same eager existence check,
        a lazy async generator, the claim at its first step."""
        return self._open_locked_stream(
            conversation_id,
            message,
            log,
            lambda instance: acall_stream(
                self._pipeline, "process_stream", instance, message, conversation_id
            ),
        )

    @with_conversation_context
    def advance_stream(self, conversation_id: str, log: Any = None) -> Iterator[str]:
        """Run one turn of the current state with no user message, streaming
        the Pass 2 reply.

        The same locked stream turn as ``process_message_stream`` (it raises the same
        way). A silent state yields no chunk.
        """
        return iterate_sync(self.aadvance_stream(conversation_id, log=log))

    @with_conversation_context
    def aadvance_stream(
        self, conversation_id: str, log: Any = None
    ) -> AsyncGenerator[str, None]:
        """The async twin of ``advance_stream`` (see ``aprocess_message_stream``)."""
        return self._open_locked_stream(
            conversation_id,
            None,
            log,
            lambda instance: acall_stream(
                self._pipeline, "advance_stream", instance, conversation_id
            ),
        )

    def _open_locked_stream(
        self,
        conversation_id: str,
        message: str | None,
        log: Any,
        run: Callable[[FSMInstance], AsyncGenerator[str, None]],
    ) -> AsyncGenerator[str, None]:
        """Validate the conversation now, return the lazy locked stream turn (an async generator).

        Raises ``FSMError`` at CALL time for an unknown conversation. The generator claims
        the turn guard and ``conv_lock`` at its first step and releases both when it
        finishes, fails or is closed. A never-iterated generator holds nothing.
        """
        # One locked stream turn for a message turn and a message-free step; never copy the closure below for the no-message case.
        with self._lock:
            if conversation_id not in self.instances:
                raise FSMError(f"Conversation {conversation_id} not found")

        # The prologue above never touches `conv_lock`: it is taken inside this nested closure so an abandoned generator leaks no lock; never a `self.`-attribute generator.
        async def _stream() -> AsyncGenerator[str, None]:
            # The claim repeats the existence check under ``self._lock``, so a
            # conversation that vanished between the call and the first step is caught.
            conv_lock, ticket = _claim_turn(self, conversation_id)
            # The event log's turn boundary, as in `_run_locked_turn` (see the comment there).
            turn = None
            error: type[BaseException] | None = None
            try:
                turn = open_turn(self, conversation_id, message)
                await abegin_turn(turn)
                with _turn_arms(self, conversation_id, message, log) as instance:
                    async with aclosing(run(instance)) as chunks:
                        async for chunk in chunks:
                            yield chunk
            except BaseException as exc:
                error = type(exc)
                raise
            finally:
                try:
                    await aend_turn(turn, error)
                finally:
                    _release_turn(self, conversation_id, conv_lock, ticket)

        return _stream()

    async def _process_message_locked(
        self,
        conversation_id: str,
        message: str | None,
        log: Any,
        run: Callable[[FSMInstance], Awaitable[_TurnT]],
    ) -> _TurnT:
        """Run one turn while holding the per-conversation lock."""
        state_id = self.instances[conversation_id].current_state
        log.info(f"Processing turn in state: {state_id}")
        with _turn_arms(self, conversation_id, message, log) as instance:
            return await run(instance)

    def _fire_error_handlers(
        self,
        instance: FSMInstance,
        exc: BaseException,
        log: Any,
    ) -> None:
        """Run the ERROR-timing handlers for ``exc`` (called from an ``except`` arm).

        Call only from an ``except Exception`` or ``except FSMError`` arm, after
        ``_rollback_user_message``, and never for an interrupt, a cancel or a
        ``GeneratorExit``. Takes no lock. If an ERROR handler raises, that exception is
        raised chained ``from exc`` and REPLACES ``exc``.
        """
        try:
            self._pipeline.execute_handlers(
                instance,
                HandlerTiming.ERROR,
                current_state=instance.current_state,
                error_context={
                    "_error": str(exc),
                    "_traceback": traceback.format_exc(),
                },
            )
        except Exception as handler_err:
            # The handler exception wins and the failure being unwound becomes its `__cause__` (both logged); never swallow it with a warning or gate on `handler.critical`.
            log.error(
                "ERROR-timing handler failed while unwinding a failed "
                f"turn: {handler_err} "
                f"(original failure being unwound: {exc!s})"
            )
            raise handler_err from exc

    @staticmethod
    def _rollback_user_message(
        instance: FSMInstance, message: str | None, log: Any
    ) -> None:
        """Remove the last user message from history so a retry does not duplicate it.

        Pops only when the last exchange is a user message (not a reply). ``message`` of
        ``None`` pops nothing: the last entry belongs to an earlier turn.
        """
        if message is None:
            return
        try:
            exchanges = instance.context.conversation.exchanges
            if exchanges and "user" in exchanges[-1]:
                exchanges.pop()
        except Exception as rollback_err:
            log.warning(
                f"Failed to rollback user message from conversation history: {rollback_err}"
            )
