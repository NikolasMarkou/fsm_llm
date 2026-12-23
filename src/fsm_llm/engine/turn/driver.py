"""The turn drivers of ``MessagePipeline`` (``DriverMixin``): one turn or streamed turn, for a
message (``process``) or without one (``advance``). Each is an async body; the sync names are
wrappers over it.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing

from fsm_llm.aio import asteps, iterate_sync, run_sync
from fsm_llm.constants import METADATA_KEY_TRANSITION_CLASSIFICATION
from fsm_llm.core.definitions import (
    CONTEXT_KEY_CUT_OFF,
    AdvanceResult,
    FSMError,
    FSMInstance,
)
from fsm_llm.handlers import HandlerTiming
from fsm_llm.logging import logger

from .records import _TurnRecord, _TurnSnapshot
from .surface import _PipelineSurface


def _logged_as(
    conversation_id: str, steps: AsyncGenerator[str, None]
) -> AsyncGenerator[str, None]:
    """``steps`` with the turn's logger context (``conversation_id``, ``package``) bound only
    WHILE a step runs: loguru resets its token in the Context that set it, and a stream may be
    closed in another one (the asyncgen finalizer)."""
    return asteps(
        lambda: logger.contextualize(
            conversation_id=conversation_id, package="fsm_llm"
        ),
        steps,
    )


def _clear_turn_records(instance: FSMInstance) -> None:
    """Drop what belongs to the previous turn alone, in both turn bodies.

    The cut-off record and the two introspection records: a silent state runs no
    Pass 2, a stream has no response object and a BLOCKED or DETERMINISTIC turn runs no
    classifier, so an earlier reply or tie decision would otherwise show as this turn's.
    """
    # A transition classification record belongs to its turn: clear it AFTER the snapshot so a rolled-back turn restores the prior records.
    instance.context.metadata.pop(METADATA_KEY_TRANSITION_CLASSIFICATION, None)
    instance.context.data.pop(CONTEXT_KEY_CUT_OFF, None)
    instance.last_transition_decision = None
    instance.last_response_generation = None


class DriverMixin(_PipelineSurface):
    """The turn and stream turn drivers: async bodies with their sync wrappers."""

    # ----------------------------------------------------------
    # Full 2-pass processing
    # ----------------------------------------------------------

    def process(self, instance: FSMInstance, message: str, conversation_id: str) -> str:
        """``run_sync`` over ``aprocess``, the one body."""
        return run_sync(self.aprocess(instance, message, conversation_id))

    async def aprocess(
        self, instance: FSMInstance, message: str, conversation_id: str
    ) -> str:
        """Execute the full 2-pass message processing pipeline.

        Pass 1: PRE_PROCESSING handlers → data extraction → context update →
                transition evaluation → state transition
        Pass 2: POST_PROCESSING handlers → response generation

        Args:
            instance: The FSM instance (already validated as non-terminal).
            message: User message to process.
            conversation_id: Conversation identifier.

        Returns:
            Generated response message; the empty string when the turn ended
            on a silent state (empty ``response_instructions``).
        """
        turn = await self._run_turn(instance, message, conversation_id)
        return turn.response or ""

    def advance(self, instance: FSMInstance, conversation_id: str) -> AdvanceResult:
        """``run_sync`` over ``aadvance``, the one body."""
        return run_sync(self.aadvance(instance, conversation_id))

    async def aadvance(
        self, instance: FSMInstance, conversation_id: str
    ) -> AdvanceResult:
        """Run one turn of the current state with no user message.

        The same turn body as ``process`` (snapshot and rollback, handler
        timings, extraction, transition evaluation, Pass 2). Differences: the
        prompts carry no user message, and a silent state (empty
        ``response_instructions``) makes no Pass-2 LLM call and appends nothing
        to the history.

        Args:
            instance: The FSM instance (already validated as non-terminal).
            conversation_id: Conversation identifier.

        Returns:
            The ``AdvanceResult`` of the step.

        Raises:
            FSMError: the current state is terminal (no transition evaluation
                can run), or anything the turn body raises, after its rollback.
        """
        self._require_non_terminal(instance, conversation_id)
        turn = await self._run_turn(instance, None, conversation_id)
        if turn.transition_outcome is None:
            raise FSMError(f"Cannot advance from terminal state '{turn.state_before}'")
        state_after = self.get_state(instance, conversation_id)
        ended = not state_after.transitions
        return AdvanceResult(
            state_before=turn.state_before,
            state_after=turn.state_after,
            transition_outcome=turn.transition_outcome,
            response=turn.response,
            ended=ended,
            result=state_after.result if ended else None,
        )

    def _require_non_terminal(
        self, instance: FSMInstance, conversation_id: str
    ) -> None:
        """Raise ``FSMError`` before any work when the current state is terminal.

        Contract: the one guard of ``advance`` and ``advance_stream``, so the
        two agree: a terminal state runs no extraction, no handler and no LLM
        call, and leaves the history alone.
        """
        if not self.get_state(instance, conversation_id).transitions:
            raise FSMError(
                f"Cannot advance from terminal state '{instance.current_state}'"
            )

    async def _run_turn(
        self, instance: FSMInstance, user_message: str | None, conversation_id: str
    ) -> _TurnRecord:
        """Run one turn of the current state: the single turn body, an ``async def`` that
        ``process`` and ``advance`` drive through ``run_sync``.

        Contract: ``user_message`` is the user's text, or ``None`` for a turn with no user message.
        Returns the ``_TurnRecord`` of a successful turn; on failure the exception propagates after
        a rollback. An ``Exception`` of the PRE_PROCESSING handlers, the POST_PROCESSING handlers
        or Pass 2, and a cancel or an interrupt anywhere, restore the whole pre-turn snapshot. An
        ``Exception`` of Pass 1 keeps what Pass 1 committed and restores only the two introspection
        records.
        """
        # One turn body for a message turn and a message-free step; never add a second copy of this sequence for the no-message case.
        # Contextualize propagates conversation_id to all downstream logger
        # calls on this thread (llm/, core/transition_evaluator.py, etc.)
        with logger.contextualize(conversation_id=conversation_id, package="fsm_llm"):
            # Snapshot state, data, working memory and metadata by deep copy BEFORE Pass 1 (it mutates values in place); handler I/O is never undone.
            snapshot = _TurnSnapshot.capture(instance)
            turn = _TurnRecord(state_before=snapshot.state, state_after=snapshot.state)

            try:
                _clear_turn_records(instance)

                # PRE_PROCESSING has its own restore-on-exception block and Pass 1 stays outside both blocks: it owns its scoped partial-commit rollbacks.
                # POST_PROCESSING shares the try of Pass 2 on purpose, so its failure also rolls back the committed Pass 1; never split it into its own block.
                try:
                    # Execute pre-processing handlers
                    self.execute_handlers(
                        instance,
                        HandlerTiming.PRE_PROCESSING,
                        current_state=instance.current_state,
                    )
                except Exception:
                    # Restore the pre-turn in-memory state so the turn is atomic.
                    # Covers all handler-mutable fields, not just state+data.
                    snapshot.restore(instance)
                    raise

                # Pass 1: Data extraction + transition evaluation + execution
                try:
                    (
                        extraction_response,
                        transition_occurred,
                        previous_state,
                    ) = await self._aexecute_extraction_and_transition_pass(
                        instance, user_message, conversation_id, turn=turn
                    )
                except Exception:
                    # Pass 1 keeps what it committed (the comment above), but the
                    # two records cleared at the turn start are introspection only:
                    # the failed turn leaves the previous ones.
                    snapshot.restore_turn_records(instance)
                    raise

                try:
                    # Execute post-processing handlers (after potential transition)
                    # A failure here shares the except block of Pass 2 and rolls back the committed Pass 1 transition too.
                    self.execute_handlers(
                        instance,
                        HandlerTiming.POST_PROCESSING,
                        current_state=instance.current_state,
                    )

                    # Pass 2: Response generation based on final state
                    turn.response = await self._execute_response_generation_pass(
                        instance,
                        user_message,
                        extraction_response,
                        transition_occurred,
                        previous_state,
                        conversation_id,
                    )
                    turn.state_after = instance.current_state
                    return turn
                except Exception:
                    # Restore the pre-turn in-memory state so the turn is atomic.
                    # Covers all handler-mutable fields, not just state+data.
                    # This ALSO undoes Pass 1's already-committed state
                    # transition + extracted data when the exception originated in
                    # POST_PROCESSING (see the comment above), not only when
                    # it originated in Pass 2.
                    snapshot.restore(instance)
                    raise
            except (
                asyncio.CancelledError,
                GeneratorExit,
                KeyboardInterrupt,
                SystemExit,
            ):
                # A cancelled turn is rolled back whole, Pass 1 included: this one arm wraps everything after the snapshot; restore, then re-raise, never swallow.
                # An interrupt (KeyboardInterrupt, SystemExit) is rolled back the same way so a retry does not step twice; never widen this to BaseException or wrap it.
                # GeneratorExit here is the close of a suspended coroutine with no partial reply to keep; never add it to `_stream_turn`, where it is abandonment.
                snapshot.restore(instance)
                raise

    def process_stream(
        self, instance: FSMInstance, message: str, conversation_id: str
    ) -> Iterator[str]:
        """Execute 2-pass processing, streaming Pass 2 tokens.

        Pass 1 runs fully (extraction + transition). Pass 2 yields
        response tokens as they arrive from the LLM. ``iterate_sync`` over
        ``aprocess_stream``, the one body.

        Args:
            instance: The FSM instance (already validated as non-terminal).
            message: User message to process.
            conversation_id: Conversation identifier.

        Yields:
            String chunks of the response as they arrive.
        """
        return iterate_sync(self.aprocess_stream(instance, message, conversation_id))

    def aprocess_stream(
        self, instance: FSMInstance, message: str, conversation_id: str
    ) -> AsyncGenerator[str, None]:
        """The async twin of ``process_stream``: an async generator over the stream turn body."""
        return _logged_as(
            conversation_id, self._stream_turn(instance, message, conversation_id)
        )

    def advance_stream(
        self, instance: FSMInstance, conversation_id: str
    ) -> Iterator[str]:
        """Run one turn of the current state with no user message, streaming Pass 2.

        The same stream turn body as ``process_stream``. Differences: the
        prompts carry no user message, and a silent state (empty
        ``response_instructions``) yields no chunk, makes no Pass-2 LLM call
        and appends nothing to the history. ``iterate_sync`` over
        ``aadvance_stream``.

        Args:
            instance: The FSM instance.
            conversation_id: Conversation identifier.

        Yields:
            String chunks of the reply as they arrive; nothing for a silent
            state.

        Raises:
            FSMError: at the first ``next()`` when the current state is
                terminal, or anything the turn body raises, after its rollback.
        """
        return iterate_sync(self.aadvance_stream(instance, conversation_id))

    async def aadvance_stream(
        self, instance: FSMInstance, conversation_id: str
    ) -> AsyncGenerator[str, None]:
        """The async twin of ``advance_stream`` (the terminal check runs at the first step)."""
        self._require_non_terminal(instance, conversation_id)
        async with aclosing(
            _logged_as(
                conversation_id, self._stream_turn(instance, None, conversation_id)
            )
        ) as chunks:
            async for chunk in chunks:
                yield chunk

    async def _stream_turn(
        self, instance: FSMInstance, user_message: str | None, conversation_id: str
    ) -> AsyncGenerator[str, None]:
        """Run one turn of the current state, streaming Pass 2: the single stream turn body (the sync
        stream is ``iterate_sync`` over it).

        Contract: ``user_message`` is the user's text, or ``None`` for a turn with no user message.
        Yields the reply chunks. The rollback rules are those of ``_run_turn``; ``GeneratorExit``
        (a consumer that stopped) restores nothing. The entries wrap it in ``_logged_as``.
        """
        # One stream turn body for a message turn and a message-free step; never add a second generator or fold this body into `_run_turn`.
        # Snapshot before Pass 1 here too (the guard of `_run_turn` never runs for a stream); the inner arms catch Exception only, so GeneratorExit keeps the partial reply.
        snapshot = _TurnSnapshot.capture(instance)

        try:
            # The same clear as in `_run_turn`, after the snapshot; never drop it from the stream body.
            _clear_turn_records(instance)

            # As in `_run_turn`: PRE_PROCESSING has its own restore block, Pass 1 stays unwrapped and POST_PROCESSING shares the try of the stream Pass 2.
            try:
                # Execute pre-processing handlers
                self.execute_handlers(
                    instance,
                    HandlerTiming.PRE_PROCESSING,
                    current_state=instance.current_state,
                )
            except Exception:
                # Restore the pre-turn in-memory state so the streaming turn is
                # atomic. Covers all handler-mutable fields. GeneratorExit deliberately
                # does NOT reach here.
                snapshot.restore(instance)
                raise

            # Pass 1: Data extraction + transition (runs fully)
            try:
                (
                    extraction_response,
                    transition_occurred,
                    previous_state,
                ) = await self._aexecute_extraction_and_transition_pass(
                    instance, user_message, conversation_id
                )
            except Exception:
                # Same as process(): only the two cleared records come back.
                snapshot.restore_turn_records(instance)
                raise

            try:
                # Execute post-processing handlers
                #
                # A failure here shares the except block below with
                # Pass 2's streaming call -- see the comment above this
                # method's PRE_PROCESSING try.
                self.execute_handlers(
                    instance,
                    HandlerTiming.POST_PROCESSING,
                    current_state=instance.current_state,
                )

                # Pass 2: Stream response generation
                async with aclosing(
                    self._stream_response_generation_pass(
                        instance,
                        user_message,
                        extraction_response,
                        transition_occurred,
                        previous_state,
                        conversation_id,
                    )
                ) as chunks:
                    async for chunk in chunks:
                        yield chunk
            except Exception:
                # Restore the pre-turn in-memory state so the streaming turn is
                # atomic. Covers all handler-mutable fields. GeneratorExit deliberately
                # does NOT reach here.
                snapshot.restore(instance)
                raise
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            # As in `_run_turn`: a cancel or an interrupt rolls the whole turn back and keeps no partial reply; `aclose` is abandonment and never reaches this arm.
            snapshot.restore(instance)
            raise
