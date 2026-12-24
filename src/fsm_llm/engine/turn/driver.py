"""The turn drivers of ``MessagePipeline`` (``DriverMixin``): one turn, for a
message (``aprocess``) or without one (``aadvance``). A sync turn steps the same bodies.
"""

from __future__ import annotations

import asyncio

from fsm_llm.constants import METADATA_KEY_TRANSITION_CLASSIFICATION
from fsm_llm.core.definitions import (
    AdvanceResult,
    FSMError,
    FSMInstance,
)
from fsm_llm.engine.kinds.base import ModelCallFailed
from fsm_llm.logging import logger

from .arrival import ended_result
from .records import _TurnRecord, _TurnSnapshot
from .surface import _PipelineSurface


def _clear_turn_records(instance: FSMInstance) -> None:
    """Drop what belongs to the previous turn alone.

    The introspection records: without the clear an earlier reply or tie decision would show as this turn's (a silent state runs no Pass 2, a BLOCKED or
    DETERMINISTIC turn runs no classifier).
    """
    # A transition classification record belongs to its turn: clear it AFTER the snapshot so a rolled-back turn restores the prior records.
    instance.context.metadata.pop(METADATA_KEY_TRANSITION_CLASSIFICATION, None)
    instance.last_transition_decision = None
    instance.last_response_generation = None


class DriverMixin(_PipelineSurface):
    """The turn driver."""

    # ----------------------------------------------------------
    # Full 2-pass processing
    # ----------------------------------------------------------

    async def aprocess(
        self, instance: FSMInstance, message: str, conversation_id: str
    ) -> str:
        """Execute the full 2-pass message processing pipeline.

        Pass 1: data extraction → context update → transition evaluation →
                state transition
        Pass 2: response generation

        ``instance`` is already validated as non-terminal. Returns the reply, or the
        empty string when the turn ended on a silent state.
        """
        turn = await self._run_turn(instance, message, conversation_id)
        return turn.response or ""

    async def aadvance(
        self, instance: FSMInstance, conversation_id: str
    ) -> AdvanceResult:
        """Run one turn of the current state with no user message.

        The same turn body as ``aprocess``, with no user message in the prompts. A silent
        state makes no Pass-2 LLM call and appends nothing to the history. Raises
        ``FSMError`` when the current state is terminal.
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
            result=ended_result(state_after, instance, (turn.state_before,))
            if ended
            else None,
        )

    def _require_non_terminal(
        self, instance: FSMInstance, conversation_id: str
    ) -> None:
        """Raise ``FSMError`` before any work when the current state is terminal.

        The guard of ``aadvance``: a terminal state runs no
        extraction and no LLM call, and leaves the history alone.
        """
        if not self.get_state(instance, conversation_id).transitions:
            raise FSMError(
                f"Cannot advance from terminal state '{instance.current_state}'"
            )

    async def _run_turn(
        self, instance: FSMInstance, user_message: str | None, conversation_id: str
    ) -> _TurnRecord:
        """Run one turn of the current state: the single turn body of ``aprocess`` and
        ``aadvance``.

        ``user_message`` is the user's text, or ``None`` for a turn with no user message.
        Rollback: an ``Exception`` of Pass 2, and a cancel or an interrupt anywhere, restore
        the whole pre-turn snapshot. An ``Exception`` of Pass 1 keeps what Pass 1 committed
        and restores only the introspection records. The effects of a tool are never undone.
        """
        # One turn body for a message turn and a message-free step; never add a second copy of this sequence for the no-message case.
        # Contextualize propagates conversation_id to every downstream logger call.
        with logger.contextualize(conversation_id=conversation_id, package="fsm_llm"):
            # Snapshot state, data, working memory and metadata by deep copy BEFORE Pass 1 (it mutates values in place); the effects of a tool are never undone.
            snapshot = _TurnSnapshot.capture(instance)
            turn = _TurnRecord(state_before=snapshot.state, state_after=snapshot.state)

            try:
                _clear_turn_records(instance)

                # Pass 1 stays outside the restore block of Pass 2: it owns its scoped partial-commit rollbacks.
                # Pass 1: Data extraction + transition evaluation + execution
                try:
                    (
                        extraction_response,
                        transition_occurred,
                        previous_state,
                    ) = await self._aexecute_extraction_and_transition_pass(
                        instance, user_message, conversation_id, turn=turn
                    )
                except ModelCallFailed as failed:
                    # no transition took the failed record: the turn never happened
                    snapshot.restore(instance)
                    raise failed.error from failed.error.__cause__
                except Exception:
                    # Pass 1 keeps what it committed; only the records cleared at the
                    # turn start come back, so the failed turn leaves the previous ones.
                    snapshot.restore_turn_records(instance)
                    raise

                try:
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
                    # This also undoes the transition and data Pass 1 committed.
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
                # GeneratorExit here is the close of a suspended coroutine with no partial reply to keep.
                snapshot.restore(instance)
                raise
