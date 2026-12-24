"""The turn entries of ``API`` (``TurnEntriesMixin``): ``start_conversation``, ``converse``,
``advance``, their async twins, and the helpers every entry shares.
"""

from __future__ import annotations

import time
from typing import Any

from fsm_llm.aio import acall, run_sync
from fsm_llm.core.definitions import AdvanceResult
from fsm_llm.engine.kinds.call_inputs import (
    InputSide,
    filter_caller_inputs,
    outcome_names,
)
from fsm_llm.logging import logger

from .budget import budget_kwargs
from .calls import settle, upkeep_before_turn
from .events import (
    arecord_started,
    event_scope,
    start_event_id,
    start_event_scope,
)
from .helpers import api_errors, refuse_stopped_context
from .notices import suspension_of
from .run import _stamped
from .stack import FSMStackFrame
from .surface import _ApiSurface

# The helpers below are module-level functions, not API methods (a self call is a Mock under `Mock(spec=API)`).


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


# An Exception of the END settle never loses the committed turn; never catch a cancel here.
async def _settle_after(api: _ApiSurface, conversation_id: str) -> list[str]:
    """The END settle of a turn entry, after the turn committed.

    Returns the greetings of the children pushed (empty when settle raised an ``Exception``,
    which is a WARNING). A root another entry settles is not refused: its holder looks again
    (``wake``).
    """
    try:
        return await settle(api, conversation_id, wake=True)
    except Exception as error:
        logger.warning(
            f"Post-turn settle of conversation {conversation_id} failed; the next entry "
            "re-requests a call that never started, ends a tool call that did start "
            "(run_lost) and retries the pop of a frame call that ended: "
            f"{type(error).__name__}: {error}"
        )
        return []


class TurnEntriesMixin(_ApiSurface):
    """The turn entries of ``API``: start a conversation and run one turn."""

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
        A result key of the FSM in ``initial_context`` is dropped with a WARNING: a seeded
        record would skip the state that writes it, its approval included.
        ``_suppress_start`` and ``_conversation_id`` are internal: a restore skips
        the arrival effects and the greeting, a resume keeps its id.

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
        with api_errors("Error starting conversation", "Failed to start conversation"):
            if not _suppress_start:  # a stopped context makes no greeting call
                refuse_stopped_context(self._context)
                # Never filter a restore: its result keys come from the log and are the run's own.
                if isinstance(initial_context, dict):
                    initial_context = filter_caller_inputs(
                        initial_context,
                        side=InputSide.IN_PROCESS,
                        source="initial_context",
                        owned=outcome_names(self.fsm_definition),
                    )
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

            if not _suppress_start:  # a restore writes its own record
                await arecord_started(self, conversation_id)
            return conversation_id, response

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
        with api_errors("Error processing message", "Failed to process message"):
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
            after = await _settle_after(self, conversation_id)
            joined = _with_greetings(response, before, after)
            return response if joined is None else joined

    def advance(self, conversation_id: str) -> AdvanceResult:
        """Run one step of the current state with no user message.

        The same turn as ``converse`` (extraction, transition
        evaluation, Pass 2 from the post-transition state),
        resolved on the top of the FSM stack; nothing is appended to the history
        for a user and prompts carry no user message.

        Returns an ``AdvanceResult``: the state before and after, the transition
        outcome, the reply (``None`` for a silent state), ``ended`` and
        ``suspended`` (``Reason.AWAITING_NOTICE`` or ``Reason.AWAITING_APPROVAL``
        when the step left the conversation waiting).

        Raises ``ValueError`` for an unknown conversation ID and ``FSMError`` when
        the conversation has ended, a turn is already running for it, or the step
        failed. A Pass-2 failure restores the whole turn; a failure in Pass 1 keeps
        what Pass 1 already committed.
        """
        return run_sync(self.aadvance(conversation_id))

    async def aadvance(self, conversation_id: str) -> AdvanceResult:
        """The async twin of ``advance`` (see ``aconverse``)."""
        with api_errors(
            "Error advancing without a message", "Failed to advance without a message"
        ):
            before = await settle(self, conversation_id)
            before = await upkeep_before_turn(self, conversation_id, before)
            current_fsm_id = self._get_current_fsm_conversation_id(conversation_id)
            with event_scope(self, conversation_id):
                result: AdvanceResult = await acall(
                    self.fsm_manager, "advance", current_fsm_id
                )
            after = await _settle_after(self, conversation_id)
            if before or after:
                result = result.model_copy(
                    update={"response": _with_greetings(result.response, before, after)}
                )
            waiting = None if result.ended else suspension_of(self, conversation_id)
            return result if waiting is None else _stamped(result, waiting)
