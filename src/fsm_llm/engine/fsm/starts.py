"""The start path of ``FSMManager`` (``StartsMixin``): ``start_conversation``, its async body
``astart_conversation`` and the cleanup of a failed start.

The lock registration under ``_lock`` and the ``TurnGate`` anchor below are contracts of
``test_fsm_lock_order.py``.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from fsm_llm.aio import acall, run_sync
from fsm_llm.constants import METADATA_KEY_NESTED_FRAME
from fsm_llm.core.definitions import FSMError, FSMInstance
from fsm_llm.handlers import HandlerTiming
from fsm_llm.logging import logger
from fsm_llm.runtime.stores import check_conversation_id

from .budget import check_turn_limits, open_budget
from .gate import TurnGate

if TYPE_CHECKING:
    import threading
    from contextlib import _GeneratorContextManager

    from fsm_llm.engine.turn import MessagePipeline

    from .budget import TurnBudget


def _seed_inherited_history(instance: FSMInstance) -> None:
    """Make the exchanges a push carried the history of the nested *instance*.

    Contract: ``push_fsm(preserve_history=True)`` (and a ``call`` state with the flag) puts the
    caller's exchanges under the reserved key ``_inherited_history``. They become this frame's own
    ``Conversation`` before its greeting, so its prompts render them in the normal history section
    under its own history cap, and the key leaves the context. An entry that is no
    ``{"user" | "system": text}`` is skipped. Without the key nothing changes.
    """
    carried = instance.context.data.pop("_inherited_history", None)
    if not isinstance(carried, list):
        return
    conversation = instance.context.conversation
    add = {
        "user": conversation.add_user_message,
        "system": conversation.add_system_message,
    }
    for exchange in carried:
        if not isinstance(exchange, dict) or len(exchange) != 1:
            continue
        ((role, text),) = exchange.items()
        if role in add and isinstance(text, str):
            add[role](text)


class StartsMixin:
    """The start path of ``FSMManager``: register a conversation, run START handlers, greet.

    Lock order: ``_lock`` then ``conv_lock``; the registration below takes only ``_lock``.
    """

    if TYPE_CHECKING:
        # Provided by ``FSMManager`` (declared for mypy only).
        _lock: threading.Lock
        _conversation_locks: dict[str, TurnGate]
        _turn_budgets: dict[str, TurnBudget]
        instances: dict[str, FSMInstance]
        _pipeline: MessagePipeline

        def _create_instance(self, fsm_id: str) -> FSMInstance: ...

        def _cleanup_conversation_resources(self, conversation_id: str) -> None: ...

        def _handlers_out_of_turn(
            self, conversation_id: str
        ) -> _GeneratorContextManager[None]: ...

        def _execute_handlers(
            self,
            timing: HandlerTiming,
            conversation_id: str,
            current_state: str | None = None,
            target_state: str | None = None,
            updated_keys: set[str] | None = None,
            error_context: dict[str, Any] | None = None,
        ) -> None: ...

    def start_conversation(
        self,
        fsm_id: str,
        initial_context: dict[str, Any] | None = None,
        *,
        suppress_start: bool = False,
        conversation_id: str | None = None,
        nested: bool = False,
        max_steps: int | None = None,
        max_seconds: float | None = None,
    ) -> tuple[str, str]:
        """Start new conversation: ``run_sync`` over ``astart_conversation``, the one body
        (its docstring has the arguments)."""
        return run_sync(
            self.astart_conversation(
                fsm_id,
                initial_context,
                suppress_start=suppress_start,
                conversation_id=conversation_id,
                nested=nested,
                max_steps=max_steps,
                max_seconds=max_seconds,
            )
        )

    async def astart_conversation(
        self,
        fsm_id: str,
        initial_context: dict[str, Any] | None = None,
        *,
        suppress_start: bool = False,
        conversation_id: str | None = None,
        nested: bool = False,
        max_steps: int | None = None,
        max_seconds: float | None = None,
    ) -> tuple[str, str]:
        """Start new conversation (the async body; the greeting awaits its model call).

        Args:
            fsm_id: FSM definition id to instantiate.
            initial_context: Optional initial context data.
            suppress_start: Resume path. When True the instance is created,
                registered and internal-key-seeded exactly as normal, but the
                arrival effects of the initial state, the START_CONVERSATION
                handler pass and the Pass-2 greeting are skipped, returning
                ``(conversation_id, "")``. A restore, ``fork`` and ``resume`` use
                it so they re-fire no start-of-conversation side effect and make no
                greeting call.
            conversation_id: Keep this id instead of minting a ``uuid4``. It must
                pass ``check_conversation_id`` (``EventPayloadError``, an
                ``FSMError``, otherwise) and not be live in ``instances``
                (``FSMError``): nothing is registered when it is refused.
            nested: The conversation is a pushed frame of another one (``push_fsm``, a ``call``
                or ``synthesize`` child, a frame ``fork`` or ``resume`` rebuilds): its terminal
                reply is not the last of the conversation, so Pass 2 does not say it is
                (``METADATA_KEY_NESTED_FRAME``). Default False: the root.
            max_steps: Lifetime turn budget of THIS conversation id (``converse``,
                ``advance`` and both streams each count one, a rolled-back or refused-as-
                terminal turn included, the greeting not): turn ``max_steps + 1`` raises
                ``RunBudgetExceededError("steps", max_steps, max_steps)``. ``None`` (default)
                is no limit. An int of at least 1, else ``ValueError`` before anything starts.
            max_seconds: Lifetime wall-clock budget from the start of this conversation,
                checked at the start of each turn (never mid-turn): a turn that starts
                after it is spent raises ``RunBudgetExceededError("seconds", ...)``. ``None``
                is no limit; a number above 0, else ``ValueError``.

        Returns:
            Tuple of (conversation_id, initial_response)
        """
        check_turn_limits(max_steps, max_seconds)
        instance = self._create_instance(fsm_id)
        if nested:
            instance.context.metadata[METADATA_KEY_NESTED_FRAME] = True
        explicit_id = conversation_id is not None
        if conversation_id is None:
            conversation_id = str(uuid.uuid4())
        else:
            check_conversation_id(conversation_id)
        log = logger.bind(conversation_id=conversation_id, package="fsm_llm")

        if initial_context is not None and not isinstance(initial_context, dict):
            raise FSMError(
                f"initial_context must be a dict, got {type(initial_context).__name__}"
            )
        if initial_context:
            instance.context.update(initial_context)
            log.info(f"Added initial context: {list(initial_context.keys())}")
        if nested:
            _seed_inherited_history(instance)

        instance.context.data.update(
            {
                "_conversation_id": conversation_id,
                "_conversation_start": datetime.now().isoformat(),
                "_timestamp": time.time(),
                "_fsm_id": fsm_id,
            }
        )

        with self._lock:
            if explicit_id and conversation_id in self.instances:
                raise FSMError(f"conversation id '{conversation_id}' is already live")
            self.instances[conversation_id] = instance
            # DECISION plan-2026-11-19T193704-f150ec28/D-004
            # The per-conversation lock is a ``TurnGate`` (``gate.py``), owned by a ticket
            # in a ContextVar, not a ``threading.RLock`` owned by a thread. Do NOT go back
            # to an RLock: under asyncio every task of a loop shares one thread, so an RLock
            # lets a sibling task's reader or ``end_conversation`` run INSIDE a suspended
            # turn (probed: it ended a conversation mid-turn). Do NOT add a waiting async
            # acquire or a queue of async waiters: a second turn is refused (D-001) and a
            # blocking reader on the loop thread fails fast with ``ConversationBusyError``.
            # (Blocked THREADS queue inside the gate: see the hand-over in ``gate.py``.)
            self._conversation_locks[conversation_id] = TurnGate(conversation_id)
            budget = open_budget(max_steps, max_seconds)
            if budget is not None:
                self._turn_budgets[conversation_id] = budget

        if suppress_start:
            # Resume path: skip the START_CONVERSATION handler pass and the
            # Pass-2 greeting. Instance creation, lock registration and
            # internal-key seeding above are unchanged. Returns before touching
            # the default path below, so that path stays byte-for-byte the same.
            log.info(
                f"Started conversation [{conversation_id}] with FSM [{fsm_id}] "
                "(suppress_start: resume)"
            )
            return conversation_id, ""

        # The arrival effects of the initial state (`clear`, `set`, visit 1), before the first
        # extraction and before the START handlers; never on the restore path above. A failure
        # ends the start like a failing START handler.
        try:
            self._pipeline.apply_arrival(instance, conversation_id)
        except FSMError:
            self._cleanup_conversation_resources(conversation_id)
            raise
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            self._cleanup_conversation_resources(conversation_id)
            raise
        except Exception as e:
            self._cleanup_conversation_resources(conversation_id)
            log.error(f"Arrival effects of the initial state failed: {e!s}")
            raise FSMError(f"Failed to start conversation: {e!s}") from e

        # Execute start conversation handlers
        try:
            self._execute_handlers(
                HandlerTiming.START_CONVERSATION,
                conversation_id,
                current_state=None,
                target_state=instance.current_state,
            )
        except FSMError:
            self._cleanup_conversation_resources(conversation_id)
            raise
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            # An interrupt or a cancel is the caller's signal, never wrapped and no END handler
            # runs on it (as in `turns.py`), but nothing may stay registered for an id nobody
            # holds (a handler that re-raises a cancelled task's CancelledError reaches this arm).
            self._cleanup_conversation_resources(conversation_id)
            raise
        except Exception as e:
            self._cleanup_conversation_resources(conversation_id)
            log.error(f"START_CONVERSATION handler failed: {e!s}")
            raise FSMError(f"Failed to start conversation: {e!s}") from e

        log.info(f"Started conversation [{conversation_id}] with FSM [{fsm_id}]")

        # Generate initial response
        try:
            response = await acall(
                self._pipeline, "generate_initial_response", instance, conversation_id
            )
            return conversation_id, response

        except FSMError as e:
            self._cleanup_after_failed_start(conversation_id, instance, e, log)
            raise
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            # DECISION plan-2026-11-19T193704-f150ec28/D-002: a cancelled greeting cleans up and
            # re-raises, like an interrupt (no END handler, never wrapped); do NOT leave the
            # instance registered for an id nobody holds.
            self._cleanup_conversation_resources(conversation_id)
            raise
        except Exception as e:
            self._cleanup_after_failed_start(conversation_id, instance, e, log)
            log.error(f"Error generating initial response: {e!s}")
            raise FSMError(f"Failed to start conversation: {e!s}") from e

    def _cleanup_after_failed_start(
        self,
        conversation_id: str,
        instance: FSMInstance,
        original: BaseException,
        log: Any,
    ) -> None:
        """Fire END_CONVERSATION and release resources after a failed start.

        Both `start_conversation` failure arms share this. Contract:

        - `instances` and `_conversation_locks` are ALWAYS emptied, even when
          the handler pass raises or is interrupted (the `finally`).
        - Returns normally when the handler pass succeeds or when the handler
          system chose to swallow the failure; the caller then re-raises
          `original`.
        - Raises the handler's exception, chained from `original`, when the
          handler system decided it must propagate.

        Args:
            conversation_id: Conversation being torn down.
            instance: Its instance, for the handlers' `current_state`.
            original: The failure `start_conversation` is already unwinding from.
            log: Conversation-bound logger.
        """
        try:
            # No turn is in flight and the dying conversation is still registered, so
            # a handler that calls back into it is refused like at a normal end
            # (START_CONVERSATION handlers stay unmarked). Takes no lock.
            with self._handlers_out_of_turn(conversation_id):
                self._execute_handlers(
                    HandlerTiming.END_CONVERSATION,
                    conversation_id,
                    current_state=instance.current_state,
                )
        except Exception as cleanup_err:
            # DECISION plan-2026-07-19T191147-4b664252/D-006 [STALE]
            # The CLEANUP exception wins; `original` becomes its `__cause__`.
            # Do NOT "fix" this back to logging `cleanup_err` and re-raising
            # `original`: that was the F-07 defect. A `critical=True` handler
            # always raising is a package-wide contract, and this was the one
            # firing site of eight where it did not hold.
            # Do NOT narrow this to `getattr(handler, "critical", False)` either.
            # Whatever escapes `_execute_handlers` has ALREADY been through the
            # handler system's swallow decision (non-critical + "continue" never
            # reaches here), so re-raising it unconditionally is the same rule
            # every other firing site follows.
            # `original` is logged, not just chained, because a traceback is not
            # guaranteed to reach the operator; the two failures have different
            # root causes and both are needed to diagnose.
            log.error(
                "END_CONVERSATION handler failed while cleaning up a failed "
                f"start_conversation: {cleanup_err} "
                f"(original failure being unwound: {original!s})"
            )
            raise cleanup_err from original
        finally:
            self._cleanup_conversation_resources(conversation_id)
