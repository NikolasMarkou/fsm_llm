"""The start path of ``FSMManager`` (``StartsMixin``): ``start_conversation``, its async body
``astart_conversation`` and the cleanup of a failed start.

A failed start leaves nothing registered. An interrupt or a cancel is never wrapped.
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
from fsm_llm.logging import logger
from fsm_llm.runtime.stores import check_conversation_id

from .budget import check_turn_limits, open_budget
from .gate import TurnGate

if TYPE_CHECKING:
    import threading

    from fsm_llm.engine.turn import MessagePipeline

    from .budget import TurnBudget


def _seed_inherited_history(instance: FSMInstance) -> None:
    """Make the exchanges a push carried the history of the nested *instance*.

    A push with ``preserve_history`` puts the caller's exchanges under the reserved key
    ``_inherited_history``. They become this frame's own ``Conversation`` before its greeting
    and the key leaves the context. An entry that is no ``{"user" | "system": text}`` is
    skipped.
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
    """The start path of ``FSMManager``: register a conversation, apply the arrival effects, greet."""

    if TYPE_CHECKING:
        # Provided by ``FSMManager`` (declared for mypy only).
        _lock: threading.Lock
        _conversation_locks: dict[str, TurnGate]
        _turn_budgets: dict[str, TurnBudget]
        instances: dict[str, FSMInstance]
        _pipeline: MessagePipeline

        def _create_instance(self, fsm_id: str) -> FSMInstance: ...

        def _cleanup_conversation_resources(self, conversation_id: str) -> None: ...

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
        """Start a new conversation: ``run_sync`` over ``astart_conversation``, the one body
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
        """Start a new conversation and return ``(conversation_id, initial_response)``.

        - ``suppress_start``: the restore path (a restore, ``fork``, ``resume``). The
          instance is created, registered and seeded as normal, but the arrival effects of
          the initial state and the greeting are skipped,
          and the reply is ``""``.
        - ``conversation_id``: keep this id instead of minting a ``uuid4``. It must pass
          ``check_conversation_id`` (``EventPayloadError``) and not be live (``FSMError``);
          nothing is registered when it is refused.
        - ``nested``: the conversation is a pushed frame of another one, so Pass 2 does not
          say its terminal reply is the last of the conversation.
        - ``max_steps``: the lifetime turn budget of THIS conversation id. Every turn counts
          one (a rolled-back one too, the greeting not); the turn after the last raises
          ``RunBudgetExceededError``. An int of at least 1 (``ValueError``); ``None`` is no
          limit.
        - ``max_seconds``: the lifetime wall-clock budget from the start, checked at the
          start of each turn, never mid-turn. A number above 0 (``ValueError``).

        Raises ``FSMError`` when the arrival effects or the greeting fail;
        the conversation is then removed.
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
            # The per-conversation lock is a `TurnGate` owned by a ContextVar ticket, never an RLock (a sibling task would run inside a suspended turn) and never a waiting async acquire.
            self._conversation_locks[conversation_id] = TurnGate(conversation_id)
            budget = open_budget(max_steps, max_seconds)
            if budget is not None:
                self._turn_budgets[conversation_id] = budget

        if suppress_start:
            # Restore path: no arrival effects, no greeting.
            log.info(
                f"Started conversation [{conversation_id}] with FSM [{fsm_id}] "
                "(suppress_start: resume)"
            )
            return conversation_id, ""

        # The arrival effects of the initial state (`clear`, `set`, visit 1), before the first
        # extraction; never on the restore path above. A failure ends the start.
        try:
            self._pipeline.apply_arrival(instance, conversation_id)
        except FSMError:
            self._cleanup_conversation_resources(conversation_id)
            raise
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            # An interrupt or a cancel is the caller's signal, never wrapped (as in `turns.py`),
            # but nothing may stay registered for an id nobody holds.
            self._cleanup_conversation_resources(conversation_id)
            raise
        except Exception as e:
            self._cleanup_conversation_resources(conversation_id)
            log.error(f"Arrival effects of the initial state failed: {e!s}")
            raise FSMError(f"Failed to start conversation: {e!s}") from e

        log.info(f"Started conversation [{conversation_id}] with FSM [{fsm_id}]")

        # Generate initial response
        try:
            response = await acall(
                self._pipeline, "generate_initial_response", instance, conversation_id
            )
            return conversation_id, response

        except (FSMError, KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            # A failed or cancelled greeting cleans up and re-raises unwrapped; never leave the instance registered.
            self._cleanup_conversation_resources(conversation_id)
            raise
        except Exception as e:
            self._cleanup_conversation_resources(conversation_id)
            log.error(f"Error generating initial response: {e!s}")
            raise FSMError(f"Failed to start conversation: {e!s}") from e
