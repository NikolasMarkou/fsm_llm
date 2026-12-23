"""FSM stacking of ``API`` (``StackMixin``): ``push_fsm``, ``pop_fsm``, the top-of-stack
resolver and the public stack type ``FSMStackFrame``.

A host push hands the child only the inputs it names and a host pop gives the parent only the
keys it names, as a ``call`` state does: ``_apush`` and ``_pop`` are the one push body and the
one pop body of both. ``_stack_lock`` is a plain non-reentrant ``Lock``, never held across an
``FSMManager`` call or an await.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from fsm_llm.aio import acall, run_sync
from fsm_llm.core.definitions import FSMDefinition, FSMError
from fsm_llm.core.definitions.kinds import checked_public_names
from fsm_llm.logging import logger

from .budget import budget_kwargs
from .eval_run import bind_pushed, unbind_pushed
from .events import (
    child_event_scope,
    record_context_update,
    record_pop,
    record_push,
)
from .frame_stacks import frame_stacks
from .helpers import (
    _require_classifier_interface,
    _require_roles,
    _require_target_resolver,
    _unexpected_error,
)
from .ledger import register_pending_push, release_dropped_frames, release_pending_push
from .pop_outcome import declared_returns
from .push_support import PushSupportMixin
from .settle_site import FrameMoved, claim_pop, claim_push


class FSMStackFrame(BaseModel):
    """Represents a single FSM in the conversation stack."""

    fsm_definition: FSMDefinition
    conversation_id: str
    preserve_history: bool = False
    # Content-hash id of this frame's definition; every construction site must set it, or the temp-definition cleanup under-counts and evicts a definition in use.
    fsm_id: str | None = None

    model_config = {"arbitrary_types_allowed": True, "extra": "forbid"}


# The ``merge_strategy`` a ``stack/pop`` logs for a pop that merged: a stored field, never renamed.
_MERGE = "update"


class StackMixin(PushSupportMixin):
    """The FSM stack of one ``API``: push, pop and the top-of-stack lookups."""

    def push_fsm(
        self,
        conversation_id: str,
        new_fsm_definition: FSMDefinition | dict[str, Any] | str | os.PathLike[str],
        *,
        inputs: list[str] | dict[str, Any] | str | None = None,
        max_steps: int | None = None,
        max_seconds: float | None = None,
    ) -> str:
        """Push a new FSM onto the conversation's stack and return its greeting.

        The new frame starts with the values of ``inputs`` and nothing else of the frame below.

        Args:
            inputs: What the new frame is handed, declared as a ``call`` state declares its
                own (``CallStateConfig``): a list of context keys of the current frame, a
                mapping ``{name: JsonLogic expression}`` over its context, or the key that
                holds the whole argument object. The frame filter of a call applies: an
                internal-prefixed or secret-looking name and a result key of the new FSM
                are dropped.
            max_steps, max_seconds: Lifetime turn budget of the NEW frame (never shared with
                the parent), instead of the ``API`` default. The greeting is not a turn.

        Raises:
            ValueError: an invalid budget (before anything is registered), definition or
                ``inputs`` declaration.
            FSMError: an unknown conversation, a stack at its depth limit, an input the
                current frame does not hold, or a failed push.
            MissingExecutorError: the definition needs an executor, a resolver or a role this
                ``API`` lacks.
        """
        return run_sync(
            self.apush_fsm(
                conversation_id,
                new_fsm_definition,
                inputs=inputs,
                max_steps=max_steps,
                max_seconds=max_seconds,
            )
        )

    async def apush_fsm(
        self,
        conversation_id: str,
        new_fsm_definition: FSMDefinition | dict[str, Any] | str | os.PathLike[str],
        *,
        inputs: list[str] | dict[str, Any] | str | None = None,
        max_steps: int | None = None,
        max_seconds: float | None = None,
    ) -> str:
        """The async twin of ``push_fsm``: the greeting of the pushed FSM awaits its model
        call. A cancel in the greeting leaves no child, no in-flight id and the parent as it
        was, and is never swallowed."""
        return await self._apush(
            conversation_id,
            new_fsm_definition,
            declared=inputs,
            max_steps=max_steps,
            max_seconds=max_seconds,
        )

    # The one push body of a host push and of a `call` state; never hold `_stack_lock` across the manager await or catch a cancel here.
    async def _apush(
        self,
        conversation_id: str,
        new_fsm_definition: FSMDefinition | dict[str, Any] | str | os.PathLike[str],
        handed: dict[str, Any] | None = None,
        *,
        declared: Any = None,
        preserve_history: bool = False,
        max_steps: int | None = None,
        max_seconds: float | None = None,
        child_id: str | None = None,
    ) -> str:
        """Start a child frame with ``handed``, the values ``settle`` read and filtered for a
        ``call`` state, or with ``declared``, the ``inputs`` of a host push, read and filtered
        here the same way.

        ``preserve_history`` is the field of the ``call`` form. ``child_id`` is an id
        ``settle`` chose for a program frame, so what it bound to the id is there when the
        child starts (``None``: a new one)."""
        budget = budget_kwargs(self, max_steps, max_seconds)
        # the frame settle decided this child belongs on; None for a push of the host
        parent_id = claim_push(conversation_id, new_fsm_definition)
        with self._stack_lock:
            if conversation_id not in self.conversation_stacks:
                raise FSMError(f"Conversation not found: {conversation_id}")
            self._validate_stack_depth(conversation_id)

        pending_id = None
        new_conversation_id = None
        bound_id = None
        push_succeeded = False
        try:
            processed_fsm_def, processed_fsm_id = self.process_fsm_definition(
                new_fsm_definition
            )
            _require_classifier_interface(processed_fsm_def, self.llm_interface)
            _require_target_resolver(processed_fsm_def, self._targets)
            _require_roles(processed_fsm_def, self._roles, self._targets)
            with self._stack_lock:
                # Mark the id in flight before releasing the lock for `start_conversation`, so a concurrent cleanup cannot evict the still-unreferenced definition.
                register_pending_push(self, processed_fsm_id, processed_fsm_def)
                pending_id = processed_fsm_id

            current_fsm_id = self._get_current_fsm_conversation_id(conversation_id)
            initial_context = dict(handed or {})
            if declared:
                initial_context = self._host_inputs(
                    current_fsm_id, processed_fsm_def, declared
                )
            if preserve_history:
                self._inherit_history(current_fsm_id, initial_context)
            if child_id is None:
                # a child of an evaluated or a role frame starts inside its bound
                child_id = bound_id = bind_pushed(self, current_fsm_id)

            response: str
            with child_event_scope(self, conversation_id):
                new_conversation_id, response = await acall(
                    self.fsm_manager,
                    "start_conversation",
                    processed_fsm_id,
                    initial_context=initial_context,
                    nested=True,
                    **({} if child_id is None else {"conversation_id": child_id}),
                    **budget,
                )
            with self._stack_lock:
                # Never pop the temp definition here: it stays registered for the frame's lifetime (the LRU cache evicts it and a reload of a content-hash id fails).
                # Re-validate depth atomically with frame addition
                self._validate_stack_depth(conversation_id)

                new_frame = FSMStackFrame(
                    fsm_definition=processed_fsm_def,
                    conversation_id=new_conversation_id,
                    preserve_history=preserve_history,
                    fsm_id=processed_fsm_id,
                )
                stack = self.conversation_stacks[conversation_id]
                # read in the hold that appends: the greeting was awaited, and a frame pushed
                # meanwhile would otherwise carry the call's child (the rollback ends the child)
                if parent_id is None:
                    self._call_marks.host.add(new_conversation_id)
                elif stack[-1].conversation_id != parent_id:
                    raise FrameMoved(
                        f"A frame was pushed on conversation {conversation_id} while "
                        "the child of a call state was starting"
                    )
                stack.append(new_frame)
                # The depth this push logs is the stack length at ITS append, read in the same
                # hold: a second push between two holds made the first one log the other's.
                stack_depth = len(stack)
                # Frame now references the def; clear the in-flight guard
                # atomically with the append (same _stack_lock hold).
                release_pending_push(self, processed_fsm_id)
                pending_id = None
                push_succeeded = True

            record_push(
                self,
                conversation_id,
                new_conversation_id,
                processed_fsm_id,
                processed_fsm_def,
                stack_depth,
                return_context={},
                shared_context_keys=(),
                preserve_history=preserve_history,
                limits=budget,
            )
            logger.info(
                f"Pushed new FSM onto conversation {conversation_id}, "
                f"stack depth: {stack_depth}"
            )
            return response

        except (FSMError, ValueError):
            raise
        except Exception as e:
            raise _unexpected_error(e, "Error pushing FSM", "Failed to push FSM") from e
        finally:
            if not push_succeeded:
                if bound_id is not None:
                    unbind_pushed(self, bound_id)
                try:
                    self._rollback_push(pending_id, new_conversation_id)
                except Exception as rollback_err:
                    logger.error(
                        f"Rollback after failed push_fsm also failed: {rollback_err}"
                    )

    def pop_fsm(
        self, conversation_id: str, *, returns: dict[str, str] | None = None
    ) -> str:
        """Pop the top FSM off the stack and return a resume message (``FSMError`` when only
        one FSM remains).

        ``returns`` maps a key of the frame below to a key of the popped frame, as the
        ``returns`` of a ``call`` state does: every entry is required, and nothing else of
        the popped frame reaches the frame below. A missing entry raises ``FSMError`` and
        pops nothing.

        On ``ConversationBusyError`` (ending the child was refused) the frame stays, but the
        parent may already hold the returned keys; a retry writes them again. An end that
        fails AFTER the teardown (an END handler raised) drops the frame, then raises that
        error.
        """
        return self._pop(conversation_id, returns=returns)

    def _pop(
        self,
        conversation_id: str,
        merged: dict[str, Any] | None = None,
        *,
        returns: Mapping[str, str] | None = None,
    ) -> str:
        """The one pop body of a host pop and of a ``call`` state: ``merged`` holds the values
        ``settle`` derived for the parent, ``returns`` is the declaration of a host pop, read
        here from the popped frame by the same rule."""
        # Snapshot the frames under `_stack_lock`, release it for the manager calls, retake it only to pop; a wide hold blocks other conversations for the whole teardown.
        expected = claim_pop(conversation_id)
        with self._stack_lock:
            if conversation_id not in self.conversation_stacks:
                raise FSMError(f"Conversation not found: {conversation_id}")
            stack = self.conversation_stacks[conversation_id]
            if expected is not None and stack and stack[-1].conversation_id != expected:
                raise FrameMoved(
                    f"A frame was pushed on conversation {conversation_id} before "
                    "the child of a call state was popped"
                )
            if len(stack) <= 1:
                raise FSMError("Cannot pop from FSM stack: only one FSM remaining")
            # pop_fsm reads conversation_stacks directly instead of going
            # through _get_current_fsm_conversation_id, so it needs its own refresh.
            self._last_accessed[conversation_id] = time.monotonic()
            # Snapshot frame references: do NOT call fsm_manager inside this lock
            current_frame = stack[-1]
            previous_frame = stack[-2]

        # FSM manager operations outside the lock (they acquire per-conversation ``TurnGate``s)
        try:
            current_fsm_context = self._get_frame_context(current_frame)
            if returns:
                checked_public_names(
                    [*returns, *returns.values()], argument="pop_fsm returns"
                )
                raw = self.fsm_manager.copy_raw_context_data(
                    current_frame.conversation_id
                )
                merged = declared_returns(returns, raw or {})
                if merged is None:
                    raise FSMError(
                        "pop_fsm: a key its returns name is missing from the popped frame"
                    )
            if merged:
                self._merge_into(previous_frame.conversation_id, merged)

            if current_frame.preserve_history:
                self._preserve_sub_conversation_summary(
                    current_frame, previous_frame, current_fsm_context
                )

            end_error: BaseException | None = None
            try:
                self.fsm_manager.end_conversation(current_frame.conversation_id)
            except BaseException as error:
                # A REFUSED end (`ConversationBusyError`: a turn holds the child's lock past the
                # timeout) or an interrupt before the teardown tears nothing down, so the child
                # instance is still registered: keep its frame, as `API.end_conversation` does
                # (the rule is stated in lifecycle.py). Dropping it
                # orphans a live child that no stack entry reaches. `has_instance` is read HERE,
                # outside `_stack_lock` (never held across a manager call). An end that failed
                # AFTER the teardown (an END handler raised) left no instance: the frame is
                # gone, the bookkeeping below runs, then the error is raised.
                if self.fsm_manager.has_instance(current_frame.conversation_id):
                    raise
                end_error = error

            # the lock is re-acquired only to mutate the stack, and the depth this pop logs is
            # the stack right after ITS removal, read in that hold
            removed, stack_depth = frame_stacks(self).remove(
                conversation_id, current_frame
            )
            if not removed:
                logger.debug(
                    f"pop_fsm: frame {current_frame.conversation_id} already "
                    f"absent from stack {conversation_id}; nothing to remove"
                )
                if end_error is not None:
                    # Another pop already took and released this frame: write no second stack/pop and release nothing; never hold `_stack_lock` across a manager call to close the race.
                    raise end_error
            # the frame is gone: its call marks and temp definitions go
            release_dropped_frames(self, [current_frame.conversation_id])

            response = self._generate_resume_message(merged or {})
            record_pop(
                self,
                conversation_id,
                current_frame.conversation_id,
                current_frame.fsm_id,
                _MERGE,
                len(merged or {}),
                stack_depth,
                parent_id=previous_frame.conversation_id,
            )
            if end_error is not None:
                raise end_error
            logger.info(
                f"Popped FSM from conversation {conversation_id}, "
                f"stack depth: {stack_depth}"
            )
            return response

        except (FSMError, ValueError):
            raise
        except Exception as e:
            raise _unexpected_error(e, "Error popping FSM", "Failed to pop FSM") from e

    def _get_frame_context(self, frame: FSMStackFrame) -> dict[str, Any]:
        """The conversation data of a stack frame; ``FSMError`` when it cannot be read."""
        try:
            result: dict[str, Any] = self.fsm_manager.get_conversation_data(
                frame.conversation_id
            )
            return result
        except (FSMError, ValueError) as e:
            raise FSMError(
                f"Context retrieval failed for frame {frame.conversation_id}: {e!s}. "
                f"Sub-FSM context would be lost during pop."
            ) from e

    def _preserve_sub_conversation_summary(
        self,
        current_frame: FSMStackFrame,
        previous_frame: FSMStackFrame,
        current_fsm_context: dict[str, Any],
    ) -> None:
        """Preserve sub-conversation summary in parent frame context."""
        try:
            current_history = self.fsm_manager.get_conversation_history(
                current_frame.conversation_id
            )
            # The definition's NAME, not `str(definition)` (the whole
            # pydantic repr: every state, persona and instruction text).
            summary_context = {
                "_sub_conversation_summary": {
                    "fsm_type": current_frame.fsm_definition.name,
                    "final_context": current_fsm_context,
                    "exchange_count": len(current_history),
                }
            }
            self._merge_into(previous_frame.conversation_id, summary_context)
        except (FSMError, ValueError) as e:
            logger.warning(f"Could not preserve sub-conversation summary: {e!s}")

    def _merge_into(self, conversation_id: str, values: dict[str, Any]) -> None:
        """Write *values* into the frame *conversation_id*, the changed keys only (an
        unchanged key would fire the handlers of a context update for nothing)."""
        try:
            current = self.fsm_manager.get_conversation_data(conversation_id)
        except (FSMError, ValueError) as ctx_err:
            logger.warning(
                f"Could not retrieve context for {conversation_id}: {ctx_err}"
            )
            current = {}
        changed = {
            k: v for k, v in values.items() if k not in current or current[k] != v
        }
        if changed:
            self.fsm_manager.update_conversation_context(conversation_id, changed)

    def _generate_resume_message(self, merged_context: dict[str, Any]) -> str:
        """Generate message for resuming previous FSM."""
        if merged_context:
            context_keys = list(merged_context.keys())[:3]
            context_summary = ", ".join(context_keys)
            if len(merged_context) > 3:
                context_summary += f"... (+{len(merged_context) - 3} more)"
            return f"Resumed previous conversation. Updated fields: {context_summary}"
        else:
            return "Resumed previous conversation."

    def _get_current_fsm_conversation_id(self, conversation_id: str) -> str:
        """Get conversation ID of current active FSM (top of stack)."""
        with self._stack_lock:
            if conversation_id not in self.conversation_stacks:
                raise ValueError(
                    f"Unknown conversation ID: {conversation_id}. "
                    f"Call start_conversation() first or check list_active_conversations()."
                )

            stack = self.conversation_stacks[conversation_id]
            if not stack:
                raise ValueError(
                    f"Conversation stack is empty for {conversation_id}. "
                    f"The conversation may have been corrupted."
                )
            self._last_accessed[conversation_id] = time.monotonic()
            return stack[-1].conversation_id

    def update_context(
        self, conversation_id: str, context_update: dict[str, Any]
    ) -> None:
        """Update context data of the current (top-of-stack) FSM of a conversation.

        ``TypeError`` for a value that is not a dict. With an event log the write is recorded,
        and a record that cannot be written raises.
        """
        if not isinstance(context_update, dict):
            raise TypeError("context_update must be a dictionary")
        if not context_update:
            return
        current_fsm_id = self._get_current_fsm_conversation_id(conversation_id)
        self.fsm_manager.update_conversation_context(current_fsm_id, context_update)
        record_context_update(self, conversation_id, current_fsm_id, context_update)

    def get_stack_depth(self, conversation_id: str) -> int:
        """The number of FSMs on the stack of a conversation (1 = base FSM only)."""
        with self._stack_lock:
            if conversation_id not in self.conversation_stacks:
                raise ValueError(
                    f"Unknown conversation ID: {conversation_id}. "
                    f"Call start_conversation() first."
                )
            # This read bypasses _get_current_fsm_conversation_id: refresh the idle stamp here.
            self._last_accessed[conversation_id] = time.monotonic()
            return len(self.conversation_stacks[conversation_id])

    def get_sub_conversation_id(self, conversation_id: str) -> str:
        """The internal conversation ID of the current (top-of-stack) sub-FSM."""
        return self._get_current_fsm_conversation_id(conversation_id)
