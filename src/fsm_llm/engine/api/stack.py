"""FSM stacking of ``API`` (``StackMixin``): the one push body and the one pop body of the frame
of a ``call`` state, the top-of-stack resolver and the stack type ``FSMStackFrame``.

``settle`` is the one caller of ``_apush`` and ``_pop``. ``_stack_lock`` is a plain
non-reentrant ``Lock``, never held across an ``FSMManager`` call or an await.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel

from fsm_llm.aio import acall
from fsm_llm.core.definitions import FSMDefinition, FSMError
from fsm_llm.logging import logger

from .budget import budget_kwargs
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
    api_errors,
)
from .ledger import register_pending_push, release_dropped_frames, release_pending_push
from .settle_site import FrameMoved
from .surface import _ApiSurface


class FSMStackFrame(BaseModel):
    """Represents a single FSM in the conversation stack."""

    fsm_definition: FSMDefinition
    conversation_id: str
    preserve_history: bool = False
    # Content-hash id of this frame's definition; every construction site must set it, or the temp-definition cleanup under-counts and evicts a definition in use.
    fsm_id: str | None = None

    model_config = {"arbitrary_types_allowed": True, "extra": "forbid"}


class StackMixin(_ApiSurface):
    """The FSM stack of one ``API``: push, pop and the top-of-stack lookups."""

    # The one push body; never hold `_stack_lock` across the manager await or catch a cancel here.
    async def _apush(
        self,
        conversation_id: str,
        new_fsm_definition: FSMDefinition,
        handed: dict[str, Any],
        *,
        parent_id: str,
        preserve_history: bool = False,
        max_steps: int | None = None,
        max_seconds: float | None = None,
        child_id: str | None = None,
    ) -> str:
        """Start a child frame on the frame ``parent_id`` with ``handed``, the values ``settle``
        read and filtered, and return its greeting; ``FrameMoved`` when that frame is no
        longer the top once the child started.

        ``preserve_history`` is the field of the ``call`` form. ``child_id`` is an id
        ``settle`` chose for a program frame, so what it bound to the id is there when the
        child starts (``None``: a new one)."""
        budget = budget_kwargs(self, max_steps, max_seconds)
        pending_id = None
        new_conversation_id = None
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

            initial_context = dict(handed)
            if preserve_history:
                self._inherit_history(parent_id, initial_context)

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
                new_frame = FSMStackFrame(
                    fsm_definition=processed_fsm_def,
                    conversation_id=new_conversation_id,
                    preserve_history=preserve_history,
                    fsm_id=processed_fsm_id,
                )
                stack = self.conversation_stacks.get(conversation_id) or []
                # read in the hold that appends: the greeting was awaited, and an end of the
                # conversation may have dropped the parent (the rollback ends the child)
                if not stack or stack[-1].conversation_id != parent_id:
                    raise FrameMoved(
                        f"Conversation {conversation_id} moved on while the child of a "
                        "call state was starting"
                    )
                stack.append(new_frame)
                # the depth this push logs is the stack length at ITS append, read in this hold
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
            logger.error(f"Error pushing FSM: {e!s}")
            raise FSMError(f"Failed to push FSM: {e!s}") from e
        finally:
            if not push_succeeded:
                try:
                    self._rollback_push(pending_id, new_conversation_id)
                except Exception as rollback_err:
                    logger.error(
                        f"Rollback after a failed push also failed: {rollback_err}"
                    )

    def _pop(
        self,
        conversation_id: str,
        merged: dict[str, Any] | None,
        *,
        frame_id: str,
    ) -> None:
        """Pop the frame ``frame_id`` after writing ``merged``, the values ``settle`` derived,
        into the frame below; ``FrameMoved``, with nothing written, when it is not the top.

        On ``ConversationBusyError`` (ending the child was refused) the frame stays, but the
        parent already holds ``merged``. An end that fails AFTER the teardown drops the frame,
        then raises that error.
        """
        # Snapshot the frames under `_stack_lock`, release it for the manager calls, retake it only to pop; a wide hold blocks other conversations for the whole teardown.
        with self._stack_lock:
            stack = self.conversation_stacks.get(conversation_id) or []
            if len(stack) <= 1 or stack[-1].conversation_id != frame_id:
                raise FrameMoved(
                    f"Conversation {conversation_id} moved on before the child of a call "
                    "state was popped"
                )
            # this read bypasses _get_current_fsm_conversation_id: refresh the idle stamp here
            self._last_accessed[conversation_id] = time.monotonic()
            # Snapshot frame references: do NOT call fsm_manager inside this lock
            current_frame = stack[-1]
            previous_frame = stack[-2]

        # FSM manager operations outside the lock (they acquire per-conversation ``TurnGate``s)
        with api_errors("Error popping FSM", "Failed to pop FSM"):
            if merged:
                self.fsm_manager.update_conversation_context(
                    previous_frame.conversation_id, merged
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
                # AFTER the teardown left no instance: the frame is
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
                    f"pop: frame {current_frame.conversation_id} already "
                    f"absent from stack {conversation_id}; nothing to remove"
                )
                if end_error is not None:
                    # Another pop already took and released this frame: write no second stack/pop and release nothing; never hold `_stack_lock` across a manager call to close the race.
                    raise end_error
            # the frame is gone: its call marks and temp definitions go
            release_dropped_frames(self, [current_frame.conversation_id])

            record_pop(
                self,
                conversation_id,
                current_frame.conversation_id,
                current_frame.fsm_id,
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

    def _inherit_history(self, frame_id: str, initial_context: dict[str, Any]) -> None:
        """Put the exchanges of the frame *frame_id* under ``_inherited_history``: the child
        of a ``call`` with ``preserve_history`` starts with them as its own history."""
        try:
            history = self.fsm_manager.get_conversation_history(frame_id)
            initial_context["_inherited_history"] = history
        except (FSMError, ValueError) as e:
            logger.warning(f"Could not preserve history: {e!s}")

    def _rollback_push(
        self,
        pending_id: str | None,
        new_conversation_id: str | None,
    ) -> None:
        """Clean up after a failed push; *pending_id* is the id THIS attempt counted in flight.

        The child (if any) is dropped, the in-flight count of *pending_id* is released and the
        unreferenced temporary definitions go, even when the cleanup is itself interrupted.
        """
        # Release the temp definition by reference, never by an unconditional pop: a live frame of another conversation may share the content-hash id.
        try:
            if new_conversation_id:
                self.fsm_manager._cleanup_conversation_resources(new_conversation_id)
        finally:
            # A failed push never appended a frame: uncount ITS in-flight mark (and only that one:
            # the count is shared with other pushes of the same id) so the id can be released
            # below. In a `finally`: a second interrupt in the cleanup above must not skip it.
            try:
                if pending_id is not None:
                    with self._stack_lock:
                        release_pending_push(self, pending_id)
            finally:
                self._release_unreferenced_temp_definitions()

    def _release_unreferenced_temp_definitions(self) -> None:
        """Drop temp FSM definitions no live stack frame still references.

        A content-hash id is shared across conversations: never drop one because a single
        referencing conversation ended. Takes ``_stack_lock`` itself: a caller must NOT hold it.
        """
        with self._stack_lock:
            # In-flight pushes (definition registered, frame not yet appended) count as referenced, or a racing cleanup evicts a definition about to be used.
            used = {
                frame.fsm_id
                for stack in self.conversation_stacks.values()
                for frame in stack
                if frame.fsm_id is not None
            } | self._pending_push_ids.keys()
            stale = [
                fsm_id for fsm_id in self._temp_fsm_definitions if fsm_id not in used
            ]
            for fsm_id in stale:
                self._temp_fsm_definitions.pop(fsm_id, None)
