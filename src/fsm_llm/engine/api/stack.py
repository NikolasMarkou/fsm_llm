"""FSM stacking of ``API`` (``StackMixin``): ``push_fsm``, ``pop_fsm``, the context merge on pop,
the top-of-stack resolver, and the two public stack types ``FSMStackFrame`` and
``ContextMergeStrategy``.

``_stack_lock`` is a plain non-reentrant ``Lock``, never held across an ``FSMManager`` call or
an await (the anchors below). ``apush_fsm`` is the one push body and ``push_fsm`` its
``run_sync`` wrapper. The depth check, the child's initial context and the cleanup of a failed
push are ``PushSupportMixin`` (``push_support.py``), which ``StackMixin`` inherits.
"""

from __future__ import annotations

import os
import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from fsm_llm.aio import acall, run_sync
from fsm_llm.core.definitions import FSMDefinition, FSMError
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
    _require_state_executors,
    _require_target_resolver,
    _unexpected_error,
)
from .ledger import register_pending_push, release_dropped_frames, release_pending_push
from .push_support import PushSupportMixin
from .settle_site import FrameMoved, claim_pop, claim_push


class FSMStackFrame(BaseModel):
    """Represents a single FSM in the conversation stack."""

    fsm_definition: FSMDefinition
    conversation_id: str
    return_context: dict[str, Any] = Field(default_factory=dict)
    shared_context_keys: list[str] = Field(default_factory=list)
    preserve_history: bool = False
    # DECISION plan-2026-07-21T045419-9925aa3a/D-011
    # The content-hash id of this frame's FSM definition. OPTIONAL with a safe
    # default so serialized frames / restore_session predating this field still
    # load. `_release_unreferenced_temp_definitions` counts refs across all live
    # frames by this id: a frame that leaves it None UNDER-COUNTS and can let
    # cleanup evict a def another frame still needs. Every construction site (the root in
    # turn_entries.py, `apush_fsm`, forks.py) sets it; a NEW site MUST too. See D-011.
    fsm_id: str | None = None

    model_config = {"arbitrary_types_allowed": True}


class ContextMergeStrategy(str, Enum):
    """Context merge strategies for FSM stack operations."""

    UPDATE = "update"
    PRESERVE = "preserve"

    @classmethod
    def from_string(cls, value: str | ContextMergeStrategy) -> ContextMergeStrategy:
        """Convert string or enum to ContextMergeStrategy."""
        if isinstance(value, cls):
            return value

        if isinstance(value, str):
            try:
                return cls(value.lower().strip())
            except ValueError as e:
                valid_values = [e_member.value for e_member in cls]
                raise ValueError(
                    f"Invalid merge strategy '{value}'. Must be one of: {valid_values}"
                ) from e

        raise ValueError(f"Invalid type for merge strategy: {type(value)}")


class StackMixin(PushSupportMixin):
    """The FSM stack of one ``API``: push, pop, merge, and the top-of-stack lookups."""

    # ==========================================
    # FSM STACKING METHODS (Enhanced)
    # ==========================================

    def push_fsm(
        self,
        conversation_id: str,
        new_fsm_definition: FSMDefinition | dict[str, Any] | str | os.PathLike[str],
        context_to_pass: dict[str, Any] | None = None,
        return_context: dict[str, Any] | None = None,
        shared_context_keys: list[str] | None = None,
        preserve_history: bool = False,
        inherit_context: bool = True,
        *,
        max_steps: int | None = None,
        max_seconds: float | None = None,
    ) -> str:
        """Push new FSM onto conversation stack with enhanced context management.

        ``preserve_history=True`` starts the new frame with the current frame's exchanges as its
        own conversation history (its prompts render them, under its history cap) and makes the
        pop add ``_sub_conversation_summary`` to the frame below.

        ``max_steps`` and ``max_seconds`` are the lifetime turn budget of the NEW frame (its
        own manager conversation, never shared with the parent), instead of the ``API``
        default (``None``: the default, itself no limit); ``ValueError`` before anything is
        registered when invalid. The push greeting is not a turn and is not counted.

        ``run_sync`` over ``apush_fsm``, the one body: it needs no event loop, and a patch of
        the manager's sync ``start_conversation`` still intercepts it.
        """
        return run_sync(
            self.apush_fsm(
                conversation_id,
                new_fsm_definition,
                context_to_pass,
                return_context,
                shared_context_keys,
                preserve_history,
                inherit_context,
                max_steps=max_steps,
                max_seconds=max_seconds,
            )
        )

    # DECISION plan-2026-11-23T122249-baa37f40/D-020
    # `apush_fsm` is the ONE push body and `push_fsm` the thin `run_sync` wrapper over it (supersedes
    # plan f150ec28 D-014/D-015, which cut the async twin by a size rule). Do NOT write a second sync
    # body, and do NOT hop the sync name to a worker thread: a greeting inside a push awaits its model
    # call on the loop like `astart_conversation`. Do NOT hold `_stack_lock` across the manager await
    # (a plain thread lock held by a suspended task blocks every sibling that needs the stack, and
    # the loop thread with it). Do NOT catch `BaseException` or `CancelledError` here: no await sits
    # between the manager returning and the frame append, so a cancel can only land in the greeting,
    # where the manager's own arm ends the half-started child and the `finally` below clears the
    # in-flight id and the temp definition; the cancel must reach the caller. See D-020.
    async def apush_fsm(
        self,
        conversation_id: str,
        new_fsm_definition: FSMDefinition | dict[str, Any] | str | os.PathLike[str],
        context_to_pass: dict[str, Any] | None = None,
        return_context: dict[str, Any] | None = None,
        shared_context_keys: list[str] | None = None,
        preserve_history: bool = False,
        inherit_context: bool = True,
        *,
        max_steps: int | None = None,
        max_seconds: float | None = None,
    ) -> str:
        """The async twin of ``push_fsm`` (the body): the greeting of the pushed FSM awaits its
        model call, so the loop runs other tasks meanwhile. Same arguments, same return and
        the same errors; a cancel in the greeting leaves no child, no in-flight id and the
        parent as it was, and is never swallowed."""
        return await self._apush(
            conversation_id,
            new_fsm_definition,
            context_to_pass,
            return_context,
            shared_context_keys,
            preserve_history,
            inherit_context,
            max_steps=max_steps,
            max_seconds=max_seconds,
        )

    async def _apush(
        self,
        conversation_id: str,
        new_fsm_definition: FSMDefinition | dict[str, Any] | str | os.PathLike[str],
        context_to_pass: dict[str, Any] | None = None,
        return_context: dict[str, Any] | None = None,
        shared_context_keys: list[str] | None = None,
        preserve_history: bool = False,
        inherit_context: bool = True,
        *,
        max_steps: int | None = None,
        max_seconds: float | None = None,
        child_id: str | None = None,
    ) -> str:
        """The one push body. ``child_id`` is an id ``settle`` chose for a program frame, so
        what it bound to the id is there when the child starts (``None``: a new one)."""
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
            _require_state_executors(processed_fsm_def, self._executors)
            _require_target_resolver(processed_fsm_def, self._targets)
            _require_roles(processed_fsm_def, self._roles, self._targets)
            with self._stack_lock:
                # DECISION plan-2026-07-21T045419-9925aa3a/D-011
                # Mark this id in-flight BEFORE releasing the lock for
                # start_conversation. Cleared atomically with frame append below;
                # this closes the register→append window where a concurrent
                # cleanup would otherwise evict the still-unreferenced def.
                register_pending_push(self, processed_fsm_id, processed_fsm_def)
                pending_id = processed_fsm_id

            current_fsm_id = self._get_current_fsm_conversation_id(conversation_id)
            initial_context = self._build_push_context(
                current_fsm_id,
                context_to_pass,
                preserve_history,
                inherit_context,
                child_definition=processed_fsm_def,
            )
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
                # DECISION plan-2026-07-21T045419-9925aa3a/D-011
                # Do NOT re-add `_temp_fsm_definitions.pop(processed_fsm_id, None)`
                # here. The pushed def used to survive only in the LRU `fsm_cache`;
                # once ~65 distinct FSM ids loaded it was evicted and the loader
                # fell through to `load_fsm_definition`, which raises
                # `FSMDefinitionNotFoundError` (a `ValueError`) for a content-hash
                # id — bricking the
                # sub-conversation. The def must stay registered for the frame's
                # LIFETIME; `_release_unreferenced_temp_definitions` (called on
                # pop_fsm / end_conversation / _rollback_push) drops it once the
                # last referencing frame is gone. See D-011.
                # Re-validate depth atomically with frame addition
                self._validate_stack_depth(conversation_id)

                new_frame = FSMStackFrame(
                    fsm_definition=processed_fsm_def,
                    conversation_id=new_conversation_id,
                    return_context=return_context or {},
                    shared_context_keys=shared_context_keys or [],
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
                # atomically with the append (same _stack_lock hold). See D-011.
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
                return_context=new_frame.return_context,
                shared_context_keys=new_frame.shared_context_keys,
                preserve_history=new_frame.preserve_history,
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
        self,
        conversation_id: str,
        context_to_return: dict[str, Any] | None = None,
        merge_strategy: str | ContextMergeStrategy = ContextMergeStrategy.UPDATE,
    ) -> str:
        """Pop current FSM from stack and return to previous with enhanced context handling.

        On ``ConversationBusyError`` (ending the child was refused) the frame stays, but the
        parent may already hold the merged return keys; a retry merges again. An end that fails
        AFTER the teardown (an END handler raised) drops the frame, logs the pop and releases its
        call marks and temp definitions, then raises that error.
        """
        # DECISION plan_2026-05-29_d9092060/D-001 [STALE]
        # Narrow lock scope: snapshot frame references under _stack_lock, then release
        # the lock before calling fsm_manager methods (which acquire per-conversation
        # ``TurnGate``s and can block). Re-acquire _stack_lock only to pop the stack entry.
        # Do NOT revert to a single wide `with self._stack_lock:` covering the whole
        # method — that blocks list_active_conversations/push_fsm on other conversations
        # for the full duration of FSM teardown I/O.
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
            # D-014: pop_fsm reads conversation_stacks directly instead of going
            # through _get_current_fsm_conversation_id, so it needs its own refresh.
            self._last_accessed[conversation_id] = time.monotonic()
            # Snapshot frame references — do NOT call fsm_manager inside this lock
            current_frame = stack[-1]
            previous_frame = stack[-2]
            merge_strategy_enum = ContextMergeStrategy.from_string(merge_strategy)

        # FSM manager operations outside the lock (they acquire per-conversation ``TurnGate``s)
        try:
            current_fsm_context = self._get_frame_context(current_frame)
            context_to_merge = self._collect_pop_context(
                current_frame, current_fsm_context, context_to_return
            )

            if context_to_merge:
                self._merge_context_with_strategy(
                    previous_frame.conversation_id,
                    context_to_merge,
                    merge_strategy_enum,
                )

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
                # (D-050 and D-053 of plan 8a03483a, anchored in lifecycle.py). Dropping it
                # orphans a live child that no stack entry reaches. `has_instance` is read HERE,
                # outside `_stack_lock` (never held across a manager call). An end that failed
                # AFTER the teardown (an END handler raised) left no instance: the frame is
                # gone, the bookkeeping below runs, then the error is raised (E1).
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
                    # DECISION plan-2026-12-01T194323-0bcc06f1/D-012
                    # Another pop took this frame off the stack and tore it down (the end
                    # above found no instance): its pop already released the frame and wrote
                    # the `stack/pop`. Do NOT count this frame as
                    # this call's pop: no second `stack/pop` (it would fold as a phantom
                    # pop), no `release_dropped_frames`. Never hold
                    # `_stack_lock` across a manager call to close the race (D-001 of plan
                    # d9092060, anchored above). The merge into the parent above already
                    # happened and is not undone: claiming the frame before the merge is
                    # the full fix (it would reorder D-056 of baa37f40 and D-006 of
                    # 8525c797), out of scope.
                    raise end_error
            # the frame is gone: its call marks and temp definitions go (D-006 of plan 8525c797)
            release_dropped_frames(self, [current_frame.conversation_id])

            response = self._generate_resume_message(context_to_merge)
            record_pop(
                self,
                conversation_id,
                current_frame.conversation_id,
                current_frame.fsm_id,
                merge_strategy_enum.value,
                len(context_to_merge or {}),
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
        """Get conversation data for a stack frame.

        Raises:
            FSMError: If context retrieval fails (orphaned conversation, FSM corruption).
        """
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

    def _collect_pop_context(
        self,
        frame: FSMStackFrame,
        fsm_context: dict[str, Any],
        context_to_return: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Collect context to merge back when popping an FSM."""
        result: dict[str, Any] = {}
        if frame.return_context:
            result.update(frame.return_context)
        if context_to_return:
            result.update(context_to_return)
        # Explicitly-requested shared keys are honored regardless of prefix:
        # fall back to the sub-FSM's raw context.data for internal-prefixed
        # keys that get_conversation_data() filters out.
        raw_context = (
            self.fsm_manager.copy_raw_context_data(frame.conversation_id) or {}
        )
        missing_keys = []
        for key in frame.shared_context_keys or []:
            if key in fsm_context:
                result[key] = fsm_context[key]
            elif key in raw_context:
                result[key] = raw_context[key]
            else:
                missing_keys.append(key)
        if missing_keys:
            logger.warning(
                f"Shared context keys not found in sub-FSM: {missing_keys}. "
                f"These will not be merged back to parent FSM."
            )
        return result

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
            # C11: the definition's NAME, not `str(definition)` (the whole
            # pydantic repr: every state, persona and instruction text).
            summary_context = {
                "_sub_conversation_summary": {
                    "fsm_type": current_frame.fsm_definition.name,
                    "final_context": current_fsm_context,
                    "exchange_count": len(current_history),
                }
            }
            self._merge_context_with_strategy(
                previous_frame.conversation_id,
                summary_context,
                ContextMergeStrategy.UPDATE,
            )
        except (FSMError, ValueError) as e:
            logger.warning(f"Could not preserve sub-conversation summary: {e!s}")

    def _merge_context_with_strategy(
        self,
        conversation_id: str,
        context_to_merge: dict[str, Any],
        strategy: ContextMergeStrategy = ContextMergeStrategy.UPDATE,
    ) -> None:
        """Merge context using specified strategy."""
        if not context_to_merge:
            return

        try:
            current_context = self.fsm_manager.get_conversation_data(conversation_id)
        except (FSMError, ValueError) as ctx_err:
            logger.warning(
                f"Could not retrieve context for {conversation_id}: {ctx_err}"
            )
            current_context = {}

        if strategy == ContextMergeStrategy.UPDATE:
            merged_context = {**current_context, **context_to_merge}
        else:  # ContextMergeStrategy.PRESERVE: the enum has two members
            merged_context = current_context.copy()
            for key, value in context_to_merge.items():
                if key not in current_context:
                    merged_context[key] = value

        # Only pass changed keys to avoid triggering handlers for unchanged data
        diff = {
            k: v
            for k, v in merged_context.items()
            if k not in current_context or current_context[k] != v
        }
        if diff:
            self.fsm_manager.update_conversation_context(conversation_id, diff)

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

    # ==========================================
    # CONTEXT AND STACK MANAGEMENT METHODS
    # ==========================================

    def update_context(
        self, conversation_id: str, context_update: dict[str, Any]
    ) -> None:
        """
        Update context data for the current FSM in conversation.

        Args:
            conversation_id: Root conversation ID
            context_update: Dictionary of context keys to update
        """
        if not isinstance(context_update, dict):
            raise TypeError("context_update must be a dictionary")
        if not context_update:
            return
        current_fsm_id = self._get_current_fsm_conversation_id(conversation_id)
        self.fsm_manager.update_conversation_context(current_fsm_id, context_update)
        record_context_update(self, conversation_id, current_fsm_id, context_update)

    def get_stack_depth(self, conversation_id: str) -> int:
        """
        Get the current FSM stack depth for a conversation.

        Args:
            conversation_id: Root conversation ID

        Returns:
            Number of FSMs on the stack (1 = base FSM only)
        """
        with self._stack_lock:
            if conversation_id not in self.conversation_stacks:
                raise ValueError(
                    f"Unknown conversation ID: {conversation_id}. "
                    f"Call start_conversation() first."
                )
            # D-014: second method that bypasses _get_current_fsm_conversation_id.
            self._last_accessed[conversation_id] = time.monotonic()
            return len(self.conversation_stacks[conversation_id])

    def get_sub_conversation_id(self, conversation_id: str) -> str:
        """
        Get the internal conversation ID of the current (top-of-stack) sub-FSM.

        Useful for extensions that need to track sub-FSM identity
        across push/pop operations.

        Args:
            conversation_id: Root conversation ID

        Returns:
            The internal conversation ID of the active sub-FSM
        """
        return self._get_current_fsm_conversation_id(conversation_id)
