"""The conversation reads and the end of a conversation for ``API`` (``LifecycleMixin``): the
ended-conversation cache, the getters, ``end_conversation``, ``list_active_conversations`` and
``cleanup_stale_conversations``.

``end_conversation`` reads the cache, ends the frames, then drops the bookkeeping under one
``_stack_lock`` hold: never reorder it.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from fsm_llm.core.definitions import ConversationBusyError, FSMError
from fsm_llm.handlers import HandlerExecutionError
from fsm_llm.logging import logger

from .events import record_ended, record_pop, release_event_writer
from .frame_stacks import frame_stacks
from .helpers import _read_or_ended, handle_conversation_errors
from .ledger import release_dropped_frames
from .notices import drop_inbox
from .surface import _ApiSurface

if TYPE_CHECKING:
    from .stack import FSMStackFrame

# The ``merge_strategy`` of the ``stack/pop`` of a frame an ``end_conversation`` dropped: it merged
# nothing (the fold never reads the field; a pop writes ``update``).
_DROPPED_MERGE = "none"

# Bound of the per-API cache of ended-conversation snapshots (oldest evicted).
MAX_ENDED_CONVERSATIONS_CACHE = 10_000


class LifecycleMixin(_ApiSurface):
    """The ended-conversation cache, the getters and the end of one ``API``'s conversations."""

    def _ended_cache_entry(self, conversation_id: str) -> dict[str, Any] | None:
        """The ended-conversation cache entry for ``conversation_id``
        (``{"data", "state", "history"}``), or None.

        Takes ``_stack_lock`` for the one dict read: never call it with the lock held.
        """
        with self._stack_lock:
            return self._ended_conversations.get(conversation_id)

    def _conversation_gone(self, conversation_id: str) -> bool:
        """True when ``conversation_id`` no longer resolves to a live FSM
        instance (its stack is gone, or the top frame's instance was torn
        down): the licence for a getter's ended-cache fallback. Never raises."""
        try:
            current_fsm_id = self._get_current_fsm_conversation_id(conversation_id)
        except ValueError:
            return True
        return not self.fsm_manager.has_instance(current_fsm_id)

    @handle_conversation_errors
    def get_data(self, conversation_id: str) -> dict[str, Any]:
        """The collected context data of the current (top-of-stack) FSM; the cached copy
        once the conversation has ended and been closed."""
        return _read_or_ended(
            self,
            conversation_id,
            lambda manager, frame_id: manager.get_conversation_data(frame_id),
            "data",
            {},
        )

    @handle_conversation_errors
    def has_conversation_ended(self, conversation_id: str) -> bool:
        """True for a terminal state and for a conversation that has ended and been
        closed (its snapshot is cached).

        An ID that was never started, or whose snapshot is gone, answers ``False``
        rather than raising ``ValueError`` like the other getters.
        """
        try:
            current_fsm_id = self._get_current_fsm_conversation_id(conversation_id)
            ended: bool = self.fsm_manager.has_conversation_ended(current_fsm_id)
            return ended
        except ConversationBusyError:
            raise
        except (ValueError, KeyError, FSMError):
            if self._conversation_gone(conversation_id):
                return self._ended_cache_entry(conversation_id) is not None
            raise

    @handle_conversation_errors
    def get_current_state(self, conversation_id: str) -> str:
        """The current state id of the active FSM (the cached one once ended)."""
        return _read_or_ended(
            self,
            conversation_id,
            lambda manager, frame_id: manager.get_conversation_state(frame_id),
            "state",
            "unknown",
        )

    @handle_conversation_errors
    def get_conversation_history(self, conversation_id: str) -> list[dict[str, str]]:
        """Get conversation history for current FSM (cached history once ended)."""
        return _read_or_ended(
            self,
            conversation_id,
            lambda manager, frame_id: manager.get_conversation_history(frame_id),
            "history",
            [],
        )

    def _frame_instance_present(self, frame_id: str) -> bool:
        """True if the FSMManager still holds ``frame_id``'s instance. After a
        failed end this means the end was refused and nothing was torn down."""
        return self.fsm_manager.has_instance(frame_id)

    def _drop_ended_frames(
        self, conversation_id: str, ended: set[str]
    ) -> list[tuple[FSMStackFrame, FSMStackFrame, int]]:
        """Remove already-ended frames from a conversation's live stack.

        Returns ``(frame, parent, depth)`` for each frame it removed, top first, where ``depth``
        is the stack length right after that frame's removal (the depth its ``stack/pop`` logs)."""
        if not ended:
            return []
        return frame_stacks(self).drop(conversation_id, ended)

    @handle_conversation_errors("Failed to end conversation")
    def end_conversation(self, conversation_id: str) -> None:
        """End a conversation and clean up every FSM in its stack.

        Raises:
            ConversationBusyError: a turn holds a frame's lock past
                ``END_CONVERSATION_LOCK_TIMEOUT_SECONDS``. The conversation stays
                active with its remaining frames; retry after the turn.
            HandlerExecutionError: an END handler raised (a critical one, or
                ``handler_error_mode="raise"``). It is raised AFTER the teardown:
                every frame is ended and the log writer is released.

        Any other failure of a frame's end is a WARNING and the end proceeds. An id
        with no stack (unknown, already ended, or held by another API on a shared
        event log) raises before the writer release, so it never closes a writer
        this API did not open.
        """
        # Read the cache, end the frames, then drop the API bookkeeping; dropping first loses a refused end, and a refusal must reach the caller.
        try:
            current_fsm_id: str | None = self._get_current_fsm_conversation_id(
                conversation_id
            )
        except ValueError:
            current_fsm_id = None
        ended_cache: dict[str, Any] | None = None
        if current_fsm_id is not None:
            # Only the lock-timeout refusal blocks the end; any other snapshot error is skipped (the ended cache is best effort), or the conversation could never be ended.
            try:
                ended_cache = self.fsm_manager.get_end_snapshot(current_fsm_id)
            except ConversationBusyError:
                raise  # refused: a turn is running; nothing changed
            except Exception as e:
                logger.warning(
                    f"Ending {conversation_id} without an ended-conversation "
                    f"cache entry: snapshot failed ({type(e).__name__}: {e!s})"
                )
                ended_cache = None

        stack = frame_stacks(self).snapshot(conversation_id)
        frame_ids = [f.conversation_id for f in reversed(stack)] or [conversation_id]
        ended: set[str] = set()
        end_error: Exception | None = None
        unstacked_error: Exception | None = None
        for frame_id in frame_ids:
            try:
                self.fsm_manager.end_conversation(frame_id)
                ended.add(frame_id)
            except Exception as e:
                if self._frame_instance_present(frame_id):
                    dropped = self._drop_ended_frames(conversation_id, ended)
                    # The frames above the refusing one are gone, and they leave the way a hand
                    # pop's frame does (`pop_fsm`): marks and temp
                    # defs through the one cleanup, then one `stack/pop` per frame, top first. The pop
                    # merges nothing and does NOT read the parent's state: the refusing frame is
                    # held by a turn and a read waits for it. The refusing frame and the root stay.
                    release_dropped_frames(self, ended)
                    for frame, parent, depth in dropped:
                        record_pop(
                            self,
                            conversation_id,
                            frame.conversation_id,
                            frame.fsm_id,
                            _DROPPED_MERGE,
                            0,
                            depth,
                            parent_id=parent.conversation_id,
                            read_parent_state=False,
                        )
                    raise
                ended.add(frame_id)
                if isinstance(e, HandlerExecutionError) and end_error is None:
                    end_error = e  # raised after the teardown below
                elif not stack:
                    unstacked_error = e  # no stack: raised below
                else:
                    logger.warning(f"Error ending FSM {frame_id}: {e!s}")

        # The cache write and eviction share this lock hold with the bookkeeping drop (a reader in between saw neither); dict ops only, never call FSMManager here.
        with self._stack_lock:
            self.conversation_stacks.pop(conversation_id, None)
            self._last_accessed.pop(conversation_id, None)
            self._call_marks.forget(frame_ids)  # what settle kept for the child frames
            if ended_cache is not None:
                self._ended_conversations[conversation_id] = ended_cache
                if len(self._ended_conversations) > self._MAX_ENDED_CACHE:
                    self._ended_conversations.pop(next(iter(self._ended_conversations)))
        # after the stack is gone: a notify that races the end finds no conversation
        drop_inbox(self, conversation_id)
        if unstacked_error is not None:
            # An id this API never held (unknown, ended, or owned by another API on a shared event
            # log) has nothing of this API's to tear down: raise before the writer release, which
            # would close the writer the owner of that id holds.
            raise unstacked_error

        # Pushed sub-FSM definitions live in _temp_fsm_definitions for the frame's
        # lifetime. This conversation's frames are already out of conversation_stacks,
        # so release any temp definition no OTHER live conversation still references.
        self._release_unreferenced_temp_definitions()
        # The event log: a finished root conversation holds no writer, file or lock.
        record_ended(self, conversation_id, (ended_cache or {}).get("state"))
        release_event_writer(self, conversation_id)
        if end_error is not None:
            raise end_error

    # Detach lets go without ending: no END handlers, no stack/pop or turn/end, the writer released and the lines kept, refused with a shape log, frames dropped in one lock hold.
    def detach(self, conversation_id: str) -> None:
        """Let go of a conversation without ending it: its event log keeps the continuation.

        For a run that stopped to wait: ``API.resume`` of an ``API`` on the same log continues it
        (in another process too when the log is a directory). The whole stack of *conversation_id* (a root id) leaves this
        ``API`` and the log writer is released. No END handler runs, nothing is written and no
        ended snapshot is cached: the conversation did not end, it is only not here any more (a
        reader raises not found, and ``has_conversation_ended`` is False).

        Raises ``FSMError``, at once and with nothing changed, for: a log at level ``shape``
        (nothing could continue the conversation); an id with no stack in this
        ``API``; a settle in progress; a turn, a handler or a reader holding one of its frames.
        """
        if not self._event_log.stores_values:
            raise FSMError(
                "detach needs an event log that stores values: nothing else could continue "
                f"conversation {conversation_id} (end it instead)"
            )
        marks = self._call_marks
        with self._stack_lock:
            stack = self.conversation_stacks.get(conversation_id) or []
            frame_ids = [frame.conversation_id for frame in stack]
            busy = conversation_id in marks.settling
            if frame_ids and not busy:
                marks.settling.add(conversation_id)  # no settle runs beside the detach
        if not frame_ids:
            raise FSMError(f"Conversation not found: {conversation_id}")
        if busy:
            raise FSMError(
                f"Conversation {conversation_id} is being settled by a turn entry; retry "
                "after it finishes"
            )
        try:
            self.fsm_manager.detach_conversations(frame_ids[::-1])  # all or nothing
            with self._stack_lock:
                marks.forget(frame_ids)
            self._abandon_half_restored(conversation_id, ended=False)
        finally:
            with self._stack_lock:
                marks.settling.discard(conversation_id)

    def list_active_conversations(self) -> list[str]:
        """List all active conversation IDs."""
        return frame_stacks(self).roots()

    def cleanup_stale_conversations(
        self, max_idle_seconds: float = 3600.0
    ) -> list[str]:
        """End conversations idle for longer than ``max_idle_seconds``; return their ids.
        Call it periodically to bound the memory abandoned conversations hold."""
        now = time.monotonic()
        stale_ids: list[str] = []
        with self._stack_lock:
            for conv_id, last_access in self._last_accessed.items():
                if now - last_access > max_idle_seconds:
                    stale_ids.append(conv_id)

        cleaned: list[str] = []
        for conv_id in stale_ids:
            try:
                # TOCTOU: conversation may have been ended by another thread between the
                # stale-ID collection above and this call. The FSMError is caught below.
                self.end_conversation(conv_id)
                cleaned.append(conv_id)
            except Exception as e:
                logger.warning(
                    f"Failed to clean up stale conversation {conv_id}: {e!s}"
                )
                # An END handler that raised did so AFTER the teardown: the conversation is
                # gone and counts as cleaned up (a refusal or a real failure keeps it listed).
                if conv_id not in self.list_active_conversations():
                    cleaned.append(conv_id)

        if cleaned:
            logger.info(f"Cleaned up {len(cleaned)} stale conversations")
        return cleaned
