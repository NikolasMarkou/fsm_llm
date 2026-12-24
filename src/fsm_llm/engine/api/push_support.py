"""The push support of ``API`` (``PushSupportMixin``): the history a ``call`` hands over and the
cleanup of a failed push.

``StackMixin`` (``stack.py``) inherits this class. ``_stack_lock`` is the plain non-reentrant
``Lock`` of the API, never held across an ``FSMManager`` call or an await.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.core.definitions import FSMError
from fsm_llm.logging import logger

from .ledger import release_pending_push
from .surface import _ApiSurface


class PushSupportMixin(_ApiSurface):
    """The history handed to a child and the cleanup of a failed push."""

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
