"""The push support of ``API`` (``PushSupportMixin``): the depth check, the inputs of a host
push, the history a ``call`` hands over, and the cleanup of a failed push.

``StackMixin`` (``stack.py``) inherits this class. ``_stack_lock`` is the plain non-reentrant
``Lock`` of the API, never held across an ``FSMManager`` call or an await.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.constants import DEFAULT_MAX_STACK_DEPTH
from fsm_llm.core.definitions import CallApplication, FSMDefinition, FSMError
from fsm_llm.engine.kinds.call_inputs import (
    InputSide,
    call_inputs,
    filter_caller_inputs,
)
from fsm_llm.logging import logger

from .ledger import release_pending_push
from .surface import _ApiSurface

# The target of the call application a host push stands for: a name, never resolved.
_HOST_TARGET = "host"


class PushSupportMixin(_ApiSurface):
    """The depth check, what a child is handed and the cleanup of a failed push."""

    def _validate_stack_depth(self, conversation_id: str) -> None:
        """Raise FSMError if FSM stack depth limit is reached."""
        current_depth = len(self.conversation_stacks.get(conversation_id, []))
        if current_depth >= DEFAULT_MAX_STACK_DEPTH:
            raise FSMError(
                f"FSM stack depth limit ({DEFAULT_MAX_STACK_DEPTH}) reached for "
                f"conversation {conversation_id}. Cannot push more FSMs."
            )

    def _host_inputs(
        self, frame_id: str, child: FSMDefinition, declared: Any
    ) -> dict[str, Any]:
        """What a host push hands *child*: *declared* read from the frame *frame_id* as a
        ``call`` state reads its ``inputs``, then the frame filter of a call.

        ``ValueError`` for a declaration a call could not make, ``FSMError`` for a missing
        input.
        """
        application = CallApplication(target=_HOST_TARGET, inputs=declared)
        data = self.fsm_manager.copy_raw_context_data(frame_id) or {}
        values = call_inputs(application, data, copy_values=True)
        if values is None:
            raise FSMError(
                "push_fsm: an input it names is missing from the current frame"
            )
        return filter_caller_inputs(
            values,
            side=InputSide.FRAME,
            source=f"FSM '{child.name}'",
            definition=child,
        )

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
        *,
        run_end_handlers: bool = True,
    ) -> None:
        """Clean up after a failed push; *pending_id* is the id THIS attempt counted in flight.

        The child (if any) is ended with its END handlers or, with ``run_end_handlers=False``
        (a rebuild after an interrupt), dropped with no handler. Either way the in-flight count
        of *pending_id* is released and the unreferenced temporary definitions go, even when
        the cleanup is itself interrupted. Only an ``Exception`` of the end is swallowed.
        """
        # Release the temp definition by reference, never by an unconditional pop: a live frame of another conversation may share the content-hash id.
        try:
            if new_conversation_id and not run_end_handlers:
                self.fsm_manager._cleanup_conversation_resources(new_conversation_id)
            elif new_conversation_id:
                try:
                    self.fsm_manager.end_conversation(new_conversation_id)
                except Exception as cleanup_err:
                    logger.debug(
                        f"Failed to clean up orphaned conversation {new_conversation_id}: {cleanup_err}"
                    )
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
