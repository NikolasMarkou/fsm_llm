"""The push support of ``API`` (``PushSupportMixin``): the depth check, the initial context of a
pushed child, and the cleanup of a failed push.

Layer ``engine`` (plan 32019baf, step 3: a pure move out of ``stack.py``, which had come within the
headroom of the module-size cap; method bodies, comments and ``# DECISION`` anchors are unchanged).
``StackMixin`` (``stack.py``) inherits this class, so ``API`` has the same methods as before.
``_stack_lock`` is the plain non-reentrant ``Lock`` of the API, never held across an ``FSMManager``
call or an await.

Interface contract (all private to the package; ``self`` is an ``API``):

- ``_validate_stack_depth(conversation_id)``: ``FSMError`` when the stack is at
  ``DEFAULT_MAX_STACK_DEPTH``, else ``None``.
- ``_build_push_context(current_fsm_id, context_to_pass, preserve_history, inherit_context, *,
  child_definition) -> dict``: the initial context of the child (inherited data minus the result
  keys of the kinds that do not inherit them, then ``context_to_pass``, then the history).
- ``_rollback_push(pending_id, new_conversation_id, *, run_end_handlers=True)``: end or drop the
  half-started child, uncount the in-flight id and release unreferenced temp definitions; only an
  ``Exception`` of the end is swallowed.
- ``_release_unreferenced_temp_definitions()``: takes ``_stack_lock`` itself, never raises.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.constants import DEFAULT_MAX_STACK_DEPTH
from fsm_llm.core.definitions import FSMDefinition, FSMError
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.logging import logger

from .ledger import release_pending_push
from .surface import _ApiSurface


class PushSupportMixin(_ApiSurface):
    """The depth check, the child's initial context and the cleanup of a failed push."""

    def _validate_stack_depth(self, conversation_id: str) -> None:
        """Raise FSMError if FSM stack depth limit is reached."""
        current_depth = len(self.conversation_stacks.get(conversation_id, []))
        if current_depth >= DEFAULT_MAX_STACK_DEPTH:
            raise FSMError(
                f"FSM stack depth limit ({DEFAULT_MAX_STACK_DEPTH}) reached for "
                f"conversation {conversation_id}. Cannot push more FSMs."
            )

    def _build_push_context(
        self,
        current_fsm_id: str,
        context_to_pass: dict[str, Any] | None,
        preserve_history: bool,
        inherit_context: bool,
        *,
        child_definition: FSMDefinition,
    ) -> dict[str, Any]:
        """Build initial context for pushed FSM from inheritance and passed context.

        The inherited part never carries the ``result_key`` of a completion or
        synthesize state of ``child_definition``: that key belongs to the
        child's own calls or run. ``context_to_pass`` is applied after and may
        set it.
        """
        initial_context: dict[str, Any] = {}

        if inherit_context:
            try:
                initial_context.update(
                    self.fsm_manager.get_conversation_data(current_fsm_id)
                )
            except KeyError as e:
                logger.warning(f"Could not inherit context (missing key): {e!s}")
            # DECISION plan-2026-10-01T093600-944e2692/D-029: an inherited
            # completion result made the child's completion state skip its
            # call (skip-if-set) and "answer" with the parent's reply. Do NOT
            # inherit a key a child completion state owns (D-021), and do NOT
            # drop it from an explicit `context_to_pass`. See D-029.
            # DECISION plan-2026-11-12T073150-d454fd62/D-022: the same drop for
            # a synthesize state's result key, for a different reason. A child
            # pushed here with `inherit_context=True` routed on the parent's
            # stale `synthesis_result` (its edges must read that key) before
            # any run wrote one. It is NOT that a runner skips the child: the
            # runner pushes its own children with `inherit_context=False` and
            # never serves a child pushed by a user. Do NOT restore that
            # "skips its own run" reason, and do NOT drop the key from an
            # explicit `context_to_pass`.
            for state in child_definition.states.values():
                spec = kind_of(state)
                if not spec.inherits_result_on_push:
                    key = spec.result_key(state)
                    if key is not None:
                        initial_context.pop(key, None)

        if context_to_pass:
            initial_context.update(context_to_pass)

        if preserve_history:
            try:
                history = self.fsm_manager.get_conversation_history(current_fsm_id)
                initial_context["_inherited_history"] = history
            except (FSMError, ValueError) as e:
                logger.warning(f"Could not preserve history: {e!s}")

        return initial_context

    def _rollback_push(
        self,
        pending_id: str | None,
        new_conversation_id: str | None,
        *,
        run_end_handlers: bool = True,
    ) -> None:
        """Clean up after a failed push; *pending_id* is the id THIS attempt counted in flight.

        Contract: the child *new_conversation_id* (if any) is ended through ``end_conversation``
        (its END handlers run, the push path), or, with ``run_end_handlers=False`` (the restore
        rebuild of ``fork`` and ``resume`` after an interrupt, D-010 of plan 0bcc06f1), dropped
        through ``FSMManager._cleanup_conversation_resources`` with no handler. Either way the
        in-flight count of *pending_id* is released and the unreferenced temporary definitions
        go, even when the cleanup of the child is itself interrupted (the interrupt then
        propagates). Only an ``Exception`` of the end is swallowed.
        """
        # DECISION plan-2026-07-21T045419-9925aa3a/D-011
        # Do NOT unconditionally pop the temp definition of this push (`pending_id`)
        # here. A failed push can share its content-hash id with a live frame in
        # ANOTHER conversation (two conversations pushing the same sub-FSM); an
        # unconditional pop would evict a def that conversation still needs. Release by reference
        # instead — the helper drops the id iff no live frame references it.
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

        DECISION plan-2026-07-21T045419-9925aa3a/D-011
        Reference-aware cleanup: a content-hash FSM id is SHARED across
        conversations on one API instance, so a single temp def may back
        several live frames. Compute the set of ``fsm_id``s used by every frame
        in every live stack under ``_stack_lock``, then drop only temp entries
        absent from that set. Do NOT drop a temp entry merely because one
        referencing conversation ended — that reintroduces
        ``FSMDefinitionNotFoundError`` (a ``ValueError``) for the conversations
        still using it.

        Contract: takes no args; acquires ``_stack_lock`` internally (callers
        must NOT already hold it); mutates ``_temp_fsm_definitions`` in place;
        returns None; never raises.
        """
        with self._stack_lock:
            # DECISION plan-2026-07-21T045419-9925aa3a/D-011
            # Treat in-flight pushes (registered temp def, frame not yet
            # appended) as referenced. Without `| self._pending_push_ids` a
            # cleanup racing a concurrent push evicts a def that push is about
            # to reference — the exact register→append window H1 must survive.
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
