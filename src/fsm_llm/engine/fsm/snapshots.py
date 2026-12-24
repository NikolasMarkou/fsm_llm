"""Reads, snapshots and the restore seed of ``FSMManager`` (``SnapshotsMixin``).

``_read_under_lock`` and ``_acquire_or_refuse`` are the one place a read takes ``conv_lock``
(the comments below say why ``_lock`` is released first).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, TypeVar

from fsm_llm.constants import (
    CONTEXT_KEY_VISITS_INTERNAL,
    END_CONVERSATION_LOCK_TIMEOUT_SECONDS,
    PROVENANCE_METADATA_KEY,
)
from fsm_llm.core.definitions import (
    ConversationBusyError,
    FSMError,
    FSMInstance,
    StateNotFoundError,
    StateResult,
)
from fsm_llm.engine.turn.arrival import ended_result
from fsm_llm.logging import logger

from .helpers import (
    _conversation_entry,
    _require_registered,
    _strip_internal_mapping,
    with_conversation_context,
)

if TYPE_CHECKING:
    from fsm_llm.core.definitions import FSMDefinition, State

    from .gate import TurnGate


# Return type of a read snapshot (see FSMManager._read_under_lock).
_SnapshotT = TypeVar("_SnapshotT")


def snapshot_from_instance(inst: FSMInstance) -> dict[str, Any]:
    """The fields of ``SnapshotsMixin.get_conversation_snapshot`` read from ONE instance.

    The caller holds the instance's ``conv_lock`` (or owns the instance). In-memory work
    only: no definition lookup, no manager lock. Shared with the event log's state blob.
    """
    wm_obj = inst.context.working_memory
    working_memory: dict[str, dict[str, Any]] | None = None
    hidden_buffers: list[str] = []
    # WorkingMemory guards its buffers with its own lock, independent of `_lock` and
    # `conv_lock`, so `to_dict()` here inverts neither FSMManager lock.
    if wm_obj is not None and hasattr(wm_obj, "to_dict"):
        working_memory = wm_obj.to_dict()
        hidden_buffers = sorted(getattr(wm_obj, "hidden_buffers", frozenset()))
    snapshot: dict[str, Any] = {
        "current_state": inst.current_state,
        "context_data": _strip_internal_mapping(inst.context.data),
        "conversation_history": inst.context.conversation.get_recent(),
        "working_memory": working_memory,
        "hidden_buffers": hidden_buffers,
        "provenance": dict(inst.context.metadata.get(PROVENANCE_METADATA_KEY) or {}),
        # The summary is read in the same hold as the history it complements; never through a separate call.
        "conversation_summary": inst.context.conversation.summary,
    }
    # The visit counter (internal, so not in `context_data`): present only for a conversation
    # that has one, so the snapshot of any other keeps its exact keys.
    visits = inst.context.data.get(CONTEXT_KEY_VISITS_INTERNAL)
    if visits:
        snapshot["visits"] = dict(visits)
    return snapshot


class SnapshotsMixin:
    """Reads, snapshots and the restore seed of ``FSMManager``, all under ``conv_lock``."""

    if TYPE_CHECKING:
        # Provided by ``FSMManager`` (declared for mypy only).
        _lock: threading.Lock
        _conversation_locks: dict[str, TurnGate]
        instances: dict[str, FSMInstance]

        def get_fsm_definition(self, fsm_id: str) -> FSMDefinition: ...

        def resolve_state_definition(
            self, instance: FSMInstance, conversation_id: str | None = None
        ) -> State: ...

    @staticmethod
    def _acquire_or_refuse(conv_lock: Any, conversation_id: str) -> None:
        """Acquire ``conv_lock`` for an end-of-conversation step, bounded.

        Returns with the lock HELD; the caller releases it. Not acquired within
        ``END_CONVERSATION_LOCK_TIMEOUT_SECONDS`` (read at call time): logs ERROR and
        raises ``ConversationBusyError`` with nothing changed.
        """
        if not conv_lock.acquire(timeout=END_CONVERSATION_LOCK_TIMEOUT_SECONDS):
            logger.error(
                f"Timed out after {END_CONVERSATION_LOCK_TIMEOUT_SECONDS}s waiting "
                f"for conversation lock on {conversation_id}; a turn is still "
                "running, conversation NOT ended"
            )
            raise ConversationBusyError(
                f"Conversation {conversation_id} is still processing a turn; "
                "end_conversation refused (retry after the turn completes)",
                conversation_id=conversation_id,
            )

    def _read_under_lock(
        self,
        conversation_id: str,
        snapshot_fn: Callable[[FSMInstance], _SnapshotT],
        *,
        bounded: bool = False,
    ) -> _SnapshotT:
        """Run ``snapshot_fn`` against a conversation under its ``conv_lock``.

        ``bounded=True`` waits for the lock at most
        ``END_CONVERSATION_LOCK_TIMEOUT_SECONDS`` (the end path); the default waits as
        long as the running turn takes. Raises ``FSMError`` for a conversation that is
        unknown or ended while the call waited, and ``ConversationBusyError`` at once on
        the thread of an event loop while a task of that loop holds the conversation.

        HARD RULE: ``snapshot_fn`` runs under ``conv_lock`` and does only fast in-memory
        work. It never calls ``resolve_state_definition`` or ``get_fsm_definition`` (a
        cache miss runs ``fsm_loader`` under the lock) nor anything that takes
        ``self._lock`` (a lock-order inversion). Resolve state after this call returns.
        """
        # Take `_lock` only for the dict lookup and release it before `conv_lock`.
        with self._lock:
            instance, conv_lock = _conversation_entry(self, conversation_id)

        # The wait for the gate is where an end_conversation queued before this reader
        # removes the conversation: re-check, lock-free, once the gate is held (both
        # branches) and raise the not-found error. Do NOT take `_lock` for it.
        if not bounded:
            with conv_lock:
                _require_registered(self, conversation_id, instance)
                return snapshot_fn(instance)
        self._acquire_or_refuse(conv_lock, conversation_id)
        try:
            _require_registered(self, conversation_id, instance)
            return snapshot_fn(instance)
        finally:
            conv_lock.release()

    def get_end_snapshot(self, conversation_id: str) -> dict[str, Any]:
        """Read what ``API.end_conversation`` caches, under ONE bounded hold.

        Returns ``{"data", "state", "history"}`` (the views of the three getters) as one
        point-in-time read; raises as ``_read_under_lock(bounded=True)``.
        """
        # The end path's read is bounded like the end itself; never switch `API.end_conversation` to the waiting getters and never bound the ordinary getters.
        return self._read_under_lock(
            conversation_id,
            lambda inst: {
                "data": _strip_internal_mapping(inst.context.data),
                "state": inst.current_state,
                "history": inst.context.conversation.get_recent(),
            },
            bounded=True,
        )

    @with_conversation_context
    def has_conversation_ended(self, conversation_id: str, log: Any = None) -> bool:
        """Check if conversation has reached terminal state."""
        instance = self._read_under_lock(conversation_id, lambda inst: inst)

        # State resolution may run fsm_loader on a cache miss, so it happens
        # OUTSIDE conv_lock (the _read_under_lock snapshot has already returned).
        current_state = self.resolve_state_definition(instance, conversation_id)

        is_ended = not current_state.transitions
        if is_ended:
            log.debug(f"Conversation reached terminal state: {instance.current_state}")

        return is_ended

    def get_conversation_data(self, conversation_id: str) -> dict[str, Any]:
        """Get collected context data (internal metadata keys filtered out).

        Internal-prefixed keys are DROPPED (not redacted) at every nesting level. A
        container deeper than ``MAX_CONTEXT_FILTER_DEPTH`` is dropped, never returned
        unfiltered.
        """
        # Filter UNDER conv_lock: the filter rebuilds the whole structure, so one pass
        # gives an independent snapshot a concurrent turn can neither tear nor resize.
        return self._read_under_lock(
            conversation_id,
            lambda inst: _strip_internal_mapping(inst.context.data),
        )

    def get_conversation_state(self, conversation_id: str) -> str:
        """Get current state of conversation."""
        return self._read_under_lock(conversation_id, lambda inst: inst.current_state)

    def set_conversation_state(self, conversation_id: str, state_name: str) -> None:
        """Set an existing conversation's current state to a validated FSM state.

        Raises `FSMError` if the conversation is unknown or `state_name` is not a state
        of its FSM definition. Used by session restore.
        """
        # The validated, locked setter lives in the manager (the membership check stops a foreign state id); release `_lock` before resolving the definition or taking `conv_lock`.
        with self._lock:
            instance, conv_lock = _conversation_entry(self, conversation_id)

        fsm_def = self.get_fsm_definition(instance.fsm_id)
        if state_name not in fsm_def.states:
            raise FSMError(f"'{state_name}' is not a state in FSM '{instance.fsm_id}'")

        with conv_lock:
            _require_registered(self, conversation_id, instance)
            instance.current_state = state_name

    def get_conversation_history(self, conversation_id: str) -> list[dict[str, str]]:
        """Get conversation history."""
        # get_recent() returns a NEW list; taking it under conv_lock keeps it
        # consistent with a concurrent turn's exchanges mutation.
        return self._read_under_lock(
            conversation_id,
            lambda inst: inst.context.conversation.get_recent(),
        )

    # Read everything under one `conv_lock` hold; never split this into separate getter calls (the parts would disagree).
    def get_conversation_snapshot(self, conversation_id: str) -> dict[str, Any]:
        """The whole state of a conversation, read under ONE ``conv_lock`` hold.

        Returns a dict with ``current_state``, ``context_data`` (as
        ``get_conversation_data``), ``conversation_history``, ``working_memory``
        (``WorkingMemory.to_dict()`` or ``None``), ``hidden_buffers`` (sorted names),
        ``provenance``, ``conversation_summary`` and, only for a conversation that keeps
        the visit counter, ``visits`` (``{state_id: count}``).

        Only the READ is atomic: the nested values of ``conversation_history`` and
        ``working_memory`` still alias the live instance (only ``context_data`` is rebuilt
        end to end), so copy before mutating the result. Stack depth is not included.
        """
        return self._read_under_lock(conversation_id, snapshot_from_instance)

    def seed_restored_conversation(
        self,
        conversation_id: str,
        *,
        summary: str | None,
        history: list[dict[str, str]],
        provenance: dict[str, Any] | None,
        working_memory: Any,
        internal_context: Mapping[str, Any] | None = None,
    ) -> None:
        """Apply a restored frame's seeds under ONE ``conv_lock`` hold.

        For a conversation freshly started by a restore, ``fork`` or ``resume``. An
        argument that is ``None`` keeps the fresh conversation's value.
        ``internal_context`` entries are written as they are: the CALLER vets the keys
        and passes only the names the frame's definition declares.
        """

        def _seed(inst: FSMInstance) -> None:
            conversation = inst.context.conversation
            # Seed the saved summary before replaying history: a replay that trims appends to it, and setting it afterwards would overwrite that.
            if summary is not None:
                conversation.summary = summary
            for exchange in history:
                if "user" in exchange:
                    conversation.add_user_message(exchange["user"])
                if "system" in exchange:
                    conversation.add_system_message(exchange["system"])
            if provenance is not None:
                inst.context.metadata[PROVENANCE_METADATA_KEY] = dict(provenance)
            if working_memory is not None:
                inst.context.working_memory = working_memory
            if internal_context:
                inst.context.update(dict(internal_context))

        self._read_under_lock(conversation_id, _seed)

    def has_instance(self, conversation_id: str) -> bool:
        """True if an FSM instance is registered for ``conversation_id``
        (read under ``_lock``; never raises)."""
        with self._lock:
            return conversation_id in self.instances

    def copy_raw_context_data(self, conversation_id: str) -> dict[str, Any] | None:
        """A shallow copy of the UNFILTERED ``context.data``; ``None`` if unknown.

        Internal and secret-looking keys are included: it is for framework readers, do
        not hand it to a user as it is. Taken under ``_lock`` only, NOT through
        ``_read_under_lock``: it neither waits for a turn in flight nor raises for one,
        so the copy can land between two writes of a running turn.
        """
        with self._lock:
            instance = self.instances.get(conversation_id)
            return None if instance is None else dict(instance.context.data)

    def ended_result(self, conversation_id: str) -> StateResult | None:
        """What the ``result`` of the current state gives the run; ``None`` for a state that
        declares none and an unknown conversation. Read it between turns only."""
        with self._lock:
            instance = self.instances.get(conversation_id)
        if instance is None:
            return None
        states = self.get_fsm_definition(instance.fsm_id).states
        ended_in = instance.current_state
        entered_from = [
            sid
            for sid, source in states.items()
            if any(edge.target_state == ended_in for edge in source.transitions)
        ]
        return ended_result(states[ended_in], instance, entered_from)

    def get_complete_conversation(self, conversation_id: str) -> dict[str, Any]:
        """Get complete conversation data for analysis.

        ``current_state`` is ``{id, description, purpose, is_terminal}`` (``purpose`` is the
        description of a state with no conversation) and, only when the
        state wears a role, ``role`` (its NAME). ``metadata`` is a shallow copy of
        ``context.metadata``: ``_pipeline_extracted`` (provenance digests),
        ``classification_results`` ({field_name: latest record}) and, for the latest turn
        only, ``transition_classification``. ``collected_data`` is the RAW context,
        internal-prefixed and secret-looking keys included: redact it before showing it.
        """
        # Snapshot every mutable container in ONE pass under conv_lock so the parts
        # agree. The last_* refs are replaced by assignment, never mutated in place,
        # so model_dump() on them outside the lock is safe.
        # A positional tuple keeps each element's static type precise.
        (
            fsm_id,
            state_id,
            collected_data,
            history,
            metadata,
            last_extraction,
            last_transition,
            last_response,
        ) = self._read_under_lock(
            conversation_id,
            lambda inst: (
                inst.fsm_id,
                inst.current_state,
                dict(inst.context.data),
                inst.context.conversation.get_recent(),
                dict(inst.context.metadata),
                inst.last_extraction_response,
                inst.last_transition_decision,
                inst.last_response_generation,
            ),
        )

        # Resolve the State OUTSIDE conv_lock (a cache miss runs fsm_loader), from the
        # fsm_id and state_id CAPTURED in the snapshot, never through
        # resolve_state_definition(instance): that re-reads current_state, and a
        # concurrent transition would tear the current_state sub-dict.
        fsm_def = self.get_fsm_definition(fsm_id)
        if state_id not in fsm_def.states:
            raise StateNotFoundError(f"State '{state_id}' not found in FSM '{fsm_id}'")
        current_state = fsm_def.states[state_id]
        form = current_state.conversation

        state_info: dict[str, Any] = {
            "id": state_id,
            "description": current_state.description,
            "purpose": form.purpose if form else current_state.description,
            "is_terminal": not current_state.transitions,
        }
        if current_state.role is not None:
            # The role NAME from the definition of the frame itself (a pushed child
            # answers from its own states); the key is absent, never ``None``, for a
            # state with no role, so a roleless snapshot keeps its exact keys.
            state_info["role"] = current_state.role
        return {
            "id": conversation_id,
            "fsm_id": fsm_id,
            "current_state": state_info,
            "collected_data": collected_data,
            "conversation_history": history,
            "metadata": metadata,
            "last_extraction_response": last_extraction.model_dump()
            if last_extraction
            else None,
            "last_transition_decision": last_transition.model_dump()
            if last_transition
            else None,
            "last_response_generation": last_response.model_dump()
            if last_response
            else None,
        }
