"""The one restore body of ``API`` (``SessionsMixin``), shared by ``fork`` and ``resume``: a
conversation started from a projection of the event log, with the ``WorkingMemory`` rebuild.

A restore takes no manager lock itself: every seed goes through one manager call.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fsm_llm.constants import CONTEXT_KEY_VISITS_INTERNAL
from fsm_llm.core.definitions.arrival import checked_visits
from fsm_llm.engine.events import declared_internal_keys
from fsm_llm.logging import logger
from fsm_llm.memory import WorkingMemory
from fsm_llm.runtime.stores.session import SessionProjection, public_context

from .events import release_event_writer
from .frame_stacks import frame_stacks
from .notices import drop_inbox
from .surface import _ApiSurface


class SessionsMixin(_ApiSurface):
    """Start a conversation from a projection of the log, and drop a half-built one."""

    def _restore_conversation(
        self,
        state: SessionProjection,
        record: Callable[[str], None],
        *,
        conversation_id: str | None = None,
    ) -> str:
        """Start a conversation seeded from *state* and return its id: the ONE restore body.

        *record* takes the new id and writes the lineage record inside the teardown guard;
        *conversation_id* keeps an id (``resume``). Whatever is raised after the start drops
        the conversation, which never ended, and is re-raised.
        """
        # Start conversation with saved context. _suppress_start=True skips
        # the arrival effects and the Pass-2 greeting: a resume is no start.
        kept_id: dict[str, Any] = (
            {} if conversation_id is None else {"_conversation_id": conversation_id}
        )
        # A log is a file: only its public keys seed the context (`public_context`, the
        # one rule of the fold), never an internal one such as a forged `_approval_granted`
        # (the declared transcript keys come through `_restorable_internal` below). The filter
        # sits HERE, at the restore, and never in `start_conversation`: agents seed
        # `_max_iterations` there on purpose.
        conv_id, _ = self.start_conversation(
            initial_context=public_context(state.context_data),
            _suppress_start=True,
            **kept_id,
        )

        current_fsm_id = self._get_current_fsm_conversation_id(conv_id)

        try:
            # All four seeds go through one manager call that takes `_lock` then `conv_lock`; never take either here (lock-order inversion).
            self.fsm_manager.seed_restored_conversation(
                current_fsm_id,
                summary=state.conversation_summary or None,
                history=state.conversation_history,
                provenance=state.provenance or None,
                working_memory=self._restored_working_memory(state.working_memory),
                internal_context=self._restorable_internal(state),
            )

            # Reinstate the saved current_state AFTER the seeds.
            # set_conversation_state takes _lock then conv_lock (canonical
            # order). It also validates the state against the FSM def,
            # raising FSMError for a corrupted/foreign session.
            self.fsm_manager.set_conversation_state(current_fsm_id, state.current_state)

            # The restored state is the first record of the new log (lineage
            # names the old id and the last event the fold read). A write failure raises
            # here, so the teardown below drops the conversation.
            record(conv_id)
        except BaseException:
            # Never end it here: an end writes an `end` record into the log of an id that can still be resumed, and caches an "ended" snapshot of it.
            try:
                self._abandon_half_restored(conv_id, ended=conversation_id is None)
            except Exception as teardown_error:
                logger.warning(
                    "restore teardown of half-restored conversation "
                    f"'{conv_id}' failed: {teardown_error!s}"
                )
            raise

        return conv_id

    def _abandon_half_restored(self, conv_id: str, *, ended: bool = True) -> None:
        """Drop a half-built conversation: it never ended, so no end is recorded or cached.

        Every frame of the stack of *conv_id* loses its manager instance, gate and turn budget
        through ``FSMManager._cleanup_conversation_resources``; the stack entry, the idle stamp, the inbox, the unused
        temporary definitions and the event log writer go too. Never raises for a missing
        entry. It does not forget the call marks: only ``settle`` makes them, so a caller that
        ran ``settle`` first must forget them itself (``API.detach`` does, with *ended* False:
        its log keeps the lines).
        """
        frame_ids = [f.conversation_id for f in frame_stacks(self).snapshot(conv_id)]
        for frame_id in dict.fromkeys([*reversed(frame_ids), conv_id]):
            self.fsm_manager._cleanup_conversation_resources(frame_id)
        with self._stack_lock:
            self.conversation_stacks.pop(conv_id, None)
            self._last_accessed.pop(conv_id, None)
        drop_inbox(self, conv_id)  # after the stack: a racing notify finds it gone
        self._release_unreferenced_temp_definitions()
        release_event_writer(self, conv_id, ended=ended)

    def _restorable_internal(self, state: SessionProjection) -> dict[str, Any] | None:
        """The internal context entries a restore may seed: only the keys the RUNNING
        definition declares (``declared_internal_keys``); the visit counts are checked again.

        Everything else a log carries is refused, above all an approval-looking key such as
        ``_approval_granted``: a forged log must never hand a restored conversation an
        approval.
        """
        saved = state.completion_context
        if not saved:
            return None
        allowed = declared_internal_keys(self.fsm_definition)
        kept = {name: value for name, value in saved.items() if name in allowed}
        if len(kept) != len(saved):
            logger.warning(
                f"restore: refused {len(saved) - len(kept)} undeclared internal "
                "context entr(ies) of the log"
            )
        if CONTEXT_KEY_VISITS_INTERNAL in kept:
            # a file is not trusted: only counts of states of this definition, as plain ints
            kept[CONTEXT_KEY_VISITS_INTERNAL] = checked_visits(
                kept[CONTEXT_KEY_VISITS_INTERNAL], self.fsm_definition.states
            )
        return kept or None

    @staticmethod
    def _restored_working_memory(wm: dict[str, Any] | None) -> Any:
        """Build the ``WorkingMemory`` a projection carries, or ``None``
        when it carries none (the fresh conversation's value is kept)."""
        if not wm:
            return None
        # One `hidden` for both arms below: a duplicated carry risks fixing one arm only.
        # No `buffers` (key missing or JSON null) means the DEFAULT buffers; an explicit
        # `{}` means zero buffers. Never collapse both into `wm.get("buffers") or {}`.
        buffers_raw = wm.get("buffers")
        # A missing or null `hidden_buffers` passes None (the default hides `metadata`); an explicit list, even empty, is honoured; never collapse them with `or []`.
        hidden_raw = wm.get("hidden_buffers")
        hidden = None if hidden_raw is None else frozenset(hidden_raw)
        if buffers_raw is None:
            return WorkingMemory(hidden_buffers=hidden)
        return WorkingMemory.from_dict(buffers_raw, hidden_buffers=hidden)
