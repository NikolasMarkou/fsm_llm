"""Session persistence of ``API`` (``SessionsMixin``): ``save_session``, ``load_session`` and
``restore_session`` with the ``WorkingMemory`` rebuild, and the one restore body that
``fork`` and ``resume`` share.

A restore takes no manager lock itself: every seed goes through one manager call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from fsm_llm.constants import CONTEXT_KEY_VISITS_INTERNAL
from fsm_llm.core.definitions import FSMError
from fsm_llm.core.definitions.arrival import checked_visits
from fsm_llm.engine.events import declared_internal_keys
from fsm_llm.engine.session import (
    METADATA_COMPLETION_CONTEXT,
    METADATA_LAST_SEQ,
    METADATA_PROVENANCE,
    SessionState,
)
from fsm_llm.logging import logger
from fsm_llm.memory import WorkingMemory
from fsm_llm.runtime.stores.session import public_context

from .events import record_restored, release_event_writer
from .frame_stacks import frame_stacks
from .notices import drop_inbox
from .surface import _ApiSurface


class SessionsMixin(_ApiSurface):
    """Save, load and restore one ``API``'s conversations through its session store."""

    def save_session(self, conversation_id: str) -> None:
        """Save the state of a conversation to the session store.

        The ROOT frame is saved, not the top of the stack: a restore rebuilds only the root.
        Raises ``FSMError`` if no session store is configured or the save fails.
        """
        if self._session_store is None:
            raise FSMError("No session store configured")

        # Validation and the idle refresh go through the top-of-stack
        # resolver; the state itself is read from the ROOT frame.
        self._get_current_fsm_conversation_id(conversation_id)
        # Save the root frame, not the top of the stack: restore rebuilds only the root, so a saved child state would not exist in it.
        current_fsm_id = frame_stacks(self).root_frame(conversation_id).conversation_id

        # One atomic snapshot read; separate getters let a concurrent turn land between them and persist a torn snapshot.
        snapshot = self.fsm_manager.get_conversation_snapshot(current_fsm_id)

        state = SessionState(
            conversation_id=conversation_id,
            fsm_id=self.fsm_id,
            current_state=snapshot["current_state"],
            context_data=snapshot["context_data"],
            conversation_history=snapshot["conversation_history"],
            # get_stack_depth stays OUTSIDE the atomic snapshot: it is structural, not
            # turn-mutated, and reads under `_stack_lock`; folding it in would close no
            # tear and only pull an unrelated lock into the hold.
            stack_depth=self.get_stack_depth(conversation_id),
            conversation_summary=snapshot["conversation_summary"],
        )

        # The flat context_data does not carry WorkingMemory, so persist it
        # separately. hidden_buffers are carried explicitly so a custom
        # hidden-buffer set survives the round-trip.
        # Persist the provenance digests so a correction still lands after a restart; never re-seed provenance for keys the file never carried.
        if snapshot["provenance"]:
            state.metadata[METADATA_PROVENANCE] = snapshot["provenance"]
        if snapshot["working_memory"] is not None:
            state.working_memory = {
                "buffers": snapshot["working_memory"],
                "hidden_buffers": snapshot["hidden_buffers"],
            }

        # The visit counter is internal, so the flat `context_data` has none: it rides the
        # declared-internal entry of the metadata (`_restorable_internal` re-checks it), only for
        # a conversation that has one. A snapshot without it restarts the counts at a restore.
        if snapshot.get("visits"):
            state.metadata[METADATA_COMPLETION_CONTEXT] = {
                CONTEXT_KEY_VISITS_INTERNAL: snapshot["visits"]
            }

        self._session_store.save(conversation_id, state)

    def load_session(self, session_id: str) -> SessionState | None:
        """Load a saved session state for inspection; ``None`` when there is none.
        ``restore_session()`` restores the conversation. ``FSMError`` with no store."""
        if self._session_store is None:
            raise FSMError("No session store configured")
        return self._session_store.load(session_id)

    def restore_session(self, session_id: str) -> tuple[str, SessionState] | None:
        """Restore a conversation from a saved session.

        Returns ``(conversation_id, session_state)``, or ``None`` when no saved
        session exists. A new conversation is started with the saved context,
        history and state of the root frame; no START_CONVERSATION handler and
        no greeting run. Only public context keys are seeded, plus the internal
        keys the running definition declares. A session saved under another
        ``fsm_id`` is restored with a WARNING.

        The JSON round-trip is lossy for non-JSON-native context values: an
        exact stdlib scalar (datetime/date/time/timedelta/Decimal/UUID) comes
        back as its ``str()``, anything else (set, bytes, Path, Enum, a custom
        object) as the placeholder ``"<redacted:TypeName>"``.

        Raises ``FSMError`` if no session store is configured or restore fails.
        """
        if self._session_store is None:
            raise FSMError("No session store configured")

        state = self._session_store.load(session_id)
        if state is None:
            return None

        # An fsm_id mismatch is a WARNING, not a raise: ids drift across additive schema upgrades and `set_conversation_state` guards a missing state.
        if state.fsm_id != self.fsm_id:
            logger.warning(
                f"restore_session: saved session '{session_id}' was recorded "
                f"under fsm_id='{state.fsm_id}' but this API instance is "
                f"fsm_id='{self.fsm_id}' -- restoring anyway; verify this is "
                "the intended FSM definition."
            )

        conv_id = self._restore_conversation(
            state,
            lambda new_id: record_restored(
                self, new_id, session_id, state.metadata.get(METADATA_LAST_SEQ)
            ),
        )

        return conv_id, state

    def _restore_conversation(
        self,
        state: SessionState,
        record: Callable[[str], None],
        *,
        conversation_id: str | None = None,
    ) -> str:
        """Start a conversation seeded from *state* and return its id: the ONE restore body.

        *record* takes the new id and writes the lineage record inside the teardown guard;
        *conversation_id* keeps an id (``resume``). Any exception after the start ends the
        conversation (END handlers fire on purpose) and re-raises the original; an interrupt
        or a cancel tears it down with no handler.
        """
        # Start conversation with saved context. _suppress_start=True skips
        # the START_CONVERSATION handlers and the Pass-2 greeting so a resume
        # does not re-fire start-of-conversation side effects.
        kept_id: dict[str, Any] = (
            {} if conversation_id is None else {"_conversation_id": conversation_id}
        )
        # What the ended-conversation cache held for a KEPT id (`resume`) before this restore:
        # the teardown below caches the half-built conversation under that id and must not
        # leave it there (a minted id had no entry, so it is dropped).
        prior = (
            None
            if conversation_id is None
            else self._ended_cache_entry(conversation_id)
        )
        # A snapshot is a file: only its public keys seed the context (`public_context`, the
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

        # A failed restore tears the half-registered conversation down and re-raises the original error; END handlers run for an Exception, not for an interrupt or cancel.
        try:
            # All four seeds go through one manager call that takes `_lock` then `conv_lock`; never take either here (lock-order inversion).
            saved_prov = state.metadata.get(METADATA_PROVENANCE)
            self.fsm_manager.seed_restored_conversation(
                current_fsm_id,
                summary=state.conversation_summary or None,
                history=state.conversation_history,
                # re-seed provenance; an old file has no key -> empty map
                provenance=(
                    saved_prov if isinstance(saved_prov, dict) and saved_prov else None
                ),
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
            # here, so the teardown below ends the conversation.
            record(conv_id)
        except BaseException as failure:
            try:
                if isinstance(
                    failure, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)
                ):
                    # An interrupt or cancel tears the half-restored conversation down without END handlers (one would fire on Ctrl-C), reusing the start path's cleanup.
                    self._abandon_half_restored(conv_id)
                else:
                    # Best-effort teardown of the just-created conversation.
                    # end_conversation removes conv_id from conversation_stacks and
                    # ends the FSM instance (fsm_manager.instances). Swallow any teardown
                    # error so it never masks the original failure.
                    try:
                        self.end_conversation(conv_id)
                    except Exception as teardown_error:
                        logger.warning(
                            "restore_session teardown of half-restored conversation "
                            f"'{conv_id}' failed: {teardown_error!s}"
                        )
                    except BaseException:
                        # A second interrupt inside the teardown (an END handler that
                        # raises one) skips the per-frame bookkeeping of
                        # `end_conversation`: finish it without handlers and let the
                        # interrupt propagate.
                        self._abandon_half_restored(conv_id)
                        raise
            finally:
                # Whatever happened above, a second interrupt included, the ended
                # cache is back as it was before this restore.
                with self._stack_lock:
                    if prior is None:
                        self._ended_conversations.pop(conv_id, None)
                    else:
                        self._ended_conversations[conv_id] = prior
            raise

        return conv_id

    def _abandon_half_restored(self, conv_id: str, *, ended: bool = True) -> None:
        """Drop a half-built conversation after an interrupt or a cancel, running no handler.

        Every frame of the stack of *conv_id* loses its manager instance, gate and turn budget
        through ``FSMManager._cleanup_conversation_resources`` (private on purpose: the one
        cleanup that runs no handler); the stack entry, the idle stamp, the inbox, the unused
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

    def _restorable_internal(self, state: SessionState) -> dict[str, Any] | None:
        """The internal context entries a restore may seed: only the keys the RUNNING
        definition declares (``declared_internal_keys``); the visit counts are checked again.

        Everything else a session carries is refused, above all an approval-looking key such
        as ``_approval_granted``: a forged log or snapshot must never hand a restored
        conversation an approval.
        """
        saved = state.metadata.get(METADATA_COMPLETION_CONTEXT)
        if not isinstance(saved, dict) or not saved:
            return None
        allowed = declared_internal_keys(self.fsm_definition)
        kept = {name: value for name, value in saved.items() if name in allowed}
        if len(kept) != len(saved):
            logger.warning(
                f"restore_session: refused {len(saved) - len(kept)} undeclared internal "
                "context entr(ies) of the saved session"
            )
        if CONTEXT_KEY_VISITS_INTERNAL in kept:
            # a file is not trusted: only counts of states of this definition, as plain ints
            kept[CONTEXT_KEY_VISITS_INTERNAL] = checked_visits(
                kept[CONTEXT_KEY_VISITS_INTERNAL], self.fsm_definition.states
            )
        return kept or None

    @staticmethod
    def _restored_working_memory(wm: dict[str, Any] | None) -> Any:
        """Build the ``WorkingMemory`` a saved session carries, or ``None``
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
