"""``API.fork`` and ``API.resume`` (``ForkMixin``): a new conversation tree from the state of an
old one at the end of its Nth turn, and the SAME tree continued after a crash or a close, both
read from the event log.

The log is the only source; nothing is read from a live conversation. ``fork`` takes no
conversation gate and no writer lock and never writes the source log. ``resume`` takes the
writer lock FIRST and writes the log it continues. Both rebuild the stack through the ONE
restore body (``SessionsMixin._restore_conversation``): ``resume`` is not a second restore
path. A frame above the root is untrusted data, checked before anything is started.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

from fsm_llm.constants import (
    CONTEXT_KEY_VISITS_INTERNAL,
    CONTEXT_KEY_WAIT_ARRIVALS,
    DEFAULT_COMPLETION_MESSAGES_KEY,
)
from fsm_llm.core.definitions import FSMDefinition, FSMError
from fsm_llm.core.definitions.arrival import checked_visits
from fsm_llm.core.redaction import REDACTED
from fsm_llm.engine.events import declared_internal_keys
from fsm_llm.engine.session import SessionState, session_state_from_projection
from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog, EventType, LogCorruptError
from fsm_llm.runtime.stores import FrameProjection, fold_stack, turn_cut
from fsm_llm.runtime.stores.session import public_context

from .budget import budget_kwargs
from .eval_run import restore_scope
from .events import event_scope, record_forked, record_restored_frame, record_resumed
from .frame_stacks import frame_stacks
from .helpers import (
    _require_classifier_interface,
    _require_roles,
    _require_target_resolver,
)
from .ledger import register_pending_push, release_pending_push
from .notices import rebuilt_inbox, restore_inbox
from .role_frames import restore_ambient
from .stack import FSMStackFrame
from .surface import _ApiSurface
from .team_memory import copy_team_memory


@dataclass(frozen=True)
class _Prepared:
    """A frame of the log made ready to rebuild: its definition loaded and checked, and only the
    entries the trust rule lets through."""

    frame: FrameProjection
    definition: FSMDefinition
    fsm_id: str
    internal: dict[str, Any]
    return_context: dict[str, Any]


def _frame_internal(
    definition: FSMDefinition, carried: Mapping[str, Any]
) -> dict[str, Any]:
    """The internal context entries a rebuilt frame above the root may be seeded with."""
    # A definition from the log is untrusted: restore only the default transcript key when declared, never `declared_internal_keys` (a forged definition could admit a grant).
    declared = declared_internal_keys(definition)
    internal: dict[str, Any] = {}
    key = DEFAULT_COMPLETION_MESSAGES_KEY
    if key in declared and key in carried:
        internal[key] = carried[key]
    # The visit counter is a framework key, not a name the definition chooses, so it is no
    # forgery path: it is restored through its shape rule (counts of this definition's states).
    if (
        CONTEXT_KEY_VISITS_INTERNAL in declared
        and CONTEXT_KEY_VISITS_INTERNAL in carried
    ):
        counts = checked_visits(carried[CONTEXT_KEY_VISITS_INTERNAL], definition.states)
        if counts:
            internal[CONTEXT_KEY_VISITS_INTERNAL] = counts
    # The arrivals of a several-notice wait, likewise a framework key: only for a state of this
    # definition, and read back as evidence (`notices._Arrivals.of` drops any other entry).
    key = CONTEXT_KEY_WAIT_ARRIVALS
    kept = carried.get(key) if key in declared else None
    if (
        isinstance(kept, dict)
        and isinstance(kept.get("entries"), list)
        and isinstance(kept.get("state"), str)
        and kept["state"] in definition.states
    ):
        internal[key] = {"state": kept["state"], "entries": kept["entries"]}
    return internal


def _prepare(api: _ApiSurface, log: EventLog, frame: FrameProjection) -> _Prepared:
    """Load and check the definition of *frame* BEFORE anything is started.

    ``LogCorruptError`` for a definition that is not loadable or whose ``fsm_id`` is not the
    one logged; a missing executor, resolver or role raises as itself.
    """
    where = f"the frame of child '{frame.child_conversation_id}'"
    try:
        definition, fsm_id = api.process_fsm_definition(
            log.get_json(frame.definition_ref)
        )
    except ValueError:  # the loader's own message echoes the blob: say what failed only
        raise LogCorruptError(
            f"{where} has a definition that is not a loadable FSM"
        ) from None
    if fsm_id != frame.fsm_id:
        raise LogCorruptError(
            f"{where} has a definition whose id is not the recorded one (the log or its "
            "blob was altered)"
        )
    try:
        _require_classifier_interface(definition, api.llm_interface)
    except ValueError:  # a log fact: say so, echo nothing of the definition
        raise LogCorruptError(
            f"{where} classifies through an interface this API does not have"
        ) from None
    # a configuration fact, not a log fact: raised as itself, not as `LogCorruptError`
    _require_target_resolver(definition, api._targets)
    _require_roles(definition, api._roles, api._targets)
    kept = {k: v for k, v in frame.return_context.items() if v != REDACTED}
    if len(kept) != len(frame.return_context):
        logger.warning(
            f"fork: dropped {len(frame.return_context) - len(kept)} redacted entr(ies) "
            f"of the return context of {where}: a placeholder must not merge into the parent"
        )
    return _Prepared(
        frame=frame,
        definition=definition,
        fsm_id=fsm_id,
        internal=_frame_internal(definition, frame.state.completion_context),
        return_context=kept,
    )


def _no_log(log: EventLog, conversation_id: str) -> str:
    """The message for an id *log* holds nothing of; a log in memory names the argument
    that keeps a conversation past its end and past the process."""
    message = f"no event log for conversation '{conversation_id}'"
    if log.root is None:
        message += (
            ": this log is in memory and holds no ended conversation and none of "
            "another process; build the API with event_log=<directory>"
        )
    return message


class ForkMixin(_ApiSurface):
    """``fork``, ``resume`` and the read-only ``event_log`` of one ``API``."""

    @property
    def event_log(self) -> EventLog:
        """The event log this ``API`` writes: the host's, or its own (in memory unless a
        directory was given). Read-only: a consumer reads a conversation's log through it,
        never a second one."""
        return self._event_log

    def event_scope(self, conversation_id: str) -> AbstractContextManager[Any]:
        """Bind the event log scope of *conversation_id* (its top frame) for work outside a turn."""
        return event_scope(self, conversation_id)

    def fork(self, conversation_id: str, *, at_turn: int) -> tuple[str, SessionState]:
        """Start a NEW conversation from *conversation_id* as it stood at the end of turn *at_turn*.

        Returns ``(new_conversation_id, state)``: a minted id and the folded root. The new
        conversation has the state, history and summary of the root and the whole stack the
        source had at the cut. The source (a root id) may be live: only committed lines are
        read and its log is never written. Notices are not carried.

        *at_turn* counts the ``turn/end`` events of every frame in log order: one ``converse``
        or ``advance`` call is one turn, a rolled-back turn counts, the greeting is not a turn.
        ``0`` is the state before the first turn.

        Raises:
            FSMError: no log for the id, no state at that point, or a turn before the
                latest finished one on a log that keeps no history (the API's own log in
                memory: pass ``event_log=EventLog()`` or a directory to keep it).
            ValueError: *at_turn* is not an int of 0 or more, is past the last finished turn
                or names a turn that has not finished.
            LogCorruptError: a damaged log, or a frame whose definition the log cannot give
                back (missing, altered, not loadable, or not the ``fsm_id`` logged).

        A failure after the first conversation started ends everything built.
        """
        log = self._event_log
        # Each read is its own generator over its own descriptor, closed when it is dropped.
        if next(log.read(conversation_id), None) is None:
            raise FSMError(_no_log(log, conversation_id))
        cut = turn_cut(log.read(conversation_id), at_turn)
        # A log that keeps no history holds the blobs of the latest finished turn only: refuse an earlier cut by name, never fold it onto a blob that is gone.
        later = log.query(conversation_id, types=[EventType.TURN_END], since_seq=cut)
        if not log.keeps_history and next(later, None) is not None:
            raise FSMError(
                f"fork of turn {at_turn} of conversation '{conversation_id}': the event "
                "log this API built for itself keeps only the latest finished turn; to "
                "fork an earlier one give the API a log that keeps history "
                "(event_log=EventLog() or event_log=<directory>)"
            )
        projection = fold_stack(log.query(conversation_id, until_seq=cut), log.get_json)
        if projection is None:
            raise FSMError(
                f"conversation '{conversation_id}' has no recorded state at turn {at_turn}"
            )
        prepared = [_prepare(self, log, frame) for frame in projection.frames]
        state = session_state_from_projection(
            projection.root, stack_depth=projection.depth
        )
        if state.fsm_id != self.fsm_id:
            logger.warning(
                f"fork: '{conversation_id}' was recorded under fsm_id='{state.fsm_id}' but "
                f"this API instance is fsm_id='{self.fsm_id}': forking anyway"
            )
        lineage = {"conversation_id": conversation_id, "seq": cut, "turn": at_turn}

        def record(new_id: str) -> None:
            record_forked(self, new_id, lineage)
            for frame in prepared:
                self._add_restored_frame(new_id, frame)

        new_id = self._restore_conversation(state, record)
        copy_team_memory(log, conversation_id, new_id)
        return new_id, state

    def resume(self, conversation_id: str) -> tuple[str, SessionState]:
        """Continue *conversation_id* on its own log after a crash, a close or a detach.

        Returns ``(conversation_id, state)``: the same id on the same log, and the folded
        root. The whole stack is rebuilt and every frame keeps its id. A turn that was open
        contributes its pre-turn state. Each tool call the log could not resolve is written
        once as ``unknown``, listed once in ``state.metadata["unknown_tool_calls"]`` and never
        re-run. Notices sent and not delivered go back to the inbox. A spent budget is not
        persisted: a rebuilt frame keeps the limits its push logged with a FRESH count.

        Raises:
            FSMError: no log for the id (no file is created; a log in memory holds only
                what this process wrote and did not end), no state in it, or the id is live
                here.
            LogLockedError: another writer holds the log.
            LogCorruptError: a damaged log or a frame the log cannot give back.

        A failure after the lock releases the writer and ends what was built.
        """
        log = self._event_log
        if frame_stacks(self).holds(conversation_id):
            raise FSMError(f"conversation '{conversation_id}' is live in this API")
        try:
            log.open_existing(conversation_id)  # the lock comes BEFORE any read
        except FileNotFoundError:
            raise FSMError(_no_log(log, conversation_id)) from None
        resumed = False
        try:
            projection = fold_stack(log.read(conversation_id), log.get_json)
            if projection is None:
                raise FSMError(
                    f"conversation '{conversation_id}' has no recorded state"
                )
            prepared = [_prepare(self, log, frame) for frame in projection.frames]
            inbox = rebuilt_inbox(log, conversation_id)  # before anything is built
            state = session_state_from_projection(
                projection.root, stack_depth=projection.depth
            )
            if state.fsm_id != self.fsm_id:
                logger.warning(
                    f"resume: '{conversation_id}' was recorded under fsm_id='{state.fsm_id}' "
                    f"but this API instance is fsm_id='{self.fsm_id}': resuming anyway"
                )
            lineage = {"seq": projection.root.last_seq}
            unknown = projection.root.unknown_tool_calls

            def record(root_id: str) -> None:
                for frame in prepared:
                    self._add_restored_frame(root_id, frame, keep_id=True)
                top, depth = frame_stacks(self).top_and_depth(root_id)
                record_resumed(
                    self, root_id, top.conversation_id, depth - 1, lineage, unknown
                )
                restore_inbox(self, root_id, inbox)

            self._restore_conversation(state, record, conversation_id=conversation_id)
            resumed = True
        finally:
            # a no-op when the restore teardown already ended the conversation and freed it
            if not resumed:
                log.release(conversation_id)
        with self._stack_lock:
            self._ended_conversations.pop(conversation_id, None)
        return conversation_id, state

    def _add_restored_frame(
        self, root_id: str, prepared: _Prepared, *, keep_id: bool = False
    ) -> None:
        """Rebuild one frame on top of the stack of *root_id*, exactly as ``push_fsm`` adds one.

        *keep_id* (``resume``) starts the frame under the id the log gave it and writes no push
        record; ``fork`` mints an id and records a ``restored`` push. The frame is appended and
        its in-flight id released in ONE ``_stack_lock`` hold, never held across a manager
        call. A failure after the append is the caller's: ending the root ends every frame.
        """
        state, fsm_id = prepared.frame.state, prepared.fsm_id
        manager = self.fsm_manager
        # the frame's own logged limits, a FRESH count; the API default only fills a missing one
        budget = budget_kwargs(
            self, prepared.frame.max_steps, prepared.frame.max_seconds
        )
        child_id: str | None = None
        pending: str | None = None  # the id THIS call counted in flight
        interrupted = False
        try:
            with self._stack_lock:
                register_pending_push(self, fsm_id, prepared.definition)
                pending = fsm_id
            kept: dict[str, Any] = (
                {"conversation_id": prepared.frame.child_conversation_id}
                if keep_id
                else {}
            )
            child_id, _ = manager.start_conversation(
                fsm_id,
                initial_context=public_context(state.context_data),
                suppress_start=True,
                nested=True,
                **kept,
                **budget,
            )
            manager.seed_restored_conversation(
                child_id,
                summary=state.conversation_summary or None,
                history=state.conversation_history,
                provenance=state.provenance or None,
                working_memory=self._restored_working_memory(state.working_memory),
                internal_context=prepared.internal or None,
            )
            manager.set_conversation_state(child_id, state.current_state)
            with self._stack_lock:
                if root_id not in self.conversation_stacks:
                    raise FSMError(f"Conversation not found: {root_id}")
                stack = self.conversation_stacks[root_id]
                stack.append(
                    FSMStackFrame(
                        fsm_definition=prepared.definition,
                        conversation_id=child_id,
                        return_context=prepared.return_context,
                        shared_context_keys=prepared.frame.shared_context_keys,
                        preserve_history=prepared.frame.preserve_history,
                        fsm_id=fsm_id,
                    )
                )
                release_pending_push(self, fsm_id)
                pending = None
                depth = len(stack)
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            interrupted = True
            raise
        finally:
            if pending is not None:
                # An interrupt or cancel cleans the half-built child without END handlers; an ordinary Exception still ends it through `end_conversation`.
                self._rollback_push(pending, child_id, run_end_handlers=not interrupted)
        # the ambient role is derived AGAIN from the call state below the frame, never read from
        # the log (a frame is never rebuilt wider than the role that pushed it), and the bound of
        # an evaluated graph the same way, from the value below the frame
        restore_ambient(self, root_id, child_id)
        restore_scope(self, root_id, child_id)
        if keep_id:
            return
        record_restored_frame(
            self,
            root_id,
            child_id,
            fsm_id,
            prepared.definition,
            depth,
            return_context=prepared.return_context,
            shared_context_keys=prepared.frame.shared_context_keys,
            preserve_history=prepared.frame.preserve_history,
            limits=budget,
        )
