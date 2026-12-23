"""``LogFeed``: the dashboard's live events, read from an event log by ``seq``.

The monitor hooks no turn. A launched FSM or agent writes an ``EventLog`` the monitor made
for it, an attached ``API`` writes its own, and a feed turns the new lines of that log into
``MonitorEvent`` records each time one of its collectors is read (``EventCollector.pull``).
A feed only reads: the one write is the ``drop`` of an ended tree in a log the monitor owns.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog

from ..collector import EventCollector
from ..constants import (
    EVENT_CONTEXT_UPDATE,
    EVENT_CONVERSATION_END,
    EVENT_CONVERSATION_START,
    EVENT_ERROR,
    EVENT_POST_PROCESSING,
    EVENT_PRE_PROCESSING,
    EVENT_STATE_TRANSITION,
)
from ..definitions import MonitorEvent


@dataclass
class _Tree:
    """What a feed remembers of one conversation tree between two reads: the cursor and,
    per frame (root first), the conversation id, the definition id, the state it is in and
    the last context shown."""

    ids: list[str]
    seq: int = 0
    fsm_ids: list[Any] = field(default_factory=lambda: [None])
    states: list[str] = field(default_factory=lambda: [""])
    contexts: list[dict[str, str]] = field(default_factory=lambda: [{}])
    tool: str = ""  # the last tool name a state extracted
    ended: bool = False


def _when(raw: Mapping[str, Any]) -> datetime:
    """The ``ts`` of a log line as a time, or now when it cannot be read (it orders nothing)."""
    try:
        return datetime.fromisoformat(str(raw.get("ts")))
    except ValueError:
        return datetime.now(UTC)


class LogFeed:
    """Turns the new lines of one ``EventLog`` into events of *collectors*.

    *owned* is a log the monitor made for one instance: every tree of it is read, a tree is
    dropped once its ``end`` record was read, and ``close`` closes the log. Otherwise *roots*
    names the root conversations to follow (the live ones of an attached ``API``); one that
    leaves both the list and the log is reported as ended. *state_roles* (state id to role
    name, read live) puts ``data["role"]`` on the events of a role state, for the frames of
    *fsm_id* only. *capture* (a ``ManagedAgent``) gets the conversation log entries. With
    *skip_history* what the trees hold when the feed is built is read and not reported.
    """

    def __init__(
        self,
        log: EventLog,
        collectors: Sequence[EventCollector],
        *,
        owned: bool = False,
        roots: Callable[[], Iterable[str]] | None = None,
        state_roles: Mapping[str, str] | None = None,
        fsm_id: str | None = None,
        capture: Any = None,
        skip_history: bool = False,
    ) -> None:
        self._log = log
        self._collectors = tuple(collectors)
        self._owned = owned
        self._roots = roots or log.conversation_ids
        self._state_roles = state_roles
        self._fsm_id = fsm_id
        self._capture = capture
        self._trees: dict[str, _Tree] = {}
        self._lock = threading.RLock()
        self._muted = skip_history
        self._closed = False
        self._handlers: dict[str, Callable[[_Tree, Mapping[str, Any], int], None]] = {
            "context/record": self._on_record,
            "stack/push": self._on_push,
            "stack/pop": self._on_pop,
            "turn/start": self._on_turn_start,
            "extraction": self._on_extraction,
            "transition": self._on_transition,
            "turn/end": self._on_turn_end,
        }
        if skip_history:
            self.pump()
            self._muted = False
        for collector in self._collectors:
            collector.add_source(self.pump)

    def pump(self) -> None:
        """Report every line written since the last call. A tree that cannot be read is
        left for the next call with a DEBUG line; never raises."""
        with self._lock:
            if self._closed:
                return
            try:
                live = set(self._roots())
            except Exception as e:
                logger.debug(f"Monitor feed: the conversations cannot be listed: {e}")
                return
            for root in sorted(live | self._trees.keys()):
                tree = self._trees.setdefault(root, _Tree(ids=[root]))
                try:
                    for raw in self._log.read(root, since_seq=tree.seq):
                        tree.seq = raw["seq"]
                        frame = min(int(raw.get("frame") or 0), len(tree.ids) - 1)
                        handler = self._handlers.get(str(raw.get("type")))
                        if handler is not None:
                            handler(tree, raw, max(frame, 0))
                except Exception as e:
                    logger.debug(f"Monitor feed: the log of {root} was not read: {e}")
                    continue
                if not tree.ended and not self._owned and root not in live:
                    # gone from the API with no end record: its own log forgot it
                    self._end_frames(tree, {}, 0)
                if tree.ended:
                    del self._trees[root]
                    if self._owned:
                        self._log.drop(root)

    def close(self) -> None:
        """Report what is left and stop: the collectors no longer read this feed, the
        conversations it still follows stop counting as active, an owned log is closed."""
        self.pump()
        with self._lock:
            self._closed = True
            left = [cid for tree in self._trees.values() for cid in tree.ids]
            self._trees.clear()
        for collector in self._collectors:
            collector.remove_source(self.pump)
            collector.forget_conversations(left)
        if self._owned:
            self._log.close()

    # ------------------------------------------------------------------
    # One method per event type
    # ------------------------------------------------------------------

    def _on_record(self, tree: _Tree, raw: Mapping[str, Any], frame: int) -> None:
        source = raw.get("source")
        if source == "start":
            tree.states[0] = str(raw.get("state") or "")
            self._started(tree, raw, 0)
        elif source == "update_context":
            self._emit(tree, raw, frame, EVENT_CONTEXT_UPDATE, "Context updated")
        elif source == "end":
            self._end_frames(tree, raw, 0)

    def _on_push(self, tree: _Tree, raw: Mapping[str, Any], frame: int) -> None:
        depth, child = raw.get("depth"), raw.get("child_conversation_id")
        if not isinstance(depth, int) or not isinstance(child, str):
            return
        self._end_frames(tree, raw, depth - 1)  # a frame the log never popped
        if len(tree.ids) != depth - 1:
            return
        tree.ids.append(child)
        tree.fsm_ids.append(raw.get("fsm_id"))
        tree.states.append(self._state_of_blob(raw))
        tree.contexts.append({})
        if not raw.get("restored"):
            self._started(tree, raw, depth - 1)

    def _on_pop(self, tree: _Tree, raw: Mapping[str, Any], frame: int) -> None:
        depth = raw.get("depth")
        if isinstance(depth, int) and depth >= 1:
            self._end_frames(tree, raw, depth)

    def _on_turn_start(self, tree: _Tree, raw: Mapping[str, Any], frame: int) -> None:
        tree.states[frame] = str(raw.get("state") or "")
        self._emit(
            tree,
            raw,
            frame,
            EVENT_PRE_PROCESSING,
            "Processing started",
            data=self._role(tree, frame, tree.states[frame]),
        )

    def _on_extraction(self, tree: _Tree, raw: Mapping[str, Any], frame: int) -> None:
        if "tool_name" in (raw.get("keys") or ()):
            tool = self._blob(raw, "delta_ref").get("tool_name")
            if isinstance(tool, str):
                tree.tool = tool
        self._emit(tree, raw, frame, EVENT_CONTEXT_UPDATE, "Context updated")

    def _on_transition(self, tree: _Tree, raw: Mapping[str, Any], frame: int) -> None:
        if not raw.get("executed"):
            return
        source, target = (
            str(raw.get("from_state") or ""),
            str(raw.get("to_state") or ""),
        )
        tree.states[frame] = target
        data = self._role(tree, frame, target)
        # a graph react or reflexion applies every tool in the one state `run_tool`: the
        # timeline learns which from what the step before extracted
        if target == "run_tool" and tree.tool:
            data["tool_name"] = tree.tool
        self._emit(
            tree,
            raw,
            frame,
            EVENT_STATE_TRANSITION,
            f"Transition: {source} -> {target}",
            source_state=source,
            target_state=target,
            data=data,
        )
        if target and target != source:
            self._log_entry(raw, type="transition", source=source, target=target)

    def _on_turn_end(self, tree: _Tree, raw: Mapping[str, Any], frame: int) -> None:
        state, error = tree.states[frame], raw.get("error_type")
        if isinstance(error, str):
            self._emit(
                tree,
                raw,
                frame,
                EVENT_ERROR,
                f"Error: {error}",
                level="ERROR",
                data={"error": error},
            )
            self._log_entry(raw, type="error", state=state, error=error)
            return
        if raw.get("outcome") != "committed":
            return
        self._emit(
            tree,
            raw,
            frame,
            EVENT_POST_PROCESSING,
            "Processing completed",
            data=self._role(tree, frame, state),
        )
        if self._capture is not None and not self._muted:
            shown = self._blob(raw, "state_ref").get("context_data")
            data = EventCollector.snapshot_context(shown) if shown else {}
            tree.contexts[frame] = data
            if data:
                self._log_entry(raw, type="context", state=state, data=data)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _started(self, tree: _Tree, raw: Mapping[str, Any], frame: int) -> None:
        cid, state = tree.ids[frame], tree.states[frame]
        self._emit(
            tree,
            raw,
            frame,
            EVENT_CONVERSATION_START,
            f"Conversation started: {cid}",
            target_state=state or None,
        )
        self._log_entry(raw, type="start", state=state, conversation_id=cid)

    def _end_frames(self, tree: _Tree, raw: Mapping[str, Any], keep: int) -> None:
        """Report the end of every frame from index *keep* up, top first, and forget them."""
        for frame in reversed(range(max(keep, 0), len(tree.ids))):
            state = tree.states[frame]
            self._emit(
                tree,
                raw,
                frame,
                EVENT_CONVERSATION_END,
                f"Conversation ended: {tree.ids[frame]}",
                data={"state": state},
            )
            self._log_entry(raw, type="end", state=state, data=tree.contexts[frame])
        if keep <= 0:
            tree.ended = True
            return
        for held in (tree.ids, tree.fsm_ids, tree.states, tree.contexts):
            del held[keep:]

    def _role(self, tree: _Tree, frame: int, state: str) -> dict[str, Any]:
        """``{"role": NAME}`` when *state* wears a role and the frame runs the feed's own
        definition, else ``{}`` (the key is absent, never ``None``)."""
        if not self._state_roles:
            return {}
        if self._fsm_id is not None and frame and tree.fsm_ids[frame] != self._fsm_id:
            return {}
        role = self._state_roles.get(state)
        return {"role": role} if isinstance(role, str) and role else {}

    def _blob(self, raw: Mapping[str, Any], name: str) -> dict[str, Any]:
        """The JSON object the reference *name* of *raw* points to, ``{}`` when there is
        none (a log without values) or it cannot be read."""
        ref = raw.get(name)
        if not isinstance(ref, str):
            return {}
        try:
            value = self._log.get_json(ref)
        except Exception as e:
            logger.debug(f"Monitor feed: blob {name} not read ({type(e).__name__})")
            return {}
        return value if isinstance(value, dict) else {}

    def _state_of_blob(self, raw: Mapping[str, Any]) -> str:
        state = self._blob(raw, "state_ref").get("current_state")
        return state if isinstance(state, str) else ""

    def _emit(
        self,
        tree: _Tree,
        raw: Mapping[str, Any],
        frame: int,
        event_type: str,
        message: str,
        **fields: Any,
    ) -> None:
        if self._muted:
            return
        event = MonitorEvent(
            event_type=event_type,
            timestamp=_when(raw),
            conversation_id=tree.ids[frame],
            message=message,
            **fields,
        )
        for collector in self._collectors:
            collector.record_event(event.model_copy(deep=True))

    def _log_entry(self, raw: Mapping[str, Any], **entry: Any) -> None:
        """Append one entry to the conversation log of the capture sink, if there is one."""
        sink = self._capture
        if sink is None or self._muted:
            return
        entry["timestamp"] = _when(raw).isoformat()
        with sink._conv_lock:
            sink.conversation_log.append(entry)
