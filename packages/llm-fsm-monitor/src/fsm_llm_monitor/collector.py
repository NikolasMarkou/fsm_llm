"""``EventCollector`` (bounded event and log buffers, metrics) and ``redact_context``.

``redact_context`` is the one redaction path for everything the monitor shows.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any

from fsm_llm.constants import (
    MAX_CONTEXT_FILTER_DEPTH,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.context.filtering import (
    filter_context_tree,
    redact_non_json_leaf,
    redacting_json_default,
)
from fsm_llm.logging import logger

from .constants import (
    DEFAULT_MAX_EVENTS,
    DEFAULT_MAX_LOG_LINES,
    EVENT_AGENT_ITERATION,
    EVENT_AGENT_TOOL_CALL,
    EVENT_CONVERSATION_END,
    EVENT_CONVERSATION_START,
    EVENT_ERROR,
    EVENT_STATE_TRANSITION,
    LOG_LEVEL_RANK,
)
from .definitions import LogRecord, MetricSnapshot, MonitorEvent
from .exceptions import MetricCollectionError


class EventCollector:
    """Collects FSM lifecycle events and log records in bounded deques. Thread-safe.

    The events of a conversation come from its event log: a source added with ``add_source``
    is called before every read of the events or the metrics, and records what is new.
    """

    def __init__(
        self,
        max_events: int = DEFAULT_MAX_EVENTS,
        max_log_lines: int = DEFAULT_MAX_LOG_LINES,
    ) -> None:
        self._max_events = max_events
        self._max_log_lines = max_log_lines
        self._events: deque[MonitorEvent] = deque(maxlen=max_events)
        self._logs: deque[LogRecord] = deque(maxlen=max_log_lines)
        self._lock = threading.Lock()
        self._sources: list[Callable[[], None]] = []
        self._listeners: list[Callable[[MonitorEvent], None]] = []
        self._zero_counters()

        # Loguru sink ID for cleanup
        self._log_sink_id: int | None = None

    def _zero_counters(self) -> None:
        """Set every metric counter to nothing seen."""
        self._total_events = 0
        self._total_errors = 0
        self._total_transitions = 0
        self._events_per_type: dict[str, int] = {}
        self._states_visited: dict[str, int] = {}
        self._active_conversations: set[str] = set()
        self._total_logs = 0
        # Agent counters
        self._total_agent_iterations = 0
        self._total_tool_calls = 0

    @staticmethod
    def _slice_after(
        buffer: deque[Any], total: int, cursor: int, limit: int
    ) -> tuple[list[Any], int]:
        """Oldest-first records recorded after ``cursor`` (a total count),
        at most ``limit``, plus the cursor to use next time.

        Records that fell out of the bounded buffer are skipped (the cursor
        jumps over them). A cursor ahead of ``total`` (the collector was
        cleared) restarts from the beginning of the buffer.
        """
        if cursor > total:
            cursor = total - len(buffer)
        available = min(total - cursor, len(buffer))
        if available <= 0:
            return [], total
        first = len(buffer) - available  # index of the oldest unseen record
        take = min(available, max(limit, 0))
        items = [buffer[first + i] for i in range(take)]
        return items, total - available + take

    def add_source(self, pull: Callable[[], None]) -> None:
        """Call *pull* before every read of the events or the metrics."""
        with self._lock:
            self._sources.append(pull)

    def remove_source(self, pull: Callable[[], None]) -> None:
        """Stop calling *pull* (a no-op for one that was never added)."""
        with self._lock:
            if pull in self._sources:
                self._sources.remove(pull)

    def add_listener(self, listener: Callable[[MonitorEvent], None]) -> None:
        """Call *listener* with every event recorded from now on, outside the lock."""
        with self._lock:
            self._listeners.append(listener)

    def remove_listener(self, listener: Callable[[MonitorEvent], None]) -> None:
        """Stop calling *listener* (a no-op for one that was never added)."""
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    # Called with the lock free: a source records its events through `record_event`.
    def pull(self) -> None:
        """Let every source record what its log gained since the last read."""
        with self._lock:
            sources = list(self._sources)
        for source in sources:
            source()

    def events_after(
        self, cursor: int, limit: int = 50
    ) -> tuple[list[MonitorEvent], int]:
        """Events recorded after ``cursor``, OLDEST first, and the next cursor.

        The cursor is taken under the same lock as the slice, so no record is sent
        twice and none of a burst is lost.
        """
        self.pull()
        with self._lock:
            return self._slice_after(self._events, self._total_events, cursor, limit)

    def logs_after(self, cursor: int, limit: int = 50) -> tuple[list[LogRecord], int]:
        """Log records received after ``cursor``, OLDEST first, and the next
        cursor (see :meth:`events_after`)."""
        with self._lock:
            return self._slice_after(self._logs, self._total_logs, cursor, limit)

    def resize(self, max_events: int, max_log_lines: int) -> None:
        """Change the buffer bounds, keeping the newest records."""
        with self._lock:
            if max_events != self._max_events:
                self._events = deque(self._events, maxlen=max_events)
                self._max_events = max_events
            if max_log_lines != self._max_log_lines:
                self._logs = deque(self._logs, maxlen=max_log_lines)
                self._max_log_lines = max_log_lines

    def record_event(self, event: MonitorEvent) -> None:
        """Record a monitor event. Thread-safe."""
        with self._lock:
            self._events.append(event)
            self._total_events += 1
            self._events_per_type[event.event_type] = (
                self._events_per_type.get(event.event_type, 0) + 1
            )

            if event.event_type == EVENT_ERROR:
                self._total_errors += 1

            if event.event_type == EVENT_STATE_TRANSITION:
                self._total_transitions += 1
                if event.target_state:
                    self._states_visited[event.target_state] = (
                        self._states_visited.get(event.target_state, 0) + 1
                    )

            if event.event_type == EVENT_CONVERSATION_START:
                if event.conversation_id:
                    self._active_conversations.add(event.conversation_id)
                if event.target_state:  # the state a conversation starts in is a visit
                    self._states_visited[event.target_state] = (
                        self._states_visited.get(event.target_state, 0) + 1
                    )
            elif event.event_type == EVENT_CONVERSATION_END and event.conversation_id:
                self._active_conversations.discard(event.conversation_id)

            if event.event_type == EVENT_AGENT_ITERATION:
                self._total_agent_iterations += 1
            elif event.event_type == EVENT_AGENT_TOOL_CALL:
                self._total_tool_calls += 1
            listeners = list(self._listeners)
        for listener in listeners:
            listener(event)

    def record_log(self, record: LogRecord) -> None:
        """Record a log entry. Thread-safe."""
        with self._lock:
            self._logs.append(record)
            self._total_logs += 1

    @property
    def total_logs(self) -> int:
        """Total number of log records received (monotonically increasing)."""
        return self._total_logs

    def get_events(self, limit: int = 0) -> list[MonitorEvent]:
        """Get recent events, newest first."""
        self.pull()
        with self._lock:
            events = list(self._events)
        events.reverse()
        if limit > 0:
            return events[:limit]
        return events

    def get_logs(self, limit: int = 0, level: str | None = None) -> list[LogRecord]:
        """Get recent logs, newest first. Optionally filter by minimum level
        (case-insensitive; loguru's TRACE and SUCCESS levels are ranked)."""
        with self._lock:
            logs = list(self._logs)
        logs.reverse()
        min_level = LOG_LEVEL_RANK.get(level.upper()) if level else None
        if min_level is not None:
            logs = [
                r for r in logs if LOG_LEVEL_RANK.get(r.level.upper(), 0) >= min_level
            ]
        if limit > 0:
            return logs[:limit]
        return logs

    def get_metrics(self) -> MetricSnapshot:
        """The current metric snapshot (``MetricCollectionError`` if it cannot be built)."""
        try:
            self.pull()
            with self._lock:
                return MetricSnapshot(
                    timestamp=datetime.now(UTC),
                    active_conversations=len(self._active_conversations),
                    total_events=self._total_events,
                    total_errors=self._total_errors,
                    total_transitions=self._total_transitions,
                    events_per_type=dict(self._events_per_type),
                    states_visited=dict(self._states_visited),
                    total_agent_iterations=self._total_agent_iterations,
                    total_tool_calls=self._total_tool_calls,
                )
        except Exception as e:
            raise MetricCollectionError(f"Failed to collect metrics: {e}") from e

    def clear(self) -> None:
        """Clear all collected data; the totals restart at zero."""
        with self._lock:
            self._events.clear()
            self._logs.clear()
            self._zero_counters()

    def forget_conversations(self, conversation_ids: Iterable[str]) -> None:
        """Stop counting ``conversation_ids`` as active (for a log no longer read: its
        end records will never arrive)."""
        with self._lock:
            self._active_conversations.difference_update(conversation_ids)

    def cleanup(self) -> None:
        """Remove the loguru sink if one was registered."""
        if self._log_sink_id is not None:
            try:
                from loguru import logger as _loguru_logger

                _loguru_logger.remove(self._log_sink_id)
            except Exception as e:
                logger.debug(f"Failed to remove loguru sink {self._log_sink_id}: {e}")
            finally:
                self._log_sink_id = None

    # No __del__: loguru's remove() is unreliable at interpreter shutdown, call cleanup().

    def create_loguru_sink(self) -> Any:
        """Create a loguru sink function that feeds into this collector."""

        def _sink(message: Any) -> None:
            record = message.record
            log_record = LogRecord(
                timestamp=record["time"].astimezone(UTC),
                level=record["level"].name,
                message=str(record["message"]),
                module=record["module"],
                function=str(record["function"]) if record["function"] else "",
                line=record["line"],
                conversation_id=record["extra"].get("conversation_id"),
            )
            self.record_log(log_record)

        return _sink

    # ------------------------------------------------------------------
    # Context-snapshot capture (for agent conversation views)
    # ------------------------------------------------------------------

    # Keys always present but not informative for display
    _CONTEXT_NOISE_KEYS = frozenset({"task", "should_terminate"})
    _CONTEXT_EMPTY_VALUES = frozenset({"", "None", "False", "0", "[]", "{}", "null"})

    @staticmethod
    def snapshot_context(
        ctx: dict[str, Any],
        max_value_len: int = 1500,
    ) -> dict[str, str]:
        """The display-worthy key-value pairs of an FSM context dict, after
        ``redact_context``: no internal-prefixed key, noise key or empty value;
        each value as text, cut at ``max_value_len``.
        """
        ctx = redact_context(ctx)
        out: dict[str, str] = {}
        for k, v in ctx.items():
            # Two layers: `has_internal_prefix` is the security predicate (never a literal prefix check) and `_CONTEXT_NOISE_KEYS` is a separate display-only list, never folded into it.
            if has_internal_prefix(k) or k in EventCollector._CONTEXT_NOISE_KEYS:
                continue
            s = _display_text(v)
            if s in EventCollector._CONTEXT_EMPTY_VALUES:
                continue
            out[k] = s[:max_value_len]
        return out


# ------------------------------------------------------------------
# Module helpers
# ------------------------------------------------------------------


def _drop_for_display(
    drop_internal: bool,
) -> Any:
    def _should_drop(key: Any, value: Any, _full_key: str) -> str | None:
        if isinstance(key, str):
            if drop_internal and has_internal_prefix(key):
                return "internal"
            if is_forbidden_context_entry(key, value):
                return "forbidden"
        return None

    return _should_drop


def redact_context(data: Any, drop_internal: bool = True) -> Any:
    """A copy of ``data`` safe to show on the dashboard.

    Secret-looking entries (``is_forbidden_context_entry``) are dropped at
    every depth, internal-prefix keys too unless ``drop_internal`` is False,
    and non-JSON leaves become ``<redacted:Type>`` (their ``__str__`` is never
    called). Non-dict input is returned leaf-redacted.

    Never filter top-level keys or call ``str(value)`` before it runs.
    """
    if not isinstance(data, dict):
        if isinstance(data, list | tuple):
            return [redact_context(v, drop_internal) for v in data]
        return redact_non_json_leaf(data)
    try:
        return filter_context_tree(
            data,
            MAX_CONTEXT_FILTER_DEPTH,
            _drop_for_display(drop_internal),
            leaf=redact_non_json_leaf,
        )
    except Exception:
        # A pathological cyclic value: fall back to a top-level filter.
        should_drop = _drop_for_display(drop_internal)
        return {
            k: redact_non_json_leaf(v)
            for k, v in data.items()
            if should_drop(k, v, str(k)) is None
        }


def _display_text(value: Any) -> str:
    """Text for an already-redacted value (containers as JSON)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict | list | tuple):
        try:
            return json.dumps(value, default=redacting_json_default)
        except (TypeError, ValueError):
            return f"<redacted:{type(value).__name__}>"
    if isinstance(value, bool | int | float):
        return str(value)
    return redacting_json_default(value)
