from __future__ import annotations

"""Tests for fsm_llm_monitor.collector."""

from fsm_llm_monitor.collector import EventCollector
from fsm_llm_monitor.constants import EVENT_ERROR
from fsm_llm_monitor.definitions import LogRecord, MonitorEvent


class TestEventCollector:
    def test_events_limit(self):
        collector = EventCollector()
        for i in range(10):
            collector.record_event(MonitorEvent(event_type="test", message=f"msg-{i}"))
        events = collector.get_events(limit=3)
        assert len(events) == 3

    def test_error_counting(self):
        collector = EventCollector()
        collector.record_event(MonitorEvent(event_type=EVENT_ERROR, message="fail"))
        collector.record_event(MonitorEvent(event_type="test", message="ok"))
        metrics = collector.get_metrics()
        assert metrics.total_errors == 1
        assert metrics.total_events == 2


class TestLogSinkNoEventDouble:
    """Verify that the loguru sink only records a LogRecord, not a MonitorEvent."""


class TestMetricsTimestamp:
    """Verify that get_metrics returns UTC-aware timestamps."""


class TestLogSinkTimestamp:
    """Verify that the loguru sink preserves timezone info."""


class TestLogLevelFiltering:
    """Additional log level filter edge cases."""

    def test_warning_level_includes_error_and_critical(self):
        collector = EventCollector()
        collector.record_log(LogRecord(level="DEBUG", message="d"))
        collector.record_log(LogRecord(level="INFO", message="i"))
        collector.record_log(LogRecord(level="WARNING", message="w"))
        collector.record_log(LogRecord(level="ERROR", message="e"))
        collector.record_log(LogRecord(level="CRITICAL", message="c"))
        logs = collector.get_logs(level="WARNING")
        levels = {r.level for r in logs}
        assert levels == {"WARNING", "ERROR", "CRITICAL"}

    def test_unknown_level_filter_returns_all(self):
        collector = EventCollector()
        collector.record_log(LogRecord(level="DEBUG", message="d"))
        collector.record_log(LogRecord(level="INFO", message="i"))
        logs = collector.get_logs(level="UNKNOWN")
        # Unknown level not in level_order dict, so filter is skipped
        assert len(logs) == 2

    def test_no_level_means_all_like_an_unknown_one(self):
        """The in-process reader keeps ``level=None`` as all; only the REST route
        refuses an unknown level (step 1, G8)."""
        collector = EventCollector()
        collector.record_log(LogRecord(level="TRACE", message="t"))
        collector.record_log(LogRecord(level="ERROR", message="e"))
        assert len(collector.get_logs(level=None)) == 2
        assert len(collector.get_logs()) == 2
        assert len(collector.get_logs(level="INVALID")) == 2

    def test_log_limit(self):
        collector = EventCollector()
        for i in range(10):
            collector.record_log(LogRecord(level="INFO", message=f"msg-{i}"))
        logs = collector.get_logs(limit=3)
        assert len(logs) == 3


class TestCollectorExtendedMetrics:
    """Tests for agent metric counters."""
