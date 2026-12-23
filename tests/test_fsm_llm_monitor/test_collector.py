from __future__ import annotations

"""Tests for fsm_llm_monitor.collector."""

from typing import Any

from fsm_llm.handlers import HandlerTiming
from fsm_llm_monitor.collector import EventCollector
from fsm_llm_monitor.constants import (
    EVENT_ERROR,
    EVENT_STATE_TRANSITION,
)
from fsm_llm_monitor.definitions import LogRecord, MonitorEvent
from fsm_llm_monitor.instance_manager import (
    register_monitor_handlers,
)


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


class TestHandlerCallbacks:
    def test_error_callback(self):
        collector = EventCollector()
        callbacks = collector.create_handler_callbacks()
        callbacks["ERROR"]({"_conversation_id": "c1", "_error": "Something broke"})
        events = collector.get_events()
        assert len(events) == 1
        assert events[0].level == "ERROR"
        assert "Something broke" in events[0].message


class TestLogSinkNoEventDouble:
    """Verify that the loguru sink only records a LogRecord, not a MonitorEvent."""


class TestMetricsTimestamp:
    """Verify that get_metrics returns UTC-aware timestamps."""


class TestLogSinkTimestamp:
    """Verify that the loguru sink preserves timezone info."""


class TestHandlerCallbackBehavior:
    """Additional handler callback tests for coverage."""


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


class _FakeHandlerSystem:
    def __init__(self) -> None:
        self.handlers: list[Any] = []


class _FakeAPI:
    """Just enough of fsm_llm.API for handler registration."""

    def __init__(self) -> None:
        self.handler_system = _FakeHandlerSystem()

    def register_handler(self, handler: Any) -> None:
        self.handler_system.handlers.append(handler)


def _fire(api: _FakeAPI, timing: HandlerTiming, current: str, target: str | None):
    """Dispatch like the core: should_execute then execute, per handler."""
    ctx = {"_conversation_id": "c1"}
    for h in api.handler_system.handlers:
        if h.should_execute(timing, current, target, ctx, None):
            h.execute(dict(ctx))


class TestTransitionStates:
    def test_states_survive_a_handler_timeout(self):
        """F-HV-01: with ``handler_timeout`` the handler runs in a worker thread;
        the states set by ``should_execute`` must still reach ``execute``."""
        from fsm_llm.handlers import HandlerSystem

        collector = EventCollector()
        api = _FakeAPI()
        api.handler_system = HandlerSystem(handler_timeout=5)
        api.register_handler = api.handler_system.register_handler
        register_monitor_handlers(api, collector)

        api.handler_system.execute_handlers(
            HandlerTiming.PRE_TRANSITION,
            "greet",
            "checkout",
            {"_conversation_id": "c1"},
        )

        transitions = [
            e for e in collector.get_events() if e.event_type == EVENT_STATE_TRANSITION
        ]
        assert [(e.source_state, e.target_state) for e in transitions] == [
            ("greet", "checkout")
        ]
