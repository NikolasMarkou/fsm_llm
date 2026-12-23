from __future__ import annotations

"""Tests for fsm_llm_monitor.definitions models."""

from datetime import datetime

import pytest

from fsm_llm_monitor.definitions import (
    ActivityItem,
    ConversationSnapshot,
    FSMSnapshot,
    MetricSnapshot,
    MonitorConfig,
    MonitorEvent,
    StateInfo,
    model_to_dict,
    normalize_message_history,
)


class TestMonitorEvent:
    def test_create_minimal(self):
        event = MonitorEvent(event_type="test")
        assert event.event_type == "test"
        assert event.conversation_id is None
        assert event.data == {}
        assert event.level == "INFO"
        assert isinstance(event.timestamp, datetime)

    def test_create_full(self):
        event = MonitorEvent(
            event_type="state_transition",
            conversation_id="conv-123",
            source_state="start",
            target_state="end",
            data={"key": "value"},
            level="WARNING",
            message="Transition occurred",
        )
        assert event.event_type == "state_transition"
        assert event.conversation_id == "conv-123"
        assert event.source_state == "start"
        assert event.target_state == "end"
        assert event.data == {"key": "value"}


class TestMetricSnapshot:
    def test_defaults(self):
        snap = MetricSnapshot()
        assert snap.active_conversations == 0
        assert snap.total_events == 0
        assert snap.total_errors == 0
        assert snap.total_transitions == 0
        assert snap.events_per_type == {}
        assert snap.states_visited == {}


class TestConversationSnapshot:
    def test_create_minimal(self):
        snap = ConversationSnapshot(conversation_id="conv-1")
        assert snap.conversation_id == "conv-1"
        assert snap.current_state == ""
        assert snap.is_terminal is False
        assert snap.stack_depth == 1

    def test_create_full(self):
        snap = ConversationSnapshot(
            conversation_id="conv-1",
            current_state="greeting",
            state_description="Greet the user",
            is_terminal=False,
            context_data={"name": "Alice"},
            message_history=[{"user": "Hi"}, {"system": "Hello!"}],
            stack_depth=2,
        )
        assert snap.current_state == "greeting"
        assert len(snap.message_history) == 2
        assert snap.stack_depth == 2


class TestFSMSnapshot:
    def test_create_full(self):
        snap = FSMSnapshot(
            name="TestFSM",
            description="A test FSM",
            version="4.1",
            initial_state="start",
            persona="A helpful bot",
            state_count=2,
            states=[
                StateInfo(state_id="start", is_initial=True),
                StateInfo(state_id="end", is_terminal=True),
            ],
        )
        assert snap.name == "TestFSM"
        assert snap.state_count == 2
        assert snap.states[0].is_initial is True


class TestMonitorConfig:
    def test_defaults(self):
        config = MonitorConfig()
        assert config.refresh_interval == 1.0
        assert config.max_events == 1000
        assert config.max_log_lines == 5000
        assert config.log_level == "INFO"
        assert config.show_internal_keys is False
        assert config.auto_scroll_logs is True

    def test_custom_config(self):
        config = MonitorConfig(
            refresh_interval=0.5,
            max_events=500,
            log_level="DEBUG",
            show_internal_keys=True,
        )
        assert config.refresh_interval == 0.5
        assert config.max_events == 500
        assert config.log_level == "DEBUG"
        assert config.show_internal_keys is True


class TestNormalizeMessageHistory:
    def test_fallback_unknown_key(self):
        msgs = [{"assistant": "Hi there"}]
        result = normalize_message_history(msgs)
        assert result == [{"role": "assistant", "content": "Hi there"}]

    def test_empty_list(self):
        assert normalize_message_history([]) == []

    def test_empty_dict(self):
        result = normalize_message_history([{}])
        assert result == []


class TestModelToDict:
    def test_none(self):
        assert model_to_dict(None) is None

    def test_unknown_type(self):
        assert model_to_dict(42) is None
        assert model_to_dict("string") is None


class TestStubToolConfig:
    def test_defaults(self):
        from fsm_llm_monitor.definitions import StubToolConfig

        cfg = StubToolConfig(name="search", description="Search the web")
        assert cfg.stub_response == "Tool executed successfully"


class TestRequestModels:
    """Verify request model defaults and serialization."""


class TestDashboardConfigModels:
    """Tests for custom dashboard configuration models."""


class TestActivityItem:
    """Tests for the ActivityItem model."""

    def test_defaults(self):
        item = ActivityItem(item_id="test", item_type="fsm_conversation")
        assert item.instance_id == ""
        assert item.label == ""
        assert item.status == "active"
        assert item.current_step == ""
        assert item.detail == ""
        assert item.message_count == 0
        assert item.is_terminal is False

    def test_model_dump(self):
        item = ActivityItem(
            item_id="test",
            item_type="agent_task",
            status="failed",
            is_terminal=True,
        )
        d = item.model_dump()
        assert d["item_id"] == "test"
        assert d["item_type"] == "agent_task"
        assert d["status"] == "failed"
        assert d["is_terminal"] is True


class TestMetricSnapshotExtended:
    """Tests for the extended MetricSnapshot fields."""


class TestBuilderStartRequestBounds:
    """BuilderStartRequest field bounds (plan Step 8)."""


class TestConfig:
    def test_invalid_values_rejected(self, subtests):
        for kwargs in [
            {"refresh_interval": 0},
            {"refresh_interval": -1},
            {"refresh_interval": float("nan")},
            {"refresh_interval": float("inf")},
            {"max_events": -5},
            {"max_log_lines": 0},
            {"log_level": "LOUD"},
        ]:
            with subtests.test(kwargs=kwargs):
                with pytest.raises(ValueError):
                    MonitorConfig(**kwargs)

    def test_an_unknown_keyword_raises(self, subtests):
        """A typo of a field is refused, never a silent no-op (step 1, B2)."""
        for kwarg in ["max_instance", "bogus", "Max_Events"]:
            with subtests.test(kwarg=kwarg):
                with pytest.raises(ValueError):
                    MonitorConfig(**{kwarg: 1})
                with pytest.raises(ValueError):
                    MonitorConfig.model_validate({kwarg: 1})
