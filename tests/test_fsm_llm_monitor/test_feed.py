"""``LogFeed``: the monitor's events are read from the event log, never hooked into a turn.

Every row drives a real ``API`` over a scripted model with an ``EventLog`` in memory and
reads what one collector got. No model, no network, no server.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import LLMResponseError
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm_monitor.collector import EventCollector
from fsm_llm_monitor.instance_manager import LogFeed
from tests.test_fsm_llm.support import calling_api, push_child
from tests.test_fsm_llm_testing.support import _chain, _stuck


def _api(definition: dict[str, Any], log: EventLog | None = None, **kwargs: Any) -> API:
    llm = ScriptedLLM(extraction_data={}, default_response="ok")
    return API.from_definition(
        definition, llm_interface=llm, event_log=log or EventLog(), **kwargs
    )


def _fed(api: API, **options: Any) -> tuple[EventCollector, LogFeed]:
    collector = EventCollector()
    return collector, LogFeed(api.event_log, [collector], **options)


def _types(collector: EventCollector) -> list[str]:
    return [event.event_type for event in reversed(collector.get_events())]


class TestOneConversation:
    def test_a_step_is_reported_in_the_order_it_happened(self):
        api = _api(_chain())
        collector, _ = _fed(api, owned=True)
        conversation_id, _ = api.start_conversation()
        api.advance(conversation_id)

        assert _types(collector) == [
            "conversation_start",
            "pre_processing",
            "state_transition",
            "post_processing",
        ]
        events = list(reversed(collector.get_events()))
        assert {event.conversation_id for event in events} == {conversation_id}
        assert events[0].target_state == "a"
        assert (events[2].source_state, events[2].target_state) == ("a", "b")
        assert events[2].message == "Transition: a -> b"

    def test_a_read_reports_each_line_once(self):
        api = _api(_chain())
        collector, feed = _fed(api, owned=True)
        conversation_id, _ = api.start_conversation()
        api.advance(conversation_id)
        first = len(collector.get_events())
        feed.pump()
        feed.pump()

        assert len(collector.get_events()) == first

    def test_the_metrics_count_the_start_state_and_the_hop(self):
        api = _api(_chain())
        collector, _ = _fed(api, owned=True)
        conversation_id, _ = api.start_conversation()
        api.advance(conversation_id)

        metrics = collector.get_metrics()
        assert metrics.active_conversations == 1
        assert metrics.total_transitions == 1
        assert metrics.states_visited == {"a": 1, "b": 1}

    def test_an_extraction_and_a_host_write_are_context_updates(self):
        llm = ScriptedLLM(extraction_data={"go": True}, default_response="ok")
        api = API.from_definition(_stuck(), llm_interface=llm, event_log=EventLog())
        collector, _ = _fed(api, owned=True)
        conversation_id, _ = api.start_conversation()
        api.converse("now", conversation_id)
        api.update_context(conversation_id, {"note": "x"})

        assert _types(collector).count("context_update") == 2

    def test_the_end_is_reported_and_an_owned_log_forgets_the_conversation(self):
        api = _api(_chain())
        collector, _ = _fed(api, owned=True)
        conversation_id, _ = api.start_conversation()
        api.end_conversation(conversation_id)

        (ended,) = [
            e for e in collector.get_events() if e.event_type == "conversation_end"
        ]
        assert ended.conversation_id == conversation_id
        assert ended.data == {"state": "a"}
        assert collector.get_metrics().active_conversations == 0
        assert api.event_log.conversation_ids() == []

    def test_a_failed_turn_is_an_error_with_the_type_name_and_never_the_text(self):
        class Failing(ScriptedLLM):
            def generate_response(self, request: Any) -> Any:
                if request.user_message:
                    raise LLMResponseError("password=hunter2")
                return super().generate_response(request)

        llm = Failing(extraction_data={}, default_response="ok")
        api = API.from_definition(_stuck(), llm_interface=llm, event_log=EventLog())
        collector, _ = _fed(api, owned=True)
        conversation_id, _ = api.start_conversation()
        with pytest.raises(Exception, match="hunter2"):
            api.converse("x", conversation_id)

        (error,) = [e for e in collector.get_events() if e.event_type == "error"]
        assert error.level == "ERROR"
        assert error.data == {"error": "LLMResponseError"}
        assert "hunter2" not in error.message
        assert collector.get_metrics().total_errors == 1


def _calling_api() -> API:
    llm = ScriptedLLM(extraction_data={}, default_response="ok")
    return calling_api(_chain(), llm=llm, event_log=EventLog())


class TestFrames:
    def test_a_pushed_frame_reports_under_its_own_conversation_id(self):
        api = _calling_api()
        collector, _ = _fed(api, owned=True)
        conversation_id, _ = api.start_conversation()
        push_child(api, conversation_id)
        child_id = api.get_sub_conversation_id(conversation_id)
        api.advance(conversation_id)
        api.advance(conversation_id)  # the child's last step: the call pops it

        events = list(reversed(collector.get_events()))
        starts = [e for e in events if e.event_type == "conversation_start"]
        assert [e.conversation_id for e in starts] == [conversation_id, child_id]
        moved = [e for e in events if e.event_type == "state_transition"]
        assert [e.conversation_id for e in moved] == [
            conversation_id,
            child_id,
            child_id,
        ]
        (ended,) = [e for e in events if e.event_type == "conversation_end"]
        assert (ended.conversation_id, ended.data) == (child_id, {"state": "c"})
        assert collector.get_metrics().active_conversations == 1

    def test_the_end_of_the_root_ends_the_frames_above_it_top_first(self):
        api = _calling_api()
        collector, _ = _fed(api, owned=True)
        conversation_id, _ = api.start_conversation()
        push_child(api, conversation_id)
        child_id = api.get_sub_conversation_id(conversation_id)
        api.end_conversation(conversation_id)

        ended = [
            e.conversation_id
            for e in reversed(collector.get_events())
            if e.event_type == "conversation_end"
        ]
        assert ended == [child_id, conversation_id]


class TestAFollowedApi:
    """An attached ``API``: its live conversations are followed, the past is not replayed."""

    def test_what_happened_before_the_feed_is_not_reported(self):
        api = _api(_chain())
        conversation_id, _ = api.start_conversation()
        collector, _ = _fed(api, roots=api.list_active_conversations, skip_history=True)
        assert collector.get_events() == []

        api.advance(conversation_id)
        assert _types(collector) == [
            "pre_processing",
            "state_transition",
            "post_processing",
        ]

    def test_a_conversation_the_log_forgot_is_reported_as_ended(self):
        llm = ScriptedLLM(extraction_data={}, default_response="ok")
        api = API.from_definition(_chain(), llm_interface=llm)  # its own log in memory
        collector, _ = _fed(api, roots=api.list_active_conversations)
        conversation_id, _ = api.start_conversation()
        assert collector.get_metrics().active_conversations == 1

        api.end_conversation(conversation_id)
        assert _types(collector)[-1] == "conversation_end"
        assert collector.get_metrics().active_conversations == 0

    def test_a_host_log_is_never_dropped(self):
        log = EventLog()
        api = _api(_chain(), log)
        collector, feed = _fed(api, roots=api.list_active_conversations)
        conversation_id, _ = api.start_conversation()
        feed.pump()  # a root is followed from the first read that lists it
        api.end_conversation(conversation_id)

        (ended,) = [
            e for e in collector.get_events() if e.event_type == "conversation_end"
        ]
        assert ended.data == {"state": "a"}  # read from the end record of the log
        assert log.conversation_ids() == [conversation_id]

    def test_close_stops_the_reads_and_forgets_the_live_conversations(self):
        api = _api(_chain())
        collector, feed = _fed(api, roots=api.list_active_conversations)
        conversation_id, _ = api.start_conversation()
        feed.close()
        seen = len(collector.get_events())
        api.advance(conversation_id)

        assert len(collector.get_events()) == seen
        assert collector.get_metrics().active_conversations == 0

    def test_a_log_that_cannot_be_read_reports_nothing_and_never_raises(self):
        api = SimpleNamespace(event_log=object())
        collector = EventCollector()
        LogFeed(api.event_log, [collector], roots=lambda: ["c1"])  # type: ignore[arg-type]

        assert collector.get_events() == []


class TestTheConversationLog:
    def _captured(self) -> tuple[list[dict[str, Any]], str]:
        sink = SimpleNamespace(conversation_log=[], _conv_lock=threading.Lock())
        llm = ScriptedLLM(extraction_data={"go": True}, default_response="ok")
        api = API.from_definition(_stuck(), llm_interface=llm, event_log=EventLog())
        collector, _ = _fed(api, owned=True, capture=sink)
        conversation_id, _ = api.start_conversation()
        api.converse("now", conversation_id)
        api.end_conversation(conversation_id)
        collector.pull()
        return sink.conversation_log, conversation_id

    def test_the_entries_of_a_turn(self):
        entries, conversation_id = self._captured()

        assert [entry["type"] for entry in entries] == [
            "start",
            "transition",
            "context",
            "end",
        ]
        assert entries[0]["conversation_id"] == conversation_id
        assert (entries[1]["source"], entries[1]["target"]) == ("a", "b")
        assert entries[2] == {
            "type": "context",
            "state": "b",
            "data": {"go": "True"},
            "timestamp": entries[2]["timestamp"],
        }
        assert entries[3]["data"] == {"go": "True"}
        assert all(entry["timestamp"] for entry in entries)

    def test_a_secret_looking_value_never_reaches_an_entry(self):
        sink = SimpleNamespace(conversation_log=[], _conv_lock=threading.Lock())
        api = _api(_chain())
        collector, _ = _fed(api, owned=True, capture=sink)
        conversation_id, _ = api.start_conversation({"api_key": "sk-123", "city": "x"})
        api.advance(conversation_id)
        collector.pull()

        (shown,) = [e["data"] for e in sink.conversation_log if e["type"] == "context"]
        assert shown == {"city": "x"}


class TestTheSourcesOfACollector:
    def test_a_source_is_pulled_before_the_events_and_the_metrics_are_read(self):
        collector, calls = EventCollector(), []
        collector.add_source(lambda: calls.append(1))

        collector.get_events()
        collector.events_after(0)
        collector.get_metrics()
        assert len(calls) == 3

    def test_a_removed_source_is_no_longer_pulled(self):
        collector, calls = EventCollector(), []

        def source() -> None:
            calls.append(1)

        collector.add_source(source)
        collector.remove_source(source)
        collector.remove_source(source)  # never added twice: a no-op
        collector.get_events()
        assert calls == []


class TestALaunchedAgent:
    """End to end: the manager launches a react agent over a scripted model and the status,
    the events and the conversation log come from the log the monitor gave the run."""

    def test_the_run_fills_the_events_and_the_conversation_log(self, monkeypatch):
        from fsm_llm_monitor.definitions import StubToolConfig
        from fsm_llm_monitor.instance_manager import agent as agent_mod
        from tests.test_fsm_llm_monitor.support import _WAIT, _manager, _Model

        monkeypatch.setenv("LLM_MODEL", "stub/double")
        model = _Model()
        real = agent_mod.create_agent
        monkeypatch.setattr(
            agent_mod,
            "create_agent",
            lambda pattern, **kw: real(pattern, llm_interface=model, **kw),
        )
        mgr = _manager()
        stub = StubToolConfig(name="lookup", description="A stub.", stub_response="R")
        managed = mgr.launch_agent(agent_type="react", task="t", tools_config=[stub])
        managed.thread.join(_WAIT)
        assert not managed.thread.is_alive()

        status = mgr.get_agent_status(managed.instance_id)
        kinds = [entry["type"] for entry in status["conversation_log"]]
        assert kinds[0] == "start" and kinds[-1] == "end"
        assert {"transition", "context"} <= set(kinds)
        events = mgr.get_instance_collector(managed.instance_id).get_events()
        (ran,) = {
            e.data.get("tool_name")
            for e in events
            if e.event_type == "state_transition" and e.target_state == "run_tool"
        }
        assert ran == "lookup"
        shared = [e.event_type for e in mgr.global_collector.get_events()]
        assert shared.count("state_transition") == sum(
            e.event_type == "state_transition" for e in events
        )
        mgr.close()
