"""Plan bae35b90 step 9: monitor server B (audit claims, each a row that fails on the parent).

(a) request strings are bounded (422 over the limit); (b) the error text of a handler record is
capped and a non-str ``_error`` is redacted, never stringified; (c) the event log timeline route
validates ``since_seq`` and ``limit``; (d) ``next_seq`` is set only when an event really follows;
(e) the ``/ws`` tick reads agent progress without copying the conversation log and gathers its
payload off the event loop.

Doubles only: no model, no network.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from fsm_llm.monitor import constants as monitor_constants
from fsm_llm.monitor.collector import EventCollector
from fsm_llm.monitor.definitions import (
    BuilderStartRequest,
    LaunchAgentRequest,
    LaunchFSMRequest,
    LaunchWorkflowRequest,
    MonitorEvent,
    StubToolConfig,
    WorkflowAdvanceRequest,
    WorkflowCancelRequest,
    WorkflowEventRequest,
)
from fsm_llm.monitor.instance_manager.managed import ManagedAgent
from fsm_llm.monitor.server import app, configure
from fsm_llm.runtime import EventLog
from tests.test_fsm_llm_monitor.support import _manager

pytestmark = pytest.mark.usefixtures("reset_app")


# --- (a) request string bounds ------------------------------------------------------------


def _agent(**kw: Any) -> LaunchAgentRequest:
    return LaunchAgentRequest(task="t", **kw)


_MODEL_CASES = [
    # (builder of the request model from one field value, limit)
    (lambda v: LaunchFSMRequest(label=v), 200),
    (lambda v: _agent(label=v), 200),
    (lambda v: LaunchWorkflowRequest(label=v), 200),
    (lambda v: StubToolConfig(name=v, description="d"), 100),
    (lambda v: StubToolConfig(name="n", description=v), 1000),
    (lambda v: StubToolConfig(name="n", description="d", stub_response=v), 10_000),
    (lambda v: WorkflowAdvanceRequest(workflow_instance_id="w", user_input=v), 10_000),
    (lambda v: WorkflowCancelRequest(workflow_instance_id="w", reason=v), 1000),
    (lambda v: WorkflowEventRequest(event_type=v), 200),
    (lambda v: BuilderStartRequest(artifact_type=v), 40),
]


class TestRequestStringBounds:
    def test_a_value_at_the_limit_is_accepted_and_one_over_is_refused(self, subtests):
        for build, limit in _MODEL_CASES:
            with subtests.test(build=build, limit=limit):
                build("x" * limit)
                with pytest.raises(ValidationError):
                    build("x" * (limit + 1))

    @pytest.mark.parametrize(
        "url,body,limit",
        [
            ("/api/fsm/launch", {"preset_id": "p", "label": "{v}"}, 200),
            ("/api/agent/launch", {"task": "t", "label": "{v}"}, 200),
            ("/api/workflow/launch", {"preset_id": "p", "label": "{v}"}, 200),
            (
                "/api/agent/launch",
                {"task": "t", "tools": [{"name": "{v}", "description": "d"}]},
                100,
            ),
            (
                "/api/agent/launch",
                {"task": "t", "tools": [{"name": "n", "description": "{v}"}]},
                1000,
            ),
            (
                "/api/agent/launch",
                {
                    "task": "t",
                    "tools": [
                        {"name": "n", "description": "d", "stub_response": "{v}"}
                    ],
                },
                10_000,
            ),
            (
                "/api/workflow/i1/advance",
                {"workflow_instance_id": "w", "user_input": "{v}"},
                10_000,
            ),
            (
                "/api/workflow/i1/cancel",
                {"workflow_instance_id": "w", "reason": "{v}"},
                1000,
            ),
            ("/api/workflow/i1/event", {"event_type": "{v}"}, 200),
            ("/api/builder/start", {"artifact_type": "{v}"}, 40),
        ],
    )
    def test_the_route_answers_422_for_a_value_over_the_limit(self, url, body, limit):
        configure(manager=_manager())
        client = TestClient(app)
        over = json.loads(json.dumps(body).replace("{v}", "x" * (limit + 1)))
        assert client.post(url, json=over).status_code == 422

    def test_the_label_inputs_of_the_page_carry_the_same_bound(self):
        html = (
            Path(monitor_constants.__file__).parent / "templates" / "index.html"
        ).read_text(encoding="utf-8")
        for input_id in (
            "launch-fsm-label",
            "launch-wf-label",
            "launch-agent-label",
            "builder-agent-label",
        ):
            tag = re.search(rf'<input[^>]*id="{input_id}"[^>]*>', html)
            assert tag is not None, input_id
            assert f'maxlength="{monitor_constants.MAX_LABEL_LENGTH}"' in tag.group(0)

    def test_the_bounds_are_named_constants(self):
        for name in (
            "MAX_LABEL_LENGTH",
            "MAX_STUB_NAME_LENGTH",
            "MAX_STUB_DESCRIPTION_LENGTH",
            "MAX_STUB_RESPONSE_LENGTH",
            "MAX_REASON_LENGTH",
            "MAX_EVENT_TYPE_LENGTH",
            "MAX_ARTIFACT_TYPE_LENGTH",
        ):
            assert isinstance(getattr(monitor_constants, name), int), name


# --- (b) the error text of a handler record -----------------------------------------------


class _Boom:
    """An object whose text would leak: ``str()`` must never be called on it."""

    def __str__(self) -> str:
        raise AssertionError("str() called on a non-str _error")


class _Secret:
    def __str__(self) -> str:
        return "password=hunter2"


class TestErrorTextIsCapped:
    cap = monitor_constants.MAX_EVENT_ERROR_TEXT

    def _collector_error(self, error: Any) -> MonitorEvent:
        collector = EventCollector()
        collector.create_handler_callbacks()["ERROR"](
            {"_conversation_id": "c1", "_error": error}
        )
        (event,) = collector.get_events()
        return event

    def _capture_error(self, error: Any) -> dict[str, Any]:
        sink = mock.Mock(conversation_log=[], _conv_lock=threading.Lock())
        callbacks = EventCollector().create_context_capture_callbacks(sink)
        callbacks["ERROR"]({"_error": error})
        (entry,) = sink.conversation_log
        return entry  # type: ignore[no-any-return]

    def test_a_huge_error_is_capped_in_the_event(self):
        event = self._collector_error("e" * 100_000)
        assert len(event.data["error"]) <= self.cap
        assert len(event.message) <= self.cap + 50

    def test_a_huge_error_is_capped_in_the_capture_entry(self):
        assert len(self._capture_error("e" * 100_000)["error"]) <= self.cap

    def test_control_characters_are_stripped(self):
        event = self._collector_error("a\x1b[31mred\x00b\nc")
        assert "\x1b" not in event.data["error"] and "\x00" not in event.data["error"]

    def test_a_short_error_is_unchanged(self):
        assert self._collector_error("Something broke").data["error"] == (
            "Something broke"
        )
        assert self._capture_error("Something broke")["error"] == "Something broke"

    @pytest.mark.parametrize("error", [_Boom(), _Secret()])
    def test_a_non_str_error_is_redacted_not_stringified(self, error):
        event = self._collector_error(error)
        entry = self._capture_error(error)
        for text in (event.data["error"], event.message, entry["error"]):
            assert "hunter2" not in text
        assert event.data["error"] == f"<redacted:{type(error).__name__}>"
        assert entry["error"] == f"<redacted:{type(error).__name__}>"

    def test_a_missing_error_keeps_the_default_text(self):
        collector = EventCollector()
        collector.create_handler_callbacks()["ERROR"]({"_conversation_id": "c1"})
        assert collector.get_events()[0].data["error"] == "Unknown error"


# --- (c) the timeline route validates its query -------------------------------------------


def _log_with(root, count: int, name: str = "c1") -> EventLog:
    log = EventLog(root)
    for _ in range(count):
        log.append(name, "turn/end", outcome="committed")
    log.close()
    return EventLog(root)


def _serve(log: EventLog) -> TestClient:
    mgr = _manager()
    mgr.attach_event_log(log)
    configure(manager=mgr)
    return TestClient(app)


class TestTimelineQueryValidation:
    def test_out_of_range_values_are_422(self, tmp_path):
        client = _serve(_log_with(tmp_path, 3))
        too_many = monitor_constants.MAX_EVENTLOG_EVENTS + 1
        for params in (
            {"since_seq": -1},
            {"limit": 0},
            {"limit": -5},
            {"limit": too_many},
        ):
            assert client.get("/api/eventlog/c1", params=params).status_code == 422, (
                params
            )

    def test_values_at_the_bounds_and_the_defaults_are_200(self, tmp_path):
        client = _serve(_log_with(tmp_path, 3))
        for params in (
            {},
            {"since_seq": 0},
            {"limit": 1},
            {"limit": monitor_constants.MAX_EVENTLOG_EVENTS},
        ):
            resp = client.get("/api/eventlog/c1", params=params)
            assert resp.status_code == 200, params
        assert len(client.get("/api/eventlog/c1").json()["events"]) == 3


# --- (d) next_seq only when an event follows ----------------------------------------------


class TestNextSeqIsHonest:
    def test_exactly_limit_events_have_no_next_page(self, tmp_path):
        client = _serve(_log_with(tmp_path, 3))
        body = client.get("/api/eventlog/c1", params={"limit": 3}).json()
        assert [e["seq"] for e in body["events"]] == [1, 2, 3]
        assert body["next_seq"] is None

    def test_one_more_than_limit_has_a_next_page_with_the_last_event(self, tmp_path):
        client = _serve(_log_with(tmp_path, 4))
        first = client.get("/api/eventlog/c1", params={"limit": 3}).json()
        assert [e["seq"] for e in first["events"]] == [1, 2, 3]
        assert first["next_seq"] == 3
        rest = client.get(
            "/api/eventlog/c1", params={"since_seq": first["next_seq"], "limit": 3}
        ).json()
        assert [e["seq"] for e in rest["events"]] == [4]
        assert rest["next_seq"] is None

    def test_the_cap_clamp_still_applies(self, tmp_path):
        from fsm_llm.monitor import eventlog

        client = _serve(_log_with(tmp_path, 6))
        with mock.patch.object(eventlog, "MAX_EVENTLOG_EVENTS", 3):
            body = client.get("/api/eventlog/c1", params={"limit": 100}).json()
        assert len(body["events"]) == 3 and body["next_seq"] == 3


# --- (e) the /ws tick ---------------------------------------------------------------------

_PROGRESS_KEYS = (
    "status",
    "current_state",
    "iteration_count",
    "last_tool_call",
    "transition_count",
)


class _GuardedLog(list):
    """A conversation log that only answers ``len`` and indexing: a copy or an iteration raises."""

    def __iter__(self):  # type: ignore[no-untyped-def]
        raise AssertionError("the conversation log was iterated")

    def __reversed__(self):  # type: ignore[no-untyped-def]
        raise AssertionError("the conversation log was iterated")

    def copy(self):  # type: ignore[no-untyped-def]
        raise AssertionError("the conversation log was copied")

    def __getitem__(self, index):  # type: ignore[no-untyped-def]
        if isinstance(index, slice):
            raise AssertionError("the conversation log was sliced")
        return super().__getitem__(index)


def _with_agent(mgr, instance_id: str, *, status: str, log: list | None = None):
    inst = ManagedAgent(instance_id=instance_id, agent_type="react", task="t")
    inst.status = status
    if log is not None:
        inst.conversation_log = log
    collector = EventCollector()
    for target in ("think", "act", "think"):
        collector.record_event(
            MonitorEvent(event_type="state_transition", target_state=target)
        )
    with mgr._lock:
        mgr._instances[instance_id] = inst
        mgr._collectors[instance_id] = collector
    return inst


def _shipped(status: dict[str, Any]) -> dict[str, Any]:
    return {
        **{k: status[k] for k in _PROGRESS_KEYS if k in status},
        "log_entries": len(status["conversation_log"]),
    }


class TestAgentProgress:
    def _entries(self) -> list[dict[str, Any]]:
        return [
            {"type": "start"},
            {"type": "context", "data": {"tool_name": "lookup"}},
            {"type": "context", "data": {}},
        ]

    @pytest.mark.parametrize("status", ["running", "completed", "failed", "cancelled"])
    def test_it_equals_what_the_status_ships(self, status):
        mgr = _manager()
        _with_agent(mgr, "a1", status=status, log=self._entries())
        assert mgr.agent_progress("a1") == _shipped(mgr.get_agent_status("a1"))

    def test_a_running_agent_reports_its_last_tool_and_counts(self):
        mgr = _manager()
        _with_agent(mgr, "a1", status="running", log=self._entries())
        progress = mgr.agent_progress("a1")
        assert progress["last_tool_call"] == "lookup"
        assert progress["iteration_count"] == 2
        assert progress["transition_count"] == 3
        assert progress["log_entries"] == 3

    def test_a_dead_thread_is_reconciled_like_the_status(self):
        mgr = _manager()
        inst = _with_agent(mgr, "a1", status="running", log=self._entries())
        inst.thread = mock.Mock()
        inst.thread.is_alive.return_value = False
        assert mgr.agent_progress("a1")["status"] == "failed"
        assert mgr.get_agent_status("a1")["status"] == "failed"

    def test_the_log_is_not_copied_or_iterated(self):
        mgr = _manager()
        log = _GuardedLog(self._entries())
        _with_agent(mgr, "a1", status="running", log=log)
        progress = mgr.agent_progress("a1")
        assert progress["log_entries"] == 3
        assert progress["last_tool_call"] == "lookup"

    def test_an_unknown_id_is_a_key_error(self):
        with pytest.raises(KeyError):
            _manager().agent_progress("nope")


class TestTickRunsOffTheLoop:
    def _client(self):
        mgr = _manager(refresh_interval=0.5)
        _with_agent(
            mgr,
            "ag1",
            status="running",
            log=[{"type": "start"}, {"type": "context", "data": {}}],
        )
        configure(manager=mgr)
        return TestClient(app), mgr

    def _first_tick(self, client):
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "auth", "api_key": ""}))
            return ws.receive_json()

    def test_the_tick_shape_is_unchanged(self):
        client, _ = self._client()
        data = self._first_tick(client)
        assert data["type"] == "metrics"
        assert {"data", "instances"} <= set(data)
        update = data["agent_updates"]["ag1"]
        assert set(update) == {*_PROGRESS_KEYS, "log_entries"}
        assert update["log_entries"] == 2 and update["status"] == "running"
        assert "conversation_log" not in update

    def _loop_flags(self, names) -> dict[str, bool]:
        client, mgr = self._client()
        on_loop: dict[str, bool] = {}

        def probe(name: str, real):
            def wrapper(*a, **k):
                try:
                    asyncio.get_running_loop()
                    on_loop[name] = True
                except RuntimeError:
                    on_loop[name] = False
                return real(*a, **k)

            return wrapper

        for name in names:
            setattr(mgr, name, probe(name, getattr(mgr, name)))
        self._first_tick(client)
        return on_loop

    def test_the_instance_and_metric_reads_run_off_the_event_loop(self):
        flags = self._loop_flags(("list_instances", "get_metrics"))
        assert flags == {"list_instances": False, "get_metrics": False}

    def test_the_agent_progress_read_runs_off_the_event_loop(self):
        assert self._loop_flags(("agent_progress",)) == {"agent_progress": False}

    def test_a_destroyed_agent_mid_tick_is_skipped(self):
        client, mgr = self._client()

        def gone(_id):
            raise KeyError(_id)

        mgr.agent_progress = gone  # type: ignore[method-assign]
        data = self._first_tick(client)
        assert "agent_updates" not in data
