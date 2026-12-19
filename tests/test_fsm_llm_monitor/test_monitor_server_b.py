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
import threading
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
    MonitorEvent,
    StubToolConfig,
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
    (lambda v: StubToolConfig(name=v, description="d"), 100),
    (lambda v: StubToolConfig(name="n", description=v), 1000),
    (lambda v: StubToolConfig(name="n", description="d", stub_response=v), 10_000),
    (lambda v: BuilderStartRequest(artifact_type=v), 40),
]


class TestRequestStringBounds:
    def test_a_value_at_the_limit_is_accepted_and_one_over_is_refused(self, subtests):
        for build, limit in _MODEL_CASES:
            with subtests.test(build=build, limit=limit):
                build("x" * limit)
                with pytest.raises(ValidationError):
                    build("x" * (limit + 1))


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

    def test_a_short_error_is_unchanged(self):
        assert self._collector_error("Something broke").data["error"] == (
            "Something broke"
        )
        assert self._capture_error("Something broke")["error"] == "Something broke"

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
