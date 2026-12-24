"""Plan 51fde95b step 12.3b: the read-only event log browse (whitelisted fields, no refs, no links)."""

from __future__ import annotations

import shutil
from unittest import mock

from fastapi.testclient import TestClient

from fsm_llm.runtime import EventLog, EventType
from fsm_llm.runtime.privacy import SHAPE_FIELDS
from fsm_llm_monitor import eventlog
from fsm_llm_monitor.server import app, configure
from tests.conftest import symlink_or_skip
from tests.test_fsm_llm_monitor.support import _manager

_ENVELOPE = {"seq", "ts", "type", "frame"}


def _write(root, privacy: str = "values") -> None:
    log = EventLog(root, privacy=privacy)
    log.append(
        "abc",
        "turn/start",
        state="greet",
        has_user_message=True,
        user_message_ref="sha256:aa",
        note="hunter2 free text",
    )
    log.append(
        "abc",
        "llm/request",
        source="s",
        call_type="c",
        stream=False,
        model="m",
        prompt_ref="sha256:bb",
    )
    log.append(
        "abc",
        "llm/response",
        source="s",
        call_type="c",
        stream=False,
        model="m",
        prompt_tokens=3,
        completion_tokens=4,
        total_tokens=7,
        response_ref="sha256:cc",
    )
    log.append("abc", "executor/start", name="h", secret="hunter2")  # neither listed
    log.append(
        "abc",
        "transition",
        from_state="a",
        to_state="b",
        outcome="DETERMINISTIC",
        executed=True,
        priority=1,
        candidates=[{"target": "b", "api_key": "sk-abcdefghijklmnopqrstuvwxyz012345"}],
    )
    log.append("abc", "turn/end", outcome="committed")
    log.append("zzz", "turn/end", outcome="committed")
    log.close()


def _client(tmp_path, *, api_key=None):
    _write(tmp_path)
    _write(tmp_path / "shape", privacy="shape")
    # a log file that is a link to a file outside the root
    outside = tmp_path / "outside.jsonl"
    shutil.copy(tmp_path / "logs" / "abc.jsonl", outside)
    symlink_or_skip(tmp_path / "logs" / "lnk.jsonl", outside)
    (tmp_path / "logs" / "Foreign Name.txt").write_text("x", encoding="utf-8")
    mgr = _manager()
    mgr.attach_event_log(EventLog(tmp_path))
    configure(manager=mgr, api_key=api_key)
    return TestClient(app), mgr


def test_the_list_shows_regular_logs_only_and_none_without_a_log(tmp_path):
    client, mgr = _client(tmp_path)
    listed = client.get("/api/eventlog").json()
    assert listed == {"available": True, "conversations": ["abc", "zzz"]}
    with mock.patch.object(eventlog, "MAX_EVENTLOG_CONVERSATIONS", 1):
        assert client.get("/api/eventlog").json()["conversations"] == ["abc"]
    mgr._event_log = None
    assert client.get("/api/eventlog").json() == {
        "available": False,
        "conversations": [],
    }
    assert client.get("/api/eventlog/abc").status_code == 404


def test_events_are_cut_to_the_whitelist_and_hold_no_reference_or_text(tmp_path):
    client, _ = _client(tmp_path)
    response = client.get("/api/eventlog/abc")
    body = response.json()
    assert [e["type"] for e in body["events"]] == [
        "turn/start",
        "llm/request",
        "llm/response",
        "executor/start",
        "transition",
        "turn/end",
    ]
    for event in body["events"]:
        allowed = SHAPE_FIELDS[EventType.from_string(event["type"])]
        assert set(event) <= _ENVELOPE | allowed
    assert body["events"][0]["state"] == "greet"
    assert body["events"][4]["candidates"] == [{"target": "b"}]
    for hidden in ("hunter2", "sk-abc", "_ref", "sha256"):
        assert hidden not in response.text
    assert body["usage"]["total_tokens"] == 7


def test_a_log_in_memory_has_no_files_to_browse(tmp_path):
    client, mgr = _client(tmp_path)
    memory = EventLog()
    memory.append("abc", "turn/end", outcome="committed")
    mgr.attach_event_log(memory)
    assert mgr.event_log is None
    assert client.get("/api/eventlog").json() == {
        "available": False,
        "conversations": [],
    }
    assert client.get("/api/runs").status_code == 404


# ---- plan 51fde95b step 15, D-056: bounded work per page, a damaged line, no whole-dir scan


def _long_log(root, *, count: int = 12, name: str = "long") -> EventLog:
    log = EventLog(root)
    for _ in range(count):
        log.append(
            name,
            "llm/response",
            source="s",
            call_type="c",
            stream=False,
            model="m",
            prompt_tokens=3,
            completion_tokens=4,
            total_tokens=7,
        )
    log.close()
    return EventLog(root)


def _serve(log: EventLog):
    mgr = _manager()
    mgr.attach_event_log(log)
    configure(manager=mgr)
    eventlog._USAGE_CACHE.clear()
    return TestClient(app)


class TestUsageIsTheWholeLogAndCached:
    def test_the_cache_is_bounded(self, tmp_path, monkeypatch):
        log = _long_log(tmp_path, count=1, name="aa")
        _long_log(tmp_path, count=1, name="bb")
        client = _serve(log)
        monkeypatch.setattr(eventlog, "MAX_EVENTLOG_USAGE_CACHE", 1)
        for name in ("aa", "bb", "aa"):
            assert client.get(f"/api/eventlog/{name}").status_code == 200
        assert len(eventlog._USAGE_CACHE) == 1
