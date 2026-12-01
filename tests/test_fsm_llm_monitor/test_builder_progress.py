"""Tests for ``GET /api/builder/progress/{session_id}`` (plan 030aea07, step 21).

The route reads the stage holder of a design session while a send or a command runs under the busy
slot, and answers ``null`` when no call runs. It must never wait for the call it describes. The rows
hold it from these sides:

(a) idle, unknown and not-a-design sessions;
(b) a running try, a running edit and a running build each show their stage, the route answers 200
    while the same session answers 409 to a command, and it is ``null`` again when the call ends;
(c) the shape: the vocabulary, no model text, the seconds a number;
(d) planted mutants are run by the step's script against the rows above (findings/live-step21.md).
"""

from __future__ import annotations

import threading
import time
from typing import Any
from unittest import mock

import pytest

from fsm_llm.agents.meta_design.progress import STAGES
from fsm_llm.monitor.server import routes_builder
from tests.test_fsm_llm_meta.test_design_session import _ops, say
from tests.test_fsm_llm_meta.test_meta_fsm import _clean, _hollow

from .test_builder_design import _FakePort, _Rig


@pytest.fixture
def rig(tmp_path, monkeypatch):
    r = _Rig(tmp_path, monkeypatch)
    yield r
    routes_builder._builder_sessions.clear()
    routes_builder._builder_busy.clear()
    routes_builder._builder_starting.clear()


def _get(rig: _Rig, sid: str) -> dict[str, Any]:
    resp = rig.client.get(f"/api/builder/progress/{sid}")
    assert resp.status_code == 200, resp.text
    body: dict[str, Any] = resp.json()
    return body


def _hold(
    rig: _Rig, gate: threading.Event, started: threading.Event, when: Any
) -> None:
    """Make the scripted model block on ``gate`` at each call ``when(request)`` says yes to."""
    real = rig.llm.complete

    def blocking(request: Any) -> Any:
        if when(request):
            started.set()
            gate.wait(10)
        return real(request)

    rig.llm.complete = blocking  # type: ignore[method-assign]


def _is_model_call(request: Any) -> bool:
    return request.call_type != "classification"


class TestIdleAndUnknown:
    def test_an_idle_session_has_no_stage(self, rig):
        sid = rig.built()
        assert _get(rig, sid) == {"session_id": sid, "progress": None}

    def test_an_unknown_session_is_a_404_as_every_builder_route_answers(self, rig):
        rig.built()  # another session exists: an unknown id is still not found
        resp = rig.client.get("/api/builder/progress/builder-nope")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Builder session not found"
        assert rig.command("builder-nope", "show").status_code == 404

    def test_a_session_that_is_not_a_design_session_has_none(self, rig):
        routes_builder._builder_sessions["old"] = (mock.MagicMock(), time.time())
        assert _get(rig, "old") == {"session_id": "old", "progress": None}

    def test_a_deleted_session_is_a_404(self, rig):
        sid = rig.built()
        assert rig.client.delete(f"/api/builder/{sid}").status_code == 200
        assert rig.client.get(f"/api/builder/progress/{sid}").status_code == 404


class TestWhileACallRuns:
    def test_a_running_try_shows_the_run_stage_and_the_route_never_waits(self, rig):
        sid = rig.built()
        gate = threading.Event()
        port = _FakePort(gate)
        rig.session(sid).run_ports["fsm"] = port
        worker = threading.Thread(target=lambda: rig.command(sid, "try"))
        worker.start()
        try:
            assert port.started.wait(10)
            assert rig.command(sid, "show").status_code == 409  # the slot is held
            began = time.monotonic()
            body = _get(rig, sid)  # and the route is not
            assert time.monotonic() - began < 2
            stage = body["progress"]
            assert stage["stage"] == "run" and stage["detail"] == ""
            assert isinstance(stage["seconds"], float) and stage["seconds"] >= 0
        finally:
            gate.set()
            worker.join(10)
        assert _get(rig, sid)["progress"] is None

    def test_a_running_edit_shows_the_edit_stage(self, rig):
        sid = rig.built()
        rig.script(_ops(say("Welcome")))
        gate, started = threading.Event(), threading.Event()
        _hold(rig, gate, started, _is_model_call)
        out: dict[str, Any] = {}
        worker = threading.Thread(
            target=lambda: out.update(
                resp=rig.client.post(
                    "/api/builder/send", json={"session_id": sid, "message": "greet"}
                )
            )
        )
        worker.start()
        try:
            assert started.wait(10)
            assert _get(rig, sid)["progress"]["stage"] == "edit"
        finally:
            gate.set()
            worker.join(10)
        assert out["resp"].status_code == 200
        assert out["resp"].json()["reply_kind"] == "edit"
        assert _get(rig, sid)["progress"] is None

    def test_a_running_build_shows_build_and_then_its_repair_round(self, rig):
        rig.script(_hollow(), _clean())
        sid = rig.start()["session_id"]
        rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "a bot"}
        )
        rig.session(sid)._agent.meta_config.max_repair_rounds = 2
        seen: list[Any] = []
        real = rig.llm.complete

        def watch(request: Any) -> Any:
            if _is_model_call(request):
                seen.append(_get(rig, sid)["progress"])
            return real(request)

        rig.llm.complete = watch  # type: ignore[method-assign]
        done = rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "build it"}
        )
        assert done.status_code == 200 and done.json()["design"]["active"] is True
        assert [(s["stage"], s["detail"]) for s in seen] == [
            ("build", ""),
            ("repair", "round 1 of 2"),
        ]
        assert _get(rig, sid)["progress"] is None

    def test_the_stage_is_read_while_a_collect_turn_runs(self, rig):
        sid = rig.start()["session_id"]
        gate, started = threading.Event(), threading.Event()
        real = rig.llm.generate_response

        def blocking(request: Any) -> Any:
            started.set()
            gate.wait(10)
            return real(request)

        rig.llm.generate_response = blocking  # type: ignore[method-assign]
        worker = threading.Thread(
            target=lambda: rig.client.post(
                "/api/builder/send", json={"session_id": sid, "message": "a bot"}
            )
        )
        worker.start()
        try:
            assert started.wait(10)
            assert _get(rig, sid)["progress"]["stage"] == "collect"
        finally:
            gate.set()
            worker.join(10)
        assert _get(rig, sid)["progress"] is None


class TestTheShape:
    def test_the_stage_is_a_word_of_the_vocabulary_and_the_keys_are_fixed(self, rig):
        sid = rig.built()
        gate = threading.Event()
        port = _FakePort(gate)
        rig.session(sid).run_ports["fsm"] = port
        worker = threading.Thread(target=lambda: rig.command(sid, "try"))
        worker.start()
        try:
            assert port.started.wait(10)
            stage = _get(rig, sid)["progress"]
        finally:
            gate.set()
            worker.join(10)
        assert set(stage) == {"stage", "detail", "seconds", "stage_seconds"}
        assert stage["stage"] in STAGES

    def test_the_stage_of_one_session_is_not_the_stage_of_another(self, rig):
        first, second = rig.built(), rig.built()
        gate = threading.Event()
        port = _FakePort(gate)
        rig.session(first).run_ports["fsm"] = port
        worker = threading.Thread(target=lambda: rig.command(first, "try"))
        worker.start()
        try:
            assert port.started.wait(10)
            assert _get(rig, first)["progress"]["stage"] == "run"
            assert _get(rig, second)["progress"] is None
        finally:
            gate.set()
            worker.join(10)
