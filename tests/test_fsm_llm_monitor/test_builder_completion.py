"""A completed builder session stays readable until its TTL (plan 276ef57a step 7, D-025).

Before this step ``POST /api/builder/send`` popped the session the moment the build
completed, so ``GET /api/builder/result/{sid}`` answered 404 right after "build it".
Now the session stays (counted against the session cap, swept by the TTL), holds no
builder slot, and is the first thing a start drops at the cap. A message to it is a plain send:
the same busy slot, bound and release as any send.

Interface contract of the double: ``_Agent`` stands in for ``MetaBuilderAgent``; its
``send("build it")`` completes the build and ``get_result()`` returns a real
``MetaBuilderResult``. No model call, no sleep decides an outcome.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import fsm_llm.meta.builder as meta_builder
from fsm_llm.meta import ArtifactType, MetaBuilderResult
from fsm_llm.monitor.server import app, builder_sessions, configure, routes_builder
from tests.test_fsm_llm_monitor.support import _manager

_RESULT = MetaBuilderResult(
    artifact_type=ArtifactType.FSM,
    artifact={"name": "Bot", "initial_state": "a"},
    artifact_json='{"name": "Bot", "initial_state": "a"}',
    is_valid=True,
    validation_errors=[],
    validation_warnings=["state 'a' says nothing"],
    repair_rounds_used=2,
)


class _Agent:
    """``send("build it")`` completes the build; anything else is a normal turn."""

    def __init__(self, config=None):
        self.config = config
        self.done = False
        self.sent: list[str] = []

    def start(self, message):
        return "hello"

    def send(self, message):
        self.sent.append(message)
        if message == "build it":
            self.done = True
            return "Build complete!"
        return "ok"

    def is_complete(self):
        return self.done

    def get_result(self):
        return _RESULT

    def get_internal_state(self):
        return {"phase": "done" if self.done else "collect", "turn_count": 1}


def _reset() -> None:
    builder_sessions._builder_store.sessions.clear()
    builder_sessions._builder_store.busy.clear()
    builder_sessions._builder_store.starting.clear()
    builder_sessions._builder_store._lock = None


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(meta_builder, "MetaBuilderAgent", _Agent)
    configure(manager=_manager())
    _reset()
    yield TestClient(app)
    _reset()


def _built(client) -> str:
    """Start a session and complete its build; the session id."""
    started = client.post("/api/builder/start", json={"model": "m"})
    assert started.status_code == 200
    sid = started.json()["session_id"]
    sent = client.post(
        "/api/builder/send", json={"session_id": sid, "message": "build it"}
    )
    assert sent.status_code == 200 and sent.json()["is_complete"] is True
    return sid


def _seed(sid: str, *, complete: bool, ts: float | None = None) -> _Agent:
    agent = _Agent()
    agent.done = complete
    builder_sessions._builder_store.sessions[sid] = (
        agent,
        time.time() if ts is None else ts,
    )
    return agent


class TestRepairSecondsStayUnderTheRouteBound:
    """Review 7 of iteration 1: the repair loop's seconds bound equalled the 300 s of the
    send route, so a cold model could end in a 504 while the build finished in the worker."""


class TestACompletedSessionStaysReadable:
    def test_an_unknown_id_is_still_404(self, client):
        assert client.get("/api/builder/result/builder-nope").status_code == 404

    def test_a_failed_result_read_keeps_the_shape_and_says_so(self, client):
        sid = _built(client)
        agent = builder_sessions._builder_store.sessions[sid][0]

        def boom():
            raise RuntimeError("secret detail")

        agent.get_result = boom
        body = client.get(f"/api/builder/result/{sid}").json()
        assert body["error"] == "Result extraction failed"
        assert body["runnable"] is False
        assert body["validation_warnings"] == []
        assert body["repair_rounds_used"] == 0
        assert "secret detail" not in str(body)


class _GatedSend(_Agent):
    """A completed build whose ``send`` blocks until ``gate`` is set (a model call in flight)."""

    def __init__(self, fail: bool = False):
        super().__init__()
        self.done, self.fail = True, fail
        self.started, self.gate = threading.Event(), threading.Event()

    def send(self, message):
        self.sent.append(message)
        self.started.set()
        self.gate.wait(10)
        if self.fail:
            raise RuntimeError("provider detail")
        return "late reply"


async def _gated_scenario(agent, *during, timeout=None):
    """Send to a completed session whose send is gated; run ``during`` coroutines while it
    runs, then open the gate. ``(send outcome, what ``during`` saw, busy after)``."""
    from fsm_llm.monitor.definitions import BuilderSendRequest

    builder_sessions._builder_store.sessions["c1"] = (agent, 0.0)
    if timeout is not None:
        routes_builder._BUILDER_OPERATION_TIMEOUT = timeout
    send = asyncio.ensure_future(
        routes_builder.api_builder_send(
            BuilderSendRequest(session_id="c1", message="change")
        )
    )
    while not agent.started.is_set():
        await asyncio.sleep(0.01)
    seen = [await step() for step in during]
    if timeout is None:
        agent.gate.set()
    try:
        outcome = await send
    except HTTPException as e:
        outcome = e
    agent.gate.set()
    for _ in range(300):
        if "c1" not in builder_sessions._builder_store.busy:
            break
        await asyncio.sleep(0.01)
    return outcome, seen, set(builder_sessions._builder_store.busy)


class TestASendToACompletedSession:
    def test_a_failed_send_is_a_generic_500_and_frees_the_slot(self, client):
        outcome, _, after = asyncio.run(_gated_scenario(_GatedSend(fail=True)))
        assert outcome.status_code == 500
        assert outcome.detail == "Internal server error"
        assert "provider detail" not in str(outcome.detail)
        assert after == set() and "c1" in builder_sessions._builder_store.sessions

    def test_a_busy_session_is_refused_as_busy_and_its_agent_is_not_asked(self, client):
        agent = _seed("b", complete=True)

        def never():
            raise AssertionError("is_complete read while a send is in flight")

        agent.is_complete = never  # a worker thread is mutating the agent
        builder_sessions._builder_store.busy.add("b")
        refused = client.post(
            "/api/builder/send", json={"session_id": "b", "message": "again"}
        )
        assert refused.status_code == 409
        assert refused.json() == {
            "detail": "Builder session is processing another message"
        }


class TestTheResultKeepsItsKind:
    def test_a_checked_workflow_artifact_is_runnable_and_an_invalid_one_is_not(
        self, client
    ):
        sid = _built(client)
        agent = builder_sessions._builder_store.sessions[sid][0]
        agent.get_result = lambda: _RESULT.model_copy(
            update={"artifact_type": ArtifactType.WORKFLOW}
        )
        body = client.get(f"/api/builder/result/{sid}").json()
        assert body["artifact_type"] == "workflow"
        assert body["is_valid"] is True and body["runnable"] is True
        agent.get_result = lambda: _RESULT.model_copy(
            update={"artifact_type": ArtifactType.WORKFLOW, "is_valid": False}
        )
        body = client.get(f"/api/builder/result/{sid}").json()
        assert body["is_valid"] is False and body["runnable"] is False

    def test_an_invalid_fsm_is_not_runnable(self, client):
        sid = _built(client)
        agent = builder_sessions._builder_store.sessions[sid][0]
        agent.get_result = lambda: _RESULT.model_copy(
            update={"is_valid": False, "validation_errors": ["no terminal state"]}
        )
        body = client.get(f"/api/builder/result/{sid}").json()
        assert body["runnable"] is False
        assert body["validation_errors"] == ["no terminal state"]


class TestTheTtlSweepsACompletedSession:
    def test_the_clock_starts_at_the_completing_send(self, client):
        sid = _built(client)
        stamp = builder_sessions._builder_store.sessions[sid][1]
        assert abs(time.time() - stamp) < 60  # refreshed when the send released


_SLOW_SECONDS = 0.4  # longer than the 0.05 s timeouts below; the worker then ends


class _SlowAgent(_Agent):
    """A worker that outlives the route timeout by a bounded, short time (the loop of
    a ``TestClient`` request joins its worker threads when it closes)."""

    def send(self, message):
        threading.Event().wait(_SLOW_SECONDS)
        return "late"
