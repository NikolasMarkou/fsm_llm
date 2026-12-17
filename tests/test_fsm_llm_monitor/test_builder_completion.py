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
from fsm_llm.monitor.server.support import LLM_TIMEOUT_DETAIL, timeout_detail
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

    def test_the_agent_gets_a_repair_bound_below_the_route_bound(self, client):
        sid = client.post("/api/builder/start", json={"model": "m"}).json()[
            "session_id"
        ]
        agent, _ = builder_sessions._builder_store.sessions[sid]
        assert agent.config.max_repair_seconds == 240.0
        assert (
            agent.config.max_repair_seconds < routes_builder._BUILDER_OPERATION_TIMEOUT
        )

    def test_the_bound_follows_the_route_bound_and_has_a_floor(
        self, client, monkeypatch
    ):
        monkeypatch.setattr(routes_builder, "_BUILDER_OPERATION_TIMEOUT", 500.0)
        sid = client.post("/api/builder/start", json={"model": "m"}).json()[
            "session_id"
        ]
        assert (
            builder_sessions._builder_store.sessions[sid][0].config.max_repair_seconds
            == 440.0
        )
        monkeypatch.setattr(routes_builder, "_BUILDER_OPERATION_TIMEOUT", 70.0)
        sid = client.post("/api/builder/start", json={"model": "m"}).json()[
            "session_id"
        ]
        assert (
            builder_sessions._builder_store.sessions[sid][0].config.max_repair_seconds
            == 30.0
        )


class TestACompletedSessionStaysReadable:
    def test_the_result_is_readable_right_after_the_build(self, client):
        sid = _built(client)
        assert sid in builder_sessions._builder_store.sessions
        got = client.get(f"/api/builder/result/{sid}")
        assert got.status_code == 200
        body = got.json()
        assert body["is_complete"] is True and body["busy"] is False
        assert body["artifact"] == {"name": "Bot", "initial_state": "a"}
        assert body["artifact_type"] == "fsm"
        assert body["is_valid"] is True and body["runnable"] is True
        assert body["validation_errors"] == []
        assert body["validation_warnings"] == ["state 'a' says nothing"]
        assert body["repair_rounds_used"] == 2

    def test_a_second_and_third_read_still_work(self, client):
        sid = _built(client)
        reads = [client.get(f"/api/builder/result/{sid}") for _ in range(3)]
        assert [r.status_code for r in reads] == [200, 200, 200]
        assert reads[1].json() == reads[2].json() == reads[0].json()
        assert reads[0].json()["artifact"]["name"] == "Bot"

    def test_the_completing_send_carries_the_same_result_fields(self, client):
        started = client.post("/api/builder/start", json={"model": "m"}).json()
        sent = client.post(
            "/api/builder/send",
            json={"session_id": started["session_id"], "message": "build it"},
        ).json()
        for key in ("artifact", "validation_warnings", "repair_rounds_used"):
            assert sent[key] == _RESULT.model_dump()[key]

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

    def test_a_delete_still_removes_a_completed_session(self, client):
        sid = _built(client)
        assert client.delete(f"/api/builder/{sid}").json() == {"deleted": True}
        assert client.get(f"/api/builder/result/{sid}").status_code == 404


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
    def test_it_is_a_send_and_carries_the_result_fields(self, client):
        sid = _built(client)
        agent = builder_sessions._builder_store.sessions[sid][0]
        again = client.post(
            "/api/builder/send", json={"session_id": sid, "message": "more"}
        )
        assert again.status_code == 200
        body = again.json()
        assert body["response"] == "ok" and body["is_complete"] is True
        assert body["artifact"] == _RESULT.model_dump()["artifact"]
        assert agent.sent == ["build it", "more"]

    def test_the_send_leaves_no_slot_and_the_result_readable(self, client):
        sid = _built(client)
        client.post("/api/builder/send", json={"session_id": sid, "message": "x"})
        assert builder_sessions._builder_store.busy == set()
        assert client.get(f"/api/builder/result/{sid}").json()["is_complete"] is True

    def test_the_slot_is_held_while_it_runs_a_second_send_is_409_and_nothing_evicts_it(
        self, client
    ):
        from fsm_llm.monitor.definitions import BuilderSendRequest

        agent = _GatedSend()

        async def second():
            with pytest.raises(HTTPException) as refused:
                await routes_builder.api_builder_send(
                    BuilderSendRequest(session_id="c1", message="again")
                )
            return refused.value.status_code, refused.value.detail

        async def read():
            return await routes_builder.api_builder_result("c1")

        async def evict():
            async with builder_sessions._builder_store.lock():
                builder_sessions._builder_store.evict_completed(5)
            return "c1" in builder_sessions._builder_store.sessions

        async def busy():
            return set(builder_sessions._builder_store.busy)

        outcome, seen, after = asyncio.run(
            _gated_scenario(agent, busy, second, read, evict)
        )
        assert seen[0] == {"c1"}
        assert seen[1] == (409, "Builder session is processing another message")
        assert seen[2] == {"session_id": "c1", "busy": True}
        assert seen[3] is True
        assert outcome["response"] == "late reply" and after == set()
        assert agent.sent == ["change"]  # the refused send never reached the agent
        assert (
            builder_sessions._builder_store.sessions["c1"][1] > 0.0
        )  # the release refreshed it

    def test_a_send_that_outlives_the_route_bound_keeps_the_slot_until_it_ends(
        self, client, monkeypatch
    ):
        monkeypatch.setattr(routes_builder, "_BUILDER_OPERATION_TIMEOUT", 300.0)
        agent = _GatedSend()

        async def held():
            return set(builder_sessions._builder_store.busy)

        outcome, seen, after = asyncio.run(_gated_scenario(agent, held, timeout=0.05))
        assert outcome.status_code == 504
        assert outcome.detail == timeout_detail(0.05, "Builder operation")
        assert (
            seen == [{"c1"}] and after == set()
        )  # released only when the thread ended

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

    def test_an_unfinished_session_still_takes_a_message(self, client):
        sid = client.post("/api/builder/start", json={"model": "m"}).json()[
            "session_id"
        ]
        reply = client.post(
            "/api/builder/send", json={"session_id": sid, "message": "hi"}
        )
        assert reply.status_code == 200 and reply.json()["is_complete"] is False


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


class TestACompletedSessionHoldsNoSlot:
    def test_it_is_neither_busy_nor_starting_after_the_build(self, client):
        _built(client)
        assert builder_sessions._builder_store.busy == set()
        assert builder_sessions._builder_store.starting == set()

    def test_it_does_not_count_against_the_abandoned_bound(self, client, monkeypatch):
        monkeypatch.setattr(routes_builder, "MAX_ABANDONED_BUILDERS", 1)
        _built(client)
        _built(client)  # the second start runs with a completed session in the table
        assert len(builder_sessions._builder_store.sessions) == 2

    def test_it_counts_against_the_session_cap_below_the_cap(self, client, monkeypatch):
        monkeypatch.setattr(routes_builder, "MAX_BUILDER_SESSIONS", 3)
        _built(client)
        _built(client)
        assert (
            len(builder_sessions._builder_store.sessions) == 2
        )  # kept, not dropped early


class TestTheCapDropsCompletedSessionsFirst:
    def test_a_start_at_the_cap_drops_the_oldest_completed_one(
        self, client, monkeypatch
    ):
        monkeypatch.setattr(routes_builder, "MAX_BUILDER_SESSIONS", 3)
        now = time.time()
        _seed("old-done", complete=True, ts=now - 30)
        _seed("new-done", complete=True, ts=now - 10)
        _seed("running", complete=False, ts=now - 500)  # the oldest of all
        started = client.post("/api/builder/start", json={"model": "m"})
        assert started.status_code == 200
        assert "old-done" not in builder_sessions._builder_store.sessions
        assert {"new-done", "running"} <= set(builder_sessions._builder_store.sessions)
        assert client.get("/api/builder/result/old-done").status_code == 404

    def test_a_running_session_is_never_dropped_for_a_start(self, client, monkeypatch):
        monkeypatch.setattr(routes_builder, "MAX_BUILDER_SESSIONS", 2)
        _seed("r1", complete=False)
        _seed("r2", complete=False)
        refused = client.post("/api/builder/start", json={"model": "m"})
        assert refused.status_code == 429
        assert refused.json() == {"detail": "too many builder sessions (max 2)"}
        assert set(builder_sessions._builder_store.sessions) == {"r1", "r2"}

    def test_a_busy_session_is_not_dropped_even_when_its_agent_says_complete(
        self, client, monkeypatch
    ):
        monkeypatch.setattr(routes_builder, "MAX_BUILDER_SESSIONS", 1)
        _seed("busy", complete=True)
        builder_sessions._builder_store.busy.add("busy")
        assert client.post("/api/builder/start", json={"model": "m"}).status_code == 429
        assert "busy" in builder_sessions._builder_store.sessions

    def test_a_start_in_flight_still_counts_against_the_cap(self, client, monkeypatch):
        monkeypatch.setattr(routes_builder, "MAX_BUILDER_SESSIONS", 2)
        _seed("done", complete=True)
        builder_sessions._builder_store.starting.add("token")
        # one completed + one start in flight = 2: dropping the completed one makes room
        assert client.post("/api/builder/start", json={"model": "m"}).status_code == 200
        assert "done" not in builder_sessions._builder_store.sessions

    def test_a_start_in_flight_plus_a_running_session_fill_the_cap(
        self, client, monkeypatch
    ):
        monkeypatch.setattr(routes_builder, "MAX_BUILDER_SESSIONS", 2)
        _seed("running", complete=False)
        builder_sessions._builder_store.starting.add("token")
        refused = client.post("/api/builder/start", json={"model": "m"})
        assert refused.status_code == 429
        assert set(builder_sessions._builder_store.sessions) == {"running"}

    def test_only_a_real_true_from_the_agent_counts_as_complete(
        self, client, monkeypatch
    ):
        from unittest import mock

        monkeypatch.setattr(routes_builder, "MAX_BUILDER_SESSIONS", 1)
        builder_sessions._builder_store.sessions["m"] = (mock.MagicMock(), time.time())
        assert client.post("/api/builder/start", json={"model": "m"}).status_code == 429
        assert "m" in builder_sessions._builder_store.sessions

    def test_one_start_drops_only_as_many_as_it_needs(self, client, monkeypatch):
        monkeypatch.setattr(routes_builder, "MAX_BUILDER_SESSIONS", 3)
        now = time.time()
        for i in range(3):
            _seed(f"d{i}", complete=True, ts=now - 100 + i)
        assert client.post("/api/builder/start", json={"model": "m"}).status_code == 200
        assert {"d1", "d2"} <= set(builder_sessions._builder_store.sessions)
        assert "d0" not in builder_sessions._builder_store.sessions


class TestTheTtlSweepsACompletedSession:
    def test_an_expired_completed_session_is_swept_and_a_fresh_one_kept(self, client):
        sid = _built(client)
        old = time.time() - 2 * builder_sessions.SESSION_TTL_SECONDS
        builder_sessions._builder_store.sessions[sid] = (
            builder_sessions._builder_store.sessions[sid][0],
            old,
        )
        fresh = _built(client)
        asyncio.run(routes_builder._cleanup_stale_builder_sessions())
        assert sid not in builder_sessions._builder_store.sessions
        assert fresh in builder_sessions._builder_store.sessions
        assert client.get(f"/api/builder/result/{sid}").status_code == 404
        assert client.get(f"/api/builder/result/{fresh}").status_code == 200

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


class TestTheBuilderTimeoutTexts:
    def test_the_start_504_names_the_cause_and_the_remedy(self, client, monkeypatch):
        class _SlowStart(_Agent):
            def start(self, message):
                threading.Event().wait(_SLOW_SECONDS)
                return "late"

        monkeypatch.setattr(meta_builder, "MetaBuilderAgent", _SlowStart)
        monkeypatch.setattr(routes_builder, "_LLM_OPERATION_TIMEOUT", 0.05)
        response = client.post("/api/builder/start", json={"model": "m"})
        assert response.status_code == 504
        assert response.json() == {"detail": LLM_TIMEOUT_DETAIL}
        assert LLM_TIMEOUT_DETAIL.startswith("LLM operation timed out")
        assert "may still be loading" in LLM_TIMEOUT_DETAIL

    def test_the_send_504_names_the_cause_and_the_remedy(self, client, monkeypatch):
        sid = client.post("/api/builder/start", json={"model": "m"}).json()[
            "session_id"
        ]
        agent = _SlowAgent()
        builder_sessions._builder_store.sessions[sid] = (agent, time.time())
        monkeypatch.setattr(routes_builder, "_BUILDER_OPERATION_TIMEOUT", 0.05)
        response = client.post(
            "/api/builder/send", json={"session_id": sid, "message": "hi"}
        )
        assert response.status_code == 504
        assert response.json() == {"detail": timeout_detail(0.05, "Builder operation")}
        text = response.json()["detail"]
        assert text.startswith("Builder operation timed out after 0.05 s.")
        assert "may still be loading" in text and text.endswith("retry.")

    def test_the_helper_formats_the_seconds_and_the_subject(self):
        assert timeout_detail(300.0, "Builder operation").startswith(
            "Builder operation timed out after 300 s. The model may still be loading"
        )
        assert LLM_TIMEOUT_DETAIL == timeout_detail(120.0)
