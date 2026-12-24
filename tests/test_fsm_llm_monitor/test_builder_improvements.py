"""Plan 51fde95b step 13: the Builder improvements (D-038), one class per sub-step."""

from __future__ import annotations

import asyncio
import threading

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from fsm_llm_design import session as session_module
from fsm_llm_monitor.server import app, builder_sessions, configure, routes_builder
from tests.test_fsm_llm_monitor.support import AgentDouble, _manager, hold_session


@pytest.fixture
def builder_client(monkeypatch):
    """A client whose Builder sessions wrap an `AgentDouble` (a real route, no model call)."""
    monkeypatch.setattr(session_module, "MetaBuilderAgent", AgentDouble)
    configure(manager=_manager())
    yield TestClient(app)
    builder_sessions._builder_store.sessions.clear()
    builder_sessions._builder_store.busy.clear()


class _SlowBuilderAgent(AgentDouble):
    """``send`` blocks until ``gate`` is set, as a model call that is still running."""

    def __init__(self):
        super().__init__()
        self.started, self.gate = threading.Event(), threading.Event()

    def send(self, message):
        self.started.set()
        self.gate.wait(10)
        return "late reply"


class TestForceDeleteOfABusyBuilderSession:
    """13.5: ``DELETE ?force=true`` drops a session with a send in flight at once; the
    worker thread runs on, the id stays busy until it ends and the session is never put back."""

    def _scenario(self, *steps):
        from fsm_llm_monitor.definitions import BuilderSendRequest

        agent = _SlowBuilderAgent()
        hold_session("b1", agent)

        async def run():
            send = asyncio.ensure_future(
                routes_builder.api_builder_send(
                    BuilderSendRequest(session_id="b1", message="m")
                )
            )
            while not agent.started.is_set():
                await asyncio.sleep(0.01)
            seen = [await step() for step in steps]
            agent.gate.set()
            await send  # the abandoned reply is computed and dropped
            for _ in range(200):
                if "b1" not in builder_sessions._builder_store.busy:
                    break
                await asyncio.sleep(0.01)
            return [
                *seen,
                (
                    "b1" in builder_sessions._builder_store.sessions,
                    "b1" in builder_sessions._builder_store.busy,
                ),
            ]

        try:
            return asyncio.run(run())
        finally:
            agent.gate.set()
            builder_sessions._builder_store.busy.discard("b1")
            builder_sessions._builder_store.sessions.pop("b1", None)

    def test_a_plain_delete_is_refused_and_a_forced_one_drops_the_session(self):
        async def plain():
            with pytest.raises(HTTPException) as refused:
                await routes_builder.api_builder_delete("b1")
            return (
                refused.value.status_code,
                "b1" in builder_sessions._builder_store.sessions,
            )

        async def forced():
            result = await routes_builder.api_builder_delete("b1", force=True)
            return (
                result,
                "b1" in builder_sessions._builder_store.sessions,
                "b1" in builder_sessions._builder_store.busy,
            )

        expected = [
            (409, True),
            (
                {"deleted": True},
                False,
                True,
            ),  # gone at once, still busy: the thread runs on
            (False, False),  # the thread ended: released, the session is not put back
        ]
        assert self._scenario(plain, forced) == expected

    def test_force_on_an_idle_or_unknown_session_deletes_normally(self, builder_client):
        assert builder_client.delete("/api/builder/nope?force=true").json() == {
            "deleted": False
        }
        hold_session("b2", AgentDouble())
        assert builder_client.delete("/api/builder/b2?force=true").json() == {
            "deleted": True
        }


class TestAbandonedBuildsStayCounted:
    """D-054: a force-deleted build whose worker thread still runs counts against the
    session cap and against ``MAX_ABANDONED_BUILDERS`` until that thread ends."""

    @staticmethod
    def _abandon(sid: str, agent: _SlowBuilderAgent):
        """Start a send on ``sid`` and force-delete the session while it runs."""
        from fsm_llm_monitor.definitions import BuilderSendRequest

        async def go():
            hold_session(sid, agent)
            send = asyncio.ensure_future(
                routes_builder.api_builder_send(
                    BuilderSendRequest(session_id=sid, message="m")
                )
            )
            while not agent.started.is_set():
                await asyncio.sleep(0.01)
            deleted = await routes_builder.api_builder_delete(sid, force=True)
            assert deleted == {"deleted": True}
            return send

        return go()

    @staticmethod
    async def _released(sid: str):
        for _ in range(300):
            if sid not in builder_sessions._builder_store.busy:
                return True
            await asyncio.sleep(0.01)
        return False

    def test_start_is_refused_at_the_bound_and_allowed_when_a_worker_ends(
        self, builder_client
    ):
        from fsm_llm_monitor.constants import MAX_ABANDONED_BUILDERS
        from fsm_llm_monitor.definitions import BuilderStartRequest

        agents = [_SlowBuilderAgent() for _ in range(MAX_ABANDONED_BUILDERS)]

        async def run():
            sends = [await self._abandon(f"x{i}", a) for i, a in enumerate(agents)]
            try:
                assert builder_sessions._builder_store.sessions == {}
                with pytest.raises(HTTPException) as refused:
                    await routes_builder.api_builder_start(
                        BuilderStartRequest(model="m")
                    )
                assert refused.value.status_code == 429
                assert "still running" in refused.value.detail
                agents[0].gate.set()
                await sends[0]
                assert await self._released("x0")
                allowed = await routes_builder.api_builder_start(
                    BuilderStartRequest(model="m")
                )
                assert allowed["response"] == "hello"
            finally:
                for agent in agents:
                    agent.gate.set()
                await asyncio.gather(*sends)
            assert all([await self._released(f"x{i}") for i in range(len(agents))])
            assert builder_sessions._builder_store.busy == set()

        asyncio.run(run())
