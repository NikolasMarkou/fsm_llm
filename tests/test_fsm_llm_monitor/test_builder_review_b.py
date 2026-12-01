"""Tests for the server contract the page of the review round, part B, relies on (plan 030aea07, step 24).

The page fixes of part B are proved by node probes (`static_probes/builder_review_b.mjs`); two of them rest
on what the server does, and these rows hold that:

(a) W-1: a client that stops waiting for a command (the page's Cancel) leaves the design session on the
    server, with its versions; the slot stays busy until the worker ends, so a command sent meanwhile is
    a 409, and the same session answers again afterwards;
(b) N-6: the page frees the design session it leaves with a DELETE, and that route is under the API key,
    with or without `force`, and a deleted session is gone for every route.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from fsm_llm.monitor.server import app, routes_builder

from .test_builder_design import _FakePort, _Rig

_KEY = {"X-API-Key": "k"}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    r = _Rig(tmp_path, monkeypatch)
    yield r
    routes_builder._builder_sessions.clear()
    routes_builder._builder_busy.clear()
    routes_builder._builder_starting.clear()


class TestAClientThatStopsWaitingKeepsItsDesignSession:
    def test_the_session_survives_a_cancelled_command_and_answers_again(self, rig):
        sid = rig.built()
        versions_before = len(rig.session(sid).snapshot().as_dict()["versions"])
        gate = threading.Event()
        port = _FakePort(gate)
        rig.session(sid).run_ports["fsm"] = port
        seen: dict[str, Any] = {}

        async def scenario() -> None:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver", timeout=30
            ) as client:
                task = asyncio.create_task(
                    client.post(
                        "/api/builder/command",
                        json={
                            "session_id": sid,
                            "command": "try",
                            "args": {"messages": ["hi"]},
                        },
                    )
                )
                assert await asyncio.to_thread(port.started.wait, 10)
                task.cancel()  # the page aborts its fetch
                with pytest.raises(asyncio.CancelledError):
                    await task
                seen["kept"] = sid in routes_builder._builder_sessions
                seen["busy"] = sid in routes_builder._builder_busy
                meanwhile = await client.post(
                    "/api/builder/command",
                    json={"session_id": sid, "command": "show", "args": {}},
                )
                seen["meanwhile"] = meanwhile.status_code
                gate.set()
                for _ in range(200):
                    if sid not in routes_builder._builder_busy:
                        break
                    await asyncio.sleep(0.05)
                seen["freed"] = sid not in routes_builder._builder_busy
                shown = await client.post(
                    "/api/builder/command",
                    json={"session_id": sid, "command": "show", "args": {}},
                )
                seen["after"] = (shown.status_code, shown.json().get("reply_kind"))
                result = await client.get(f"/api/builder/result/{sid}")
                seen["result"] = result.status_code
                seen["versions"] = len(result.json()["design"]["versions"])

        asyncio.run(scenario())
        assert seen["kept"] is True and seen["busy"] is True
        assert seen["meanwhile"] == 409  # the worker still runs: the slot is busy
        assert seen["freed"] is True
        assert seen["after"] == (200, "command")
        assert seen["result"] == 200 and seen["versions"] == versions_before


class TestTheDiscardOfAnAbandonedDesignSession:
    def test_a_finished_design_session_is_deleted_with_or_without_force(self, rig):
        for query in ("", "?force=true"):
            sid = rig.open_saved("pizza")
            assert rig.client.delete(f"/api/builder/{sid}{query}").json() == {
                "deleted": True
            }
            assert sid not in routes_builder._builder_sessions
            assert rig.client.get(f"/api/builder/result/{sid}").status_code == 404
            assert rig.command(sid, "show").status_code == 404

    def test_the_discard_is_gated_by_the_api_key(self, rig):
        client = rig.serve(api_key="k")
        client.headers.update(_KEY)
        sid = rig.open_saved("pizza")
        bare = TestClient(app)  # no key
        assert bare.delete(f"/api/builder/{sid}?force=true").status_code == 401
        wrong = bare.delete(f"/api/builder/{sid}", headers={"X-API-Key": "nope"})
        assert wrong.status_code == 401
        assert (
            sid in routes_builder._builder_sessions
        )  # a refused request frees nothing
        ok = client.delete(f"/api/builder/{sid}?force=true")
        assert ok.status_code == 200 and ok.json() == {"deleted": True}
        assert sid not in routes_builder._builder_sessions

    def test_a_second_discard_of_the_same_id_is_a_harmless_false(self, rig):
        sid = rig.open_saved("pizza")
        rig.client.delete(f"/api/builder/{sid}?force=true")
        again = rig.client.delete(f"/api/builder/{sid}?force=true")
        assert again.status_code == 200 and again.json() == {"deleted": False}
