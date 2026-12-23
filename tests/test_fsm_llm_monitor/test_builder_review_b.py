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

from fsm_llm_monitor.server import app, builder_sessions

from .test_builder_design import _FakePort

_KEY = {"X-API-Key": "k"}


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
                seen["kept"] = sid in builder_sessions._builder_store.sessions
                seen["busy"] = sid in builder_sessions._builder_store.busy
                meanwhile = await client.post(
                    "/api/builder/command",
                    json={"session_id": sid, "command": "show", "args": {}},
                )
                seen["meanwhile"] = meanwhile.status_code
                gate.set()
                for _ in range(200):
                    if sid not in builder_sessions._builder_store.busy:
                        break
                    await asyncio.sleep(0.05)
                seen["freed"] = sid not in builder_sessions._builder_store.busy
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
