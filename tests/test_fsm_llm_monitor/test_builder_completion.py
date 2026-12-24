"""A completed builder session stays readable until its TTL (counted against the session cap,
swept by the TTL), holds no builder slot, and a message to it is a plain send: the same busy
slot, bound and release as any send.

The sessions are real design sessions over a scripted model (``rig`` of ``test_builder_design``);
a row that needs a send in flight or a failing one replaces ``send`` of the session. No model
call, no sleep decides an outcome.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from fastapi import HTTPException

from fsm_llm_monitor.definitions import BuilderSendRequest
from fsm_llm_monitor.server import builder_sessions, routes_builder

from .test_builder_design import _doc, _put


class TestACompletedSessionStaysReadable:
    def test_an_unknown_id_is_still_404(self, rig):
        assert rig.client.get("/api/builder/result/builder-nope").status_code == 404

    def test_only_a_draft_that_passes_the_checks_is_runnable(self, rig):
        body = rig.client.get(f"/api/builder/result/{rig.built()}").json()
        assert body["artifact_type"] == "fsm"
        assert body["is_valid"] is True and body["runnable"] is True
        damaged = {**_doc("pizza"), "initial_state": "nowhere"}
        _put(rig.lib, "fsms", "damaged", damaged)
        sid = rig.open_saved("damaged")
        body = rig.client.get(f"/api/builder/result/{sid}").json()
        assert body["is_valid"] is False and body["runnable"] is False
        assert body["validation_errors"]


async def _failed_send(sid: str, session) -> HTTPException:
    """Send to the session *sid* whose send raises once its gate opens; the refusal."""
    started, gate = threading.Event(), threading.Event()

    def failing(message):
        started.set()
        gate.wait(10)
        raise RuntimeError("provider detail")

    session.send = failing
    send = asyncio.ensure_future(
        routes_builder.api_builder_send(
            BuilderSendRequest(session_id=sid, message="change")
        )
    )
    while not started.is_set():
        await asyncio.sleep(0.01)
    assert sid in builder_sessions._builder_store.busy
    gate.set()
    with pytest.raises(HTTPException) as refused:
        await send
    return refused.value


class TestASendToACompletedSession:
    def test_a_failed_send_is_a_generic_500_and_frees_the_slot(self, rig):
        sid = rig.built()
        outcome = asyncio.run(_failed_send(sid, rig.session(sid)))
        assert outcome.status_code == 500
        assert outcome.detail == "Internal server error"
        assert builder_sessions._builder_store.busy == set()
        assert sid in builder_sessions._builder_store.sessions

    def test_a_busy_session_is_refused_as_busy_and_is_not_asked(self, rig):
        sid = rig.built()

        def never():
            raise AssertionError("is_complete read while a send is in flight")

        rig.session(sid).is_complete = never  # a worker thread is mutating the session
        builder_sessions._builder_store.busy.add(sid)
        refused = rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "again"}
        )
        assert refused.status_code == 409
        assert refused.json() == {
            "detail": "Builder session is processing another message"
        }


class TestTheTtlSweepsACompletedSession:
    def test_the_clock_starts_at_the_completing_send(self, rig):
        sid = rig.built()
        stamp = builder_sessions._builder_store.sessions[sid][1]
        assert abs(time.time() - stamp) < 60  # refreshed when the send released
