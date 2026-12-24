"""Tests for ``GET /api/builder/progress/{session_id}``.

The route reads the stage holder of a design session while a send or a command runs under the busy
slot, and answers ``null`` when no call runs. It must never wait for the call it describes.
"""

from __future__ import annotations

import threading
from typing import Any

from tests.test_fsm_llm_meta.test_design_session import _ops, say


class TestIdleAndUnknown:
    def test_an_unknown_session_is_a_404_as_every_builder_route_answers(self, rig):
        rig.built()  # another session exists: an unknown id is still not found
        resp = rig.client.get("/api/builder/progress/builder-nope")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Builder session not found"
        assert rig.command("builder-nope", "show").status_code == 404


def test_the_stage_is_read_while_a_call_holds_the_session(rig):
    sid = rig.built()
    rig.script(_ops(say("Welcome")))
    gate, started = threading.Event(), threading.Event()
    real = rig.llm.complete

    def blocking(request: Any) -> Any:
        started.set()
        gate.wait(10)
        return real(request)

    rig.llm.complete = blocking
    out: list[Any] = []
    body = {"session_id": sid, "message": "greet"}
    worker = threading.Thread(
        target=lambda: out.append(rig.client.post("/api/builder/send", json=body))
    )
    worker.start()
    try:
        assert started.wait(10)
        assert rig.command(sid, "show").status_code == 409  # the slot is held
        shown = rig.client.get(f"/api/builder/progress/{sid}").json()["progress"]
        assert shown["stage"] == "edit"
    finally:
        gate.set()
        worker.join(10)
    assert out[0].json()["reply_kind"] == "edit"
    assert rig.client.get(f"/api/builder/progress/{sid}").json()["progress"] is None
