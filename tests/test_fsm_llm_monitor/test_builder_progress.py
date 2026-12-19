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

from fsm_llm.monitor.server import builder_sessions

from .test_builder_design import _Rig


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
    def test_an_unknown_session_is_a_404_as_every_builder_route_answers(self, rig):
        rig.built()  # another session exists: an unknown id is still not found
        resp = rig.client.get("/api/builder/progress/builder-nope")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Builder session not found"
        assert rig.command("builder-nope", "show").status_code == 404

    def test_a_session_that_is_not_a_design_session_has_none(self, rig):
        builder_sessions._builder_store.sessions["old"] = (
            mock.MagicMock(),
            time.time(),
        )
        assert _get(rig, "old") == {"session_id": "old", "progress": None}
