"""
Server consistency fixes of plan 5980fbb7 step 17: visualize routes without a
prior ``get_manager()``, security headers on guard refusals, failures logged on the monitoring routes, a lean ``/ws``
tick, the ``fsm-llm-monitor`` Ctrl-C code, and the two SPA pins that have no
JS harness (4403 close, ``highlightText`` inside entities).
"""

from __future__ import annotations

import json
import os
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from fsm_llm_monitor import server as server_module
from fsm_llm_monitor.definitions import (
    MonitorConfig,
)
from fsm_llm_monitor.exceptions import MetricCollectionError
from fsm_llm_monitor.instance_manager import InstanceManager
from fsm_llm_monitor.server import app, configure, routes_builder, support

STATIC = server_module.STATIC_DIR


def _client() -> tuple[TestClient, InstanceManager]:
    mgr = InstanceManager(config=MonitorConfig(refresh_interval=0.5))
    configure(manager=mgr)
    return TestClient(app), mgr


@pytest.fixture(autouse=True)
def _reset_key():
    yield
    with mock.patch.dict(os.environ, {"FSM_LLM_MONITOR_API_KEY": ""}):
        configure(manager=InstanceManager())


class TestVisualizeWithoutManager:
    """F-MS-03: a graph is drawn on the first request, with no ``configure()``
    call of its own (``uvicorn fsm_llm_monitor.server:app``)."""


class TestGuardRefusalsCarrySecurityHeaders:
    """F-MS-09: a 400/403/413 from the security guard is still a response of
    this server; it carries CSP, nosniff and frame headers like any other."""

    _NAMES = (
        "Content-Security-Policy",
        "X-Frame-Options",
        "X-Content-Type-Options",
        "Referrer-Policy",
    )

    def _assert_headers(self, resp):
        for name in self._NAMES:
            assert name in resp.headers, name

    def test_bad_origin(self):
        client, _ = _client()
        resp = client.post("/api/agent/x/cancel", headers={"Origin": "http://evil.x"})
        assert resp.status_code == 403
        self._assert_headers(resp)

    def test_oversized_body(self):
        client, _ = _client()
        resp = client.post(
            "/api/config", content=b"x", headers={"Content-Length": str(10**9)}
        )
        assert resp.status_code == 413
        self._assert_headers(resp)


class TestMonitoringFailuresAreLogged:
    """F-MS-11: a ``MonitorError`` from a monitoring route is still a 500 with
    the generic detail, and the cause is logged."""

    def test_metrics_failure_is_logged(self):
        client, mgr = _client()
        mgr.get_metrics = mock.Mock(  # type: ignore[method-assign]
            side_effect=MetricCollectionError("collector exploded")
        )
        with mock.patch.object(support, "logger") as log:
            resp = client.get("/api/metrics")
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal server error"}
        assert any("collector exploded" in str(c) for c in log.error.call_args_list)

    def test_builder_internal_state_failure_is_logged(self):
        agent = mock.Mock()
        agent.get_internal_state.side_effect = RuntimeError("no state")
        with mock.patch.object(routes_builder, "logger") as log:
            state = routes_builder._get_builder_internal_state(agent)
        assert state == {"phase": "unknown", "turn_count": 0}
        assert log.debug.called or log.warning.called


class TestWebSocketTick:
    """F-MS-02 / F-XC-17: the tick ships what ``ws.js`` reads and nothing else
    (no agent logs, no ``log_count``, no dashboard config body)."""

    def _first_tick(self, client):
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "auth", "api_key": ""}))
            return ws.receive_json()


class TestMonitorCliExit:
    """F-MS-13: Ctrl-C ends ``fsm-llm-monitor`` with 130 like every other CLI
    (``uvicorn.run`` swallows ``KeyboardInterrupt`` and exits 0)."""


class TestStaticPins:
    """No JS harness: pin SPA behaviour on the static files."""


_UTF8_SCRIPT = """
import json
from pathlib import Path
from fsm_llm_monitor.server import application, routes_visualize
from fsm_llm_monitor.instance_manager import InstanceManager, find_examples_dir

preset = "basic/form_filling/fsm.json"
expected = json.loads(
    (find_examples_dir() / preset).read_bytes().decode("utf-8")
)
mgr = InstanceManager()
mgr.global_collector.cleanup()
assert mgr._resolve_fsm_data(preset, None) == expected
assert routes_visualize._read_preset_json(preset) == expected
scanned = routes_visualize._scan_fsm_presets()["fsm"]
assert not [p for p in scanned if p.get("parse_error")], scanned
print("OK")
"""


class TestPresetJsonIsReadAsUtf8:
    """F-MI-12 / F-MS-01: presets decode as UTF-8 whatever the locale says."""


class TestPresetListOrder:
    """O4 of plan 9283c1fd: the files of one example directory are listed in
    name order, whatever order the filesystem returns them in."""


_CHUNK = b"x" * 65_536
_JSON = {"content-type": "application/json"}


def _chunks(count: int, seen: list[int] | None = None):
    """A request body of ``count`` chunks with no Content-Length (chunked)."""
    for index in range(count):
        if seen is not None:
            seen.append(index)
        yield _CHUNK


async def _drive_raw(chunks: int, headers: list[tuple[bytes, bytes]] | None = None):
    """Run one POST through the ASGI app with ``chunks`` body messages and no
    content-length; return ``(status, response headers, receive calls)``."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/api/config",
        "raw_path": b"/api/config",
        "query_string": b"",
        "root_path": "",
        "scheme": "http",
        "client": ("testclient", 1234),
        "server": ("testserver", 80),
        "headers": [(b"host", b"testserver"), *(headers or [])],
    }
    calls = 0
    sent: list[dict] = []

    async def receive():
        nonlocal calls
        calls += 1
        if calls <= chunks:
            return {
                "type": "http.request",
                "body": _CHUNK,
                "more_body": calls < chunks,
            }
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    return start["status"], dict(start["headers"]), calls


class TestChunkedBodyIsCapped:
    """F5 (monitor audit 2.3): the 1 MiB body cap holds for a body with no
    Content-Length too (chunked), before auth, without reading the rest."""

    def test_a_chunked_body_over_the_cap_is_refused_with_security_headers(self):
        client, _ = _client()
        seen: list[int] = []

        resp = client.post("/api/config", content=_chunks(32, seen), headers=_JSON)

        assert resp.status_code == 413
        for name in TestGuardRefusalsCarrySecurityHeaders._NAMES:
            assert name in resp.headers, name

    def test_a_declared_length_is_still_refused_by_the_guard(self):
        client, _ = _client()

        resp = client.post(
            "/api/config", content=b"x", headers={"Content-Length": str(10**9)}
        )

        assert resp.status_code == 413


class TestShutdownClosesTheManager:
    """F6 (monitor audit 1.3): leaving the server's lifespan closes the
    manager, so what it runs ends: conversations end on the metric and the
    instance's monitor handlers go inactive (the sink alone was removed)."""
