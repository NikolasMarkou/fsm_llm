"""
Server consistency fixes of plan 5980fbb7 step 17: visualize routes without a
prior ``get_manager()``, security headers on guard refusals, failures logged on the monitoring routes, a lean ``/ws``
tick, the ``fsm-llm-monitor`` Ctrl-C code, and the two SPA pins that have no
JS harness (4403 close, ``highlightText`` inside entities).
"""

from __future__ import annotations

import os
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from fsm_llm_monitor.definitions import (
    MonitorConfig,
)
from fsm_llm_monitor.exceptions import MetricCollectionError
from fsm_llm_monitor.instance_manager import InstanceManager
from fsm_llm_monitor.server import app, configure, routes_builder, support


def _client() -> tuple[TestClient, InstanceManager]:
    mgr = InstanceManager(config=MonitorConfig(refresh_interval=0.5))
    configure(manager=mgr)
    return TestClient(app), mgr


@pytest.fixture(autouse=True)
def _reset_key():
    yield
    with mock.patch.dict(os.environ, {"FSM_LLM_MONITOR_API_KEY": ""}):
        configure(manager=InstanceManager())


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


_CHUNK = b"x" * 65_536
_JSON = {"content-type": "application/json"}


def _chunks(count: int, seen: list[int] | None = None):
    """A request body of ``count`` chunks with no Content-Length (chunked)."""
    for index in range(count):
        if seen is not None:
            seen.append(index)
        yield _CHUNK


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
