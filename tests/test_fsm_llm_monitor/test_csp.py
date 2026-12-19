"""Plan bae35b90 step 10 (D-011) and its completion fix 10.1 (D-016): the
monitor CSP.

The dashboard fonts live on fonts.gstatic.com and the first policy had no
``font-src``, so the browser blocked them: ``font-src`` stays. The FastAPI docs
pages (``/api/docs``, ``/redoc``) load third-party CDN scripts, but they share
the dashboard's origin, whose API key sits in ``sessionStorage``, so no CDN
may be allowed on them: they stay under the one strict policy (and render
blank in a browser; ``/openapi.json`` is the contract).

Doubles only: no model, no network, no browser.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fsm_llm.monitor import server as monitor_server
from fsm_llm.monitor.definitions import MonitorConfig
from fsm_llm.monitor.instance_manager import InstanceManager
from fsm_llm.monitor.server import app, configure

pytestmark = pytest.mark.usefixtures("reset_app")

_MONITOR_DIR = Path(monitor_server.__file__).resolve().parent.parent
_OTHER_HEADERS = {
    "x-frame-options": "DENY",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
}


def _client() -> TestClient:
    configure(manager=InstanceManager(config=MonitorConfig(refresh_interval=0.5)))
    return TestClient(app)


def _directives(resp) -> dict[str, list[str]]:
    csp = resp.headers["content-security-policy"]
    out: dict[str, list[str]] = {}
    for part in csp.split(";"):
        name, *values = part.split()
        out[name] = values
    return out


class TestStrictPolicy:
    @pytest.mark.parametrize("path", ["/", "/api/instances", "/openapi.json"])
    def test_other_security_headers_unchanged(self, path):
        resp = _client().get(path)
        for name, value in _OTHER_HEADERS.items():
            assert resp.headers[name] == value


class TestDocsPagesStayUnderTheStrictPolicy:
    """The docs pages share the dashboard origin (and its API key in
    sessionStorage): the same one policy, no CDN, no inline script."""

    @pytest.mark.parametrize("path", ["/api/docs", "/redoc"])
    def test_other_security_headers_unchanged(self, path):
        resp = _client().get(path)
        for name, value in _OTHER_HEADERS.items():
            assert resp.headers[name] == value


class TestRefusalsKeepTheStrictPolicy:
    def _strict(self, resp):
        d = _directives(resp)
        assert d["script-src"] == ["'self'"]
        assert d["font-src"] == ["'self'", "https://fonts.gstatic.com"]
        for name, value in _OTHER_HEADERS.items():
            assert resp.headers[name] == value

    def test_bad_origin(self):
        resp = _client().post(
            "/api/agent/x/cancel", headers={"Origin": "http://evil.example"}
        )
        assert resp.status_code == 403
        self._strict(resp)

    def test_oversized_body(self):
        resp = _client().post(
            "/api/config", content=b"x", headers={"Content-Length": str(10**9)}
        )
        assert resp.status_code == 413
        self._strict(resp)


def _strict_hosts(directive: str) -> set[str]:
    csp = _client().get("/api/instances").headers["content-security-policy"]
    for part in csp.split(";"):
        name, *values = part.split()
        if name == directive:
            return {v for v in values if v.startswith("https://")}
    return set()


def _host(url: str) -> str:
    m = re.match(r"(https?://[^/'\"\s)]+)", url)
    assert m, url
    return m.group(1)


class TestEveryExternalHostIsCovered:
    """A font or stylesheet URL on a host the strict policy does not name would
    be blocked in the browser and look fine in every other test."""
