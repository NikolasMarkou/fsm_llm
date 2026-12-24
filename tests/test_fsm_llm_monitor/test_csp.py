"""Plan bae35b90 step 10 and its completion fix 10.1: the
monitor CSP.

Doubles only: no model, no network, no browser.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fsm_llm_monitor import server as monitor_server
from fsm_llm_monitor.definitions import MonitorConfig
from fsm_llm_monitor.instance_manager import InstanceManager
from fsm_llm_monitor.server import app, configure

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


def test_every_external_url_of_the_page_is_on_a_host_the_policy_names():
    policy = _directives(_client().get("/"))
    css = (_MONITOR_DIR / "static" / "style.css").read_text(encoding="utf-8")
    html = (_MONITOR_DIR / "templates" / "index.html").read_text(encoding="utf-8")
    host = r"(https?://[^/'\"\s)]+)"
    found = {
        "font-src": re.findall(rf"url\(\s*['\"]?{host}", css),
        "style-src": re.findall(rf"@import\s+(?:url\()?['\"]?{host}", css)
        + re.findall(rf"<link\b[^>]*href=[\"']{host}", html),
        "script-src": re.findall(rf"<script\b[^>]*src=[\"']{host}", html),
    }
    assert found["font-src"]
    for directive, hosts in found.items():
        assert set(hosts) <= set(policy[directive]), directive
