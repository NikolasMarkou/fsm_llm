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
    @pytest.mark.parametrize(
        "path", ["/", "/api/instances", "/health", "/openapi.json"]
    )
    def test_fonts_allowed_and_script_src_is_self_only(self, path):
        resp = _client().get(path)
        assert resp.status_code == 200
        d = _directives(resp)
        assert d["font-src"] == ["'self'", "https://fonts.gstatic.com"]
        assert d["script-src"] == ["'self'"]
        assert d["style-src"] == ["'self'", "'unsafe-inline'"]
        assert d["img-src"] == ["'self'", "data:"]
        assert d["frame-ancestors"] == ["'none'"]
        assert d["object-src"] == ["'none'"]
        assert d["base-uri"] == ["'self'"]
        assert "worker-src" not in d

    @pytest.mark.parametrize("path", ["/", "/api/instances", "/openapi.json"])
    def test_no_cdn_anywhere_in_the_strict_policy(self, path):
        csp = _client().get(path).headers["content-security-policy"]
        assert "jsdelivr" not in csp
        assert "googleapis" not in csp
        assert "tiangolo" not in csp

    @pytest.mark.parametrize("path", ["/", "/api/instances", "/openapi.json"])
    def test_other_security_headers_unchanged(self, path):
        resp = _client().get(path)
        for name, value in _OTHER_HEADERS.items():
            assert resp.headers[name] == value


class TestDocsPagesStayUnderTheStrictPolicy:
    """The docs pages share the dashboard origin (and its API key in
    sessionStorage): the same one policy, no CDN, no inline script."""

    @pytest.mark.parametrize("path", ["/api/docs", "/redoc"])
    def test_script_src_is_self_only(self, path):
        resp = _client().get(path)
        assert resp.status_code == 200
        assert _directives(resp)["script-src"] == ["'self'"]

    @pytest.mark.parametrize("path", ["/api/docs", "/redoc"])
    def test_docs_policy_equals_the_dashboard_policy(self, path):
        client = _client()
        docs = client.get(path).headers["content-security-policy"]
        page = client.get("/").headers["content-security-policy"]
        assert docs == page

    @pytest.mark.parametrize("path", ["/api/docs", "/redoc"])
    def test_no_cdn_and_no_extra_directive_in_any_header(self, path):
        resp = _client().get(path)
        for name, value in resp.headers.items():
            assert "jsdelivr" not in value, name
            assert "googleapis" not in value, name
            assert "tiangolo" not in value, name
        d = _directives(resp)
        assert "'unsafe-inline'" not in d["script-src"]
        assert d["style-src"] == ["'self'", "'unsafe-inline'"]
        assert d["img-src"] == ["'self'", "data:"]
        assert d["font-src"] == ["'self'", "https://fonts.gstatic.com"]
        assert "worker-src" not in d

    @pytest.mark.parametrize("path", ["/api/docs", "/redoc"])
    def test_keeps_the_framing_and_object_rules(self, path):
        d = _directives(_client().get(path))
        assert d["frame-ancestors"] == ["'none'"]
        assert d["object-src"] == ["'none'"]
        assert d["base-uri"] == ["'self'"]
        assert d["form-action"] == ["'self'"]
        assert d["connect-src"] == ["'self'", "ws:", "wss:"]

    @pytest.mark.parametrize("path", ["/api/docs", "/redoc"])
    def test_other_security_headers_unchanged(self, path):
        resp = _client().get(path)
        for name, value in _OTHER_HEADERS.items():
            assert resp.headers[name] == value

    def test_no_path_carries_a_cdn(self):
        client = _client()
        for path in (
            "/",
            "/api/docs",
            "/api/docs/",
            "/api/docs/x",
            "/redoc",
            "/api/instances",
            "/openapi.json",
        ):
            resp = client.get(path, follow_redirects=False)
            assert "jsdelivr" not in resp.headers["content-security-policy"], path


class TestRefusalsKeepTheStrictPolicy:
    def _strict(self, resp):
        d = _directives(resp)
        assert d["script-src"] == ["'self'"]
        assert d["font-src"] == ["'self'", "https://fonts.gstatic.com"]
        for name, value in _OTHER_HEADERS.items():
            assert resp.headers[name] == value

    def test_bad_host_on_the_docs_path(self):
        resp = _client().get("/api/docs", headers={"Host": "attacker.example"})
        assert resp.status_code == 400
        self._strict(resp)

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

    def test_css_urls_are_on_a_font_or_style_host(self):
        css = (_MONITOR_DIR / "static" / "style.css").read_text(encoding="utf-8")
        urls = re.findall(r"url\(\s*['\"]?(https?://[^)'\"\s]+)", css)
        assert urls, "style.css names no external URL; drop this check"
        allowed = _strict_hosts("font-src") | _strict_hosts("style-src")
        for url in urls:
            assert _host(url) in allowed, url

    def test_css_imports_are_on_a_style_host(self):
        css = (_MONITOR_DIR / "static" / "style.css").read_text(encoding="utf-8")
        allowed = _strict_hosts("style-src")
        for url in re.findall(r"@import\s+(?:url\()?['\"]?(https?://[^)'\"\s;]+)", css):
            assert _host(url) in allowed, url

    def test_template_links_and_scripts_are_covered(self):
        html = (_MONITOR_DIR / "templates" / "index.html").read_text(encoding="utf-8")
        csp_hosts = {
            "stylesheet": _strict_hosts("style-src"),
            "script": _strict_hosts("script-src"),
        }
        for tag in re.findall(r"<link\b[^>]*>", html):
            m = re.search(r'href=["\'](https?://[^"\']+)', tag)
            if m:
                assert _host(m.group(1)) in csp_hosts["stylesheet"], tag
        for tag in re.findall(r"<script\b[^>]*>", html):
            m = re.search(r'src=["\'](https?://[^"\']+)', tag)
            if m:
                assert _host(m.group(1)) in csp_hosts["script"], tag
