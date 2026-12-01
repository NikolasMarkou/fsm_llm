"""Plan bae35b90 step 10 (D-011): the monitor CSP.

The dashboard fonts live on fonts.gstatic.com and the strict policy had no
``font-src``, so the browser blocked them; the FastAPI docs pages run CDN
scripts and an inline script, so the strict policy left them blank. The
dashboard keeps ``script-src 'self'``; only ``/api/docs`` and ``/redoc`` get a
relaxed copy.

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


class TestDocsPagesHaveTheirOwnPolicy:
    def test_swagger_ui_page_answers_and_allows_the_cdn(self):
        resp = _client().get("/api/docs")
        assert resp.status_code == 200
        d = _directives(resp)
        assert "https://cdn.jsdelivr.net" in d["script-src"]
        assert "'unsafe-inline'" in d["script-src"]
        assert "https://cdn.jsdelivr.net" in d["style-src"]
        assert "https://fastapi.tiangolo.com" in d["img-src"]
        assert d["font-src"] == ["'self'", "https://fonts.gstatic.com"]

    def test_swagger_page_keeps_the_framing_and_object_rules(self):
        d = _directives(_client().get("/api/docs"))
        assert d["frame-ancestors"] == ["'none'"]
        assert d["object-src"] == ["'none'"]
        assert d["base-uri"] == ["'self'"]
        assert d["form-action"] == ["'self'"]
        assert d["connect-src"] == ["'self'", "ws:", "wss:"]

    def test_redoc_page_allows_the_cdn_script_and_a_blob_worker(self):
        resp = _client().get("/redoc")
        assert resp.status_code == 200
        d = _directives(resp)
        assert "https://cdn.jsdelivr.net" in d["script-src"]
        assert "'unsafe-inline'" not in d["script-src"]
        assert "https://fonts.googleapis.com" in d["style-src"]
        assert d["worker-src"] == ["blob:"]
        assert d["frame-ancestors"] == ["'none'"]

    @pytest.mark.parametrize("path", ["/api/docs", "/redoc"])
    def test_other_security_headers_unchanged(self, path):
        resp = _client().get(path)
        for name, value in _OTHER_HEADERS.items():
            assert resp.headers[name] == value

    def test_only_the_two_docs_pages_are_relaxed(self):
        client = _client()
        for path in (
            "/",
            "/api/docs/",
            "/api/docs/x",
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
