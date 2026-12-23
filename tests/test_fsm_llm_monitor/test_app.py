from __future__ import annotations

"""Tests for fsm_llm_monitor web server and package."""

import re

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from fsm_llm_monitor.constants import (
    MAX_AGENT_ITERATIONS,
    MAX_QUERY_LIMIT,
)
from fsm_llm_monitor.definitions import LogRecord, MonitorConfig
from fsm_llm_monitor.instance_manager import InstanceManager
from fsm_llm_monitor.server import app, configure
from fsm_llm_monitor.server.routes_visualize import _fsm_dict_to_snapshot
from tests.test_fsm_llm_regression.support import package_dirs


class TestWebServer:
    def setup_method(self):
        configure()
        self.client = TestClient(app)

    def test_static_js(self):
        resp = self.client.get("/static/app.js")
        assert resp.status_code == 200

    def test_api_conversations_empty(self):
        resp = self.client.get("/api/conversations")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_api_events_empty(self):
        resp = self.client.get("/api/events")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_api_logs_empty(self):
        resp = self.client.get("/api/logs")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_api_fsm_load_invalid(self):
        resp = self.client.post(
            "/api/fsm/load",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 400
        data = resp.json()
        assert "detail" in data

    def test_api_agent_visualize_unknown(self):
        resp = self.client.get("/api/agent/visualize?agent_type=FakeAgent")
        assert resp.status_code == 404
        assert "detail" in resp.json()

    def test_api_instances_empty(self):
        resp = self.client.get("/api/instances")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_api_instance_events_unknown_instance(self):
        resp = self.client.get("/api/instances/nonexistent/events")
        assert resp.status_code == 404

    def test_api_fsm_visualize_invalid_json(self):
        resp = self.client.post(
            "/api/fsm/visualize",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 400

    def test_api_preset_fsm_traversal(self):
        resp = self.client.get("/api/preset/fsm/../../etc/passwd")
        # Returns 400 (invalid preset ID) or 404 (examples dir not found)
        assert resp.status_code in (400, 404)

    def test_api_fsm_visualize_preset_traversal(self):
        resp = self.client.get("/api/fsm/visualize/preset/../../etc/passwd")
        # Returns 400 (invalid preset ID) or 404 (examples dir not found)
        assert resp.status_code in (400, 404)


class TestOpenApiVersion:
    """Live finding D7: the OpenAPI document reported FastAPI's default 0.1.0."""


class TestMonitorImports:
    """Verify all public exports import correctly."""

    def test_monitor_error_is_in_the_fsm_error_tree(self):
        from fsm_llm import FSMError
        from fsm_llm_monitor import MonitorCapacityError, MonitorError

        assert issubclass(MonitorError, FSMError)
        assert issubclass(MonitorCapacityError, FSMError)
        err = MonitorCapacityError("full")
        assert str(err) == "full"
        assert err.details == {}

    def test_version(self):
        from fsm_llm_monitor import __version__

        assert __version__ == "0.16.0"


class TestUiMatchesServerLimits:
    """The static UI mirrors the server constants by hand; pin them together."""

    _MONITOR_DIR = package_dirs()["fsm_llm_monitor"]

    def _html(self) -> str:
        return (self._MONITOR_DIR / "templates" / "index.html").read_text(
            encoding="utf-8"
        )

    def test_launch_max_iterations_matches_server_limit(self):
        match = re.search(r'<input[^>]*id="launch-agent-iters"[^>]*>', self._html())
        assert match is not None
        max_attr = re.search(r'\bmax="(\d+)"', match.group(0))
        assert max_attr is not None
        assert int(max_attr.group(1)) == MAX_AGENT_ITERATIONS

    def test_every_limit_the_ui_asks_for_is_within_the_server_bound(self):
        """A ``limit=<n>`` of the static JS is 422 on the server outside 1 to
        ``MAX_QUERY_LIMIT``: the UI's own values (100, 500) must sit inside."""
        found = []
        for js in (self._MONITOR_DIR / "static").rglob("*.js"):
            text = js.read_text(encoding="utf-8")
            found += [int(n) for n in re.findall(r"limit=(\d+)", text)]
        assert found, "the UI no longer sends a limit: the row guards nothing"
        assert all(1 <= n <= MAX_QUERY_LIMIT for n in found), found


def _minimal_fsm_dict():
    """Minimal valid FSM definition for testing."""
    return {
        "name": "TestFSM",
        "description": "A test FSM",
        "initial_state": "start",
        "persona": "test",
        "states": {
            "start": {
                "id": "start",
                "description": "Start state",
                "conversation": {
                    "purpose": "Begin",
                    "extraction_instructions": "Extract greeting",
                    "response_instructions": "Greet",
                },
                "transitions": [
                    {
                        "target_state": "end",
                        "description": "User done",
                        "priority": 100,
                        "conditions": [],
                    }
                ],
            },
            "end": {
                "id": "end",
                "description": "End state",
                "conversation": {
                    "purpose": "Finish",
                    "extraction_instructions": "None",
                    "response_instructions": "Say goodbye",
                },
                "transitions": [],
            },
        },
    }


def _branching_fsm_dict():
    """Three states, a self-loop, two priorities, one label over 30 chars."""
    return {
        "name": "Branching",
        "description": "Ask until answered, then finish or give up",
        "initial_state": "ask",
        "states": {
            "ask": {
                "id": "ask",
                "description": "Ask the question",
                "conversation": {
                    "purpose": "Collect the answer",
                },
                "transitions": [
                    {"target_state": "ask", "description": "No answer yet"},
                    {
                        "target_state": "done",
                        "description": "The user gave a complete and usable answer",
                        "priority": 50,
                        "conditions": [
                            {"description": "has answer", "logic": {"var": "answer"}}
                        ],
                    },
                    {"target_state": "gave_up", "description": "", "priority": 200},
                ],
            },
            "done": {
                "id": "done",
                "description": "Answered",
                "conversation": {
                    "purpose": "Thank",
                },
            },
            "gave_up": {
                "id": "gave_up",
                "description": "No answer",
                "conversation": {
                    "purpose": "End",
                },
            },
        },
    }


class TestSettingsPageFitsOneScreen:
    """Settings fits one screen with no vertical scroll from 1280x720 up.

    Measured in headless Chromium (no CI browser): the page is two panels
    side by side, the form a label | input | hint grid, the shortcuts a
    grid of columns. These rows pin that structure, so a third stacked
    section or a return to the flex rows shows up as a diff.
    """

    _MONITOR_DIR = package_dirs()["fsm_llm_monitor"]

    def _page(self) -> str:
        html = (self._MONITOR_DIR / "templates" / "index.html").read_text(
            encoding="utf-8"
        )
        start = html.index('<div id="page-settings"')
        return html[start : html.index("</main>", start)]

    def _css(self) -> str:
        return (self._MONITOR_DIR / "static" / "style.css").read_text(encoding="utf-8")


class TestFSMDictToSnapshot:
    """The info-panel snapshot of a definition dict (`/api/fsm/load`)."""

    def test_empty_fsm(self):
        snap = _fsm_dict_to_snapshot({"states": {}})
        assert snap.state_count == 0
        assert snap.states == []


class TestFSMVisualizeReadsTheCoreGraph:
    """`/api/fsm/visualize` nodes and edges are core's `build_fsm_graph` data.

    plan-2026-09-30T062855-07ad3f8c D-018: the monitor adds the `from`/`to`
    names and the 30-char label, nothing else (the page lays the nodes out).
    """

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)

    def test_graph_error_reason_hides_pydantic_internals_and_other_errors(self):
        from pydantic import BaseModel

        from fsm_llm_monitor.server.routes_visualize import _graph_error_reason

        class _Node(BaseModel):
            description: str

        try:
            _Node.model_validate({"description": 5})
        except ValueError as error:
            reason = _graph_error_reason(error)
        assert reason == "description: Input should be a valid string"
        assert _graph_error_reason(TypeError("unhashable type: 'list'")) == (
            "the definition has an unexpected shape"
        )


class TestRemovedMonitorLegacy:
    """Names removed in plan-2026-09-30T062855-07ad3f8c step 19 stay gone."""


class TestServerFSMEndpoints:
    """Tests for FSM launch, visualization, and preset endpoints."""

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)


class TestServerInstanceEndpoints:
    """Tests for instance management endpoints."""

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)


class TestServerConfigEndpoints:
    """Tests for config and info endpoints."""

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)


_UI_SETTINGS = {
    "refresh_interval": 2.0,
    "max_events": 2000,
    "max_log_lines": 10000,
    "log_level": "DEBUG",
    "show_internal_keys": True,
    "auto_scroll_logs": False,
}


class TestConfigPostMerges:
    """``POST /api/config`` applies the fields the body sends over the live
    config and refuses an unknown key (plan 9283c1fd step 1, B2)."""

    def _client(self, **config):
        configure(manager=InstanceManager(config=MonitorConfig(**config)))
        return TestClient(app)

    def teardown_method(self):
        configure(manager=InstanceManager())

    def test_an_empty_body_changes_nothing(self):
        client = self._client(max_instances=5, max_running_agents=2)
        before = client.get("/api/config").json()

        assert client.post("/api/config", json={}).status_code == 200

        assert client.get("/api/config").json() == before


class TestLogsLevelIsValidated:
    """``GET /api/logs?level=`` takes a name of ``LOG_LEVELS`` (any case, blanks
    around it stripped); anything else is 422 with no echo (step 1, G8)."""

    def _client(self):
        mgr = InstanceManager()
        configure(manager=mgr)
        for level in ("TRACE", "DEBUG", "INFO", "WARNING", "ERROR"):
            mgr.global_collector.record_log(LogRecord(level=level, message=level))
        return TestClient(app)

    def teardown_method(self):
        configure(manager=InstanceManager())

    def test_the_refusal_does_not_echo_the_value(self):
        client = self._client()

        resp = client.get("/api/logs", params={"level": "zz_secret_level_9"})

        assert resp.status_code == 422
        assert "zz_secret_level_9" not in resp.text.lower()


class TestDashboardConfigEndpoints:
    """Tests for custom dashboard config."""

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)

    def test_dashboard_config_empty_by_default(self):
        resp = self.client.get("/api/dashboard/config")
        assert resp.status_code == 200
        data = resp.json()
        assert data["active"] is False
        assert data["config"] is None

    def test_dashboard_config_empty_panels(self):
        resp = self.client.post(
            "/api/dashboard/config",
            json={"config": {"name": "Empty", "panels": {}, "alerts": {}}},
        )
        assert resp.status_code == 200
        data = self.client.get("/api/dashboard/config").json()
        assert data["active"] is True
        assert len(data["config"]["panels"]) == 0


class TestServerPresetEndpoints:
    """Tests for preset scanning and loading."""

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)


class TestServerErrorHandling:
    """Tests for error responses across endpoints."""

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)

    def test_agent_cancel_not_found(self):
        resp = self.client.post("/api/agent/nonexistent/cancel")
        assert resp.status_code == 404

    def test_builder_delete_nonexistent(self):
        resp = self.client.delete("/api/builder/nonexistent")
        assert resp.status_code == 200
        assert resp.json()["deleted"] is False


class TestActivityEndpoint:
    """Tests for the unified /api/activity endpoint."""

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)

    def test_activity_empty(self):
        resp = self.client.get("/api/activity")
        assert resp.status_code == 200
        assert resp.json() == []


class TestServerHygiene:
    """server/ hygiene (plan Steps 1,3,5)."""

    def setup_method(self):
        configure()
        self.client = TestClient(app)

    def test_unknown_instance_is_404(self):
        resp = self.client.get("/api/agent/does-not-exist/status")
        assert resp.status_code == 404


class TestApiKeyGate:
    """F2 — optional API-key gate on mutating monitor routes (D-008)."""

    def teardown_method(self):
        # Ensure no test in this class leaves _api_key set for later tests.
        configure(manager=InstanceManager())

    def test_non_ascii_api_key_header_returns_401_not_500(self):
        """D-020: a malformed/non-ASCII X-API-Key header must 401, never 500.

        Pre-fix, `hmac.compare_digest(token, _api_key)` compared two `str`
        objects directly; CPython's str overload of compare_digest raises
        `TypeError: comparing strings with non-ASCII characters is not
        supported` whenever either operand contains a non-ASCII character,
        turning an unauthenticated, attacker-controlled header into an
        unhandled 500 instead of the expected 401.

        httpx/TestClient refuse to even construct a request carrying a
        non-ASCII header value (`UnicodeEncodeError` at the client), so this
        can only be reached by building the ASGI `Request` directly — the
        same technique the adversarial review used to first find the bug.
        """
        from starlette.requests import Request

        import fsm_llm_monitor.server.application as server_module

        configure(manager=InstanceManager(), api_key="s3cr3t")
        scope = {
            "type": "http",
            "headers": [(b"x-api-key", bytes([0xC3, 0xA9, 0xC3, 0xA9]))],
        }
        req = Request(scope=scope)
        with pytest.raises(HTTPException) as excinfo:
            server_module._require_api_key(req)
        assert excinfo.value.status_code == 401

    def test_empty_env_api_key_still_means_unset(self, monkeypatch):
        """D-006: FSM_LLM_MONITOR_API_KEY="" keeps its unset meaning (no auth)."""
        from fsm_llm_monitor.server import application as server_module

        monkeypatch.setenv("FSM_LLM_MONITOR_API_KEY", "")
        configure(manager=InstanceManager())
        assert server_module._api_key is None
        client = TestClient(app)
        assert client.delete("/api/dashboard/config").status_code == 200


class TestDashboardWebsocketRedaction:
    """The dashboard push must not send an arbitrary object's __str__ to the
    browser: a context value whose repr carries a secret would be broadcast to
    every connected viewer.
    """

    def test_server_uses_the_shared_redacting_hook(self):
        import re

        from tests.test_fsm_llm_monitor.support import server_modules

        # the server is a package: read every module, never the facade alone
        source = "\n".join(server_modules().values())
        assert "default=redacting_json_default" in source
        # A call site, not the anchor comment that names the old hook.
        assert re.search(r"default=str[,)\s]", source) is None

    def test_payload_with_a_leaky_object_is_redacted(self):
        import json

        from fsm_llm.context.filtering import redacting_json_default

        class Leaky:
            def __str__(self):
                return "api_key=sk-secret"

        payload = {"instances": [{"context": {"creds": Leaky()}}]}
        text = json.dumps(payload, default=redacting_json_default)
        assert "sk-secret" not in text
        assert "<redacted:Leaky>" in text
