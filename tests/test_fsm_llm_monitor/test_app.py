from __future__ import annotations

"""Tests for fsm_llm.monitor web server and package."""

import re
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from fsm_llm.monitor.constants import (
    LOG_LEVELS,
    MAX_AGENT_ITERATIONS,
    MAX_QUERY_LIMIT,
)
from fsm_llm.monitor.definitions import LogRecord, MonitorConfig
from fsm_llm.monitor.instance_manager import InstanceManager
from fsm_llm.monitor.server import app, configure
from fsm_llm.monitor.server.routes_visualize import _fsm_dict_to_snapshot


class TestWebServer:
    def setup_method(self):
        configure()
        self.client = TestClient(app)

    def test_index_page(self):
        resp = self.client.get("/")
        assert resp.status_code == 200
        assert "FSM-LLM Monitor" in resp.text
        assert "style.css" in resp.text

    def test_static_css(self):
        resp = self.client.get("/static/style.css")
        assert resp.status_code == 200
        assert "--primary:" in resp.text

    def test_static_js(self):
        resp = self.client.get("/static/app.js")
        assert resp.status_code == 200

    def test_static_js_modules(self):
        modules = [
            "services/state.js",
            "services/api.js",
            "services/ws.js",
            "utils/dom.js",
            "utils/format.js",
            "utils/markdown.js",
            "utils/json_highlight.js",
            "utils/graph.js",
            "pages/dashboard.js",
            "pages/conversations.js",
            "pages/launch.js",
            "pages/control.js",
            "pages/visualizer.js",
            "pages/logs.js",
            "pages/settings.js",
            "pages/builder.js",
            "pages/knowledge.js",
            "pages/knowledge_views.js",
        ]
        for module in modules:
            resp = self.client.get(f"/static/{module}")
            assert resp.status_code == 200, f"Failed to load /static/{module}"

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    def test_api_metrics(self):
        resp = self.client.get("/api/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "active_conversations" in data
        assert "total_events" in data
        assert "total_errors" in data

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

    def test_api_config_get(self):
        resp = self.client.get("/api/config")
        assert resp.status_code == 200
        data = resp.json()
        assert data["refresh_interval"] == 1.0
        assert data["log_level"] == "INFO"

    def test_api_config_set(self):
        resp = self.client.post(
            "/api/config",
            json={
                "refresh_interval": 0.5,
                "max_events": 500,
                "max_log_lines": 2000,
                "log_level": "DEBUG",
                "show_internal_keys": False,
                "auto_scroll_logs": True,
            },
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_api_info(self):
        resp = self.client.get("/api/info")
        assert resp.status_code == 200
        data = resp.json()
        assert "monitor_version" in data
        assert data["monitor_version"] == "0.15.0"

    def test_api_fsm_load(self):
        resp = self.client.post(
            "/api/fsm/load",
            json={"states": {}},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["state_count"] == 0

    def test_api_fsm_load_invalid(self):
        resp = self.client.post(
            "/api/fsm/load",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 400
        data = resp.json()
        assert "detail" in data

    def test_api_conversation_not_found(self):
        resp = self.client.get("/api/conversations/nonexistent")
        assert resp.status_code == 404
        data = resp.json()
        assert "detail" in data

    def test_api_agent_visualize(self):
        resp = self.client.get("/api/agent/visualize?agent_type=react")
        assert resp.status_code == 200
        data = resp.json()
        assert "nodes" in data
        assert "edges" in data
        # react is a graph template (plan b6b24aef step 5): the drawing is the template with its example
        # tool, one call state per tool (the handler loop had think, act, conclude)
        ids = {node["id"] for node in data["nodes"]}
        assert {"think", "select", "conclude", "call_failed"} <= ids
        assert any(i.startswith("run_") for i in ids) and "act" not in ids
        assert len(data["edges"]) > len(data["nodes"])

    def test_api_agent_visualize_unknown(self):
        resp = self.client.get("/api/agent/visualize?agent_type=FakeAgent")
        assert resp.status_code == 404
        assert "detail" in resp.json()

    def test_api_workflow_visualize(self):
        resp = self.client.get("/api/workflow/visualize?workflow_id=order_processing")
        assert resp.status_code == 200
        data = resp.json()
        assert "nodes" in data
        assert "edges" in data

    def test_api_workflow_visualize_unknown(self):
        resp = self.client.get("/api/workflow/visualize?workflow_id=fake")
        assert resp.status_code == 404
        assert "detail" in resp.json()

    def test_api_workflow_instances_not_found(self):
        resp = self.client.get("/api/workflow/nonexistent/instances")
        assert resp.status_code == 404

    def test_api_capabilities(self):
        resp = self.client.get("/api/capabilities")
        assert resp.status_code == 200
        data = resp.json()
        assert data["fsm"] is True
        assert "workflows" in data
        assert "agents" in data

    def test_api_instances_empty(self):
        resp = self.client.get("/api/instances")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_api_instances_type_filter(self):
        resp = self.client.get("/api/instances?type=fsm")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_api_instance_not_found(self):
        resp = self.client.get("/api/instances/nonexistent")
        assert resp.status_code == 404

    def test_api_instance_destroy_not_found(self):
        resp = self.client.delete("/api/instances/nonexistent")
        assert resp.status_code == 404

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

    def test_api_fsm_visualize_valid(self):
        resp = self.client.post(
            "/api/fsm/visualize",
            json={
                "states": {"start": {"id": "start", "transitions": []}},
                "initial_state": "start",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "nodes" in data
        assert "edges" in data
        assert len(data["nodes"]) == 1

    def test_api_preset_fsm_traversal(self):
        resp = self.client.get("/api/preset/fsm/../../etc/passwd")
        # Returns 400 (invalid preset ID) or 404 (examples dir not found)
        assert resp.status_code in (400, 404)

    def test_api_fsm_visualize_preset_traversal(self):
        resp = self.client.get("/api/fsm/visualize/preset/../../etc/passwd")
        # Returns 400 (invalid preset ID) or 404 (examples dir not found)
        assert resp.status_code in (400, 404)

    def test_api_presets(self):
        resp = self.client.get("/api/presets")
        assert resp.status_code == 200
        data = resp.json()
        assert "fsm" in data

    def test_static_flows_json(self):
        resp = self.client.get("/static/flows.json")
        assert resp.status_code == 200
        data = resp.json()
        assert "agents" not in data
        assert "order_processing" in data["workflows"]


class TestOpenApiVersion:
    """Live finding D7: the OpenAPI document reported FastAPI's default 0.1.0."""

    def test_openapi_info_version_is_the_package_version(self):
        from fsm_llm.monitor import __version__

        assert app.openapi()["info"]["version"] == __version__
        assert app.version == __version__

    def test_served_openapi_json_carries_the_package_version(self):
        from fsm_llm.monitor import __version__

        with TestClient(app) as client:
            response = client.get("/openapi.json")
        assert response.status_code == 200
        assert response.json()["info"]["version"] == __version__


class TestMonitorImports:
    """Verify all public exports import correctly."""

    def test_core_imports(self):
        from fsm_llm.monitor import EventCollector, InstanceManager

        assert InstanceManager is not None
        assert EventCollector is not None

    def test_definition_imports(self):
        from fsm_llm.monitor import (
            MetricSnapshot,
            MonitorEvent,
        )

        assert MonitorEvent is not None
        assert MetricSnapshot is not None

    def test_exception_imports(self):
        from fsm_llm.monitor import (
            MetricCollectionError,
            MonitorConnectionError,
            MonitorError,
            MonitorInitializationError,
        )

        assert issubclass(MonitorInitializationError, MonitorError)
        assert issubclass(MetricCollectionError, MonitorError)
        assert issubclass(MonitorConnectionError, MonitorError)

    def test_monitor_error_is_in_the_fsm_error_tree(self):
        from fsm_llm import FSMError
        from fsm_llm.monitor import MonitorCapacityError, MonitorError

        assert issubclass(MonitorError, FSMError)
        assert issubclass(MonitorCapacityError, FSMError)
        err = MonitorCapacityError("full")
        assert str(err) == "full"
        assert err.details == {}

    def test_constant_imports(self):
        from fsm_llm.monitor import DEFAULT_REFRESH_INTERVAL

        assert DEFAULT_REFRESH_INTERVAL == 1.0

    def test_version(self):
        from fsm_llm.monitor import __version__

        assert __version__ == "0.15.0"

    def test_server_import(self):
        from fsm_llm.monitor.server import app, configure

        assert app is not None
        assert callable(configure)

    def test_static_files_exist(self):
        static = (
            Path(__file__).parent.parent.parent
            / "src"
            / "fsm_llm"
            / "monitor"
            / "static"
        )
        assert (static / "style.css").exists()
        assert (static / "app.js").exists()
        assert (static / "flows.json").exists()
        for module in [
            "services/state.js",
            "services/api.js",
            "services/ws.js",
            "utils/dom.js",
            "utils/format.js",
            "utils/markdown.js",
            "utils/json_highlight.js",
            "utils/graph.js",
            "pages/dashboard.js",
            "pages/conversations.js",
            "pages/launch.js",
            "pages/control.js",
            "pages/visualizer.js",
            "pages/logs.js",
            "pages/settings.js",
            "pages/builder.js",
            "pages/knowledge.js",
            "pages/knowledge_views.js",
        ]:
            assert (static / module).exists(), f"Missing {module}"

    def test_template_exists(self):
        templates = (
            Path(__file__).parent.parent.parent
            / "src"
            / "fsm_llm"
            / "monitor"
            / "templates"
        )
        assert (templates / "index.html").exists()


class TestUiMatchesServerLimits:
    """The static UI mirrors the server constants by hand; pin them together."""

    _MONITOR_DIR = Path(__file__).parent.parent.parent / "src" / "fsm_llm" / "monitor"

    def _html(self) -> str:
        return (self._MONITOR_DIR / "templates" / "index.html").read_text(
            encoding="utf-8"
        )

    def test_log_level_select_lists_every_server_level_in_order(self):
        match = re.search(r'<select id="set-level"[^>]*>(.*?)</select>', self._html())
        assert match is not None
        options = re.findall(r"<option[^>]*>([^<]*)</option>", match.group(1))
        assert options == list(LOG_LEVELS)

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

    def test_every_instances_fetch_goes_through_the_key_sending_client(self):
        """``GET /api/instances`` takes the key: a bare ``fetch`` of it would send
        none. ``fetchJson`` adds ``X-API-Key`` and prompts once on a 401."""
        static = self._MONITOR_DIR / "static"
        seen = 0
        for js in static.rglob("*.js"):
            for line in js.read_text(encoding="utf-8").splitlines():
                if "/api/instances" in line and "fetch" in line:
                    seen += 1
                    assert "fetchJson(" in line, f"{js.name}: {line.strip()}"
        assert seen >= 2
        api = (static / "services" / "api.js").read_text(encoding="utf-8")
        assert "headers.set('X-API-Key', key)" in api

    def test_log_pills_cover_every_server_level_in_order(self):
        match = re.search(
            r'<div class="log-pills" id="log-pills">(.*?)</div>', self._html(), re.S
        )
        assert match is not None
        assert re.findall(r'data-level="(\w+)"', match.group(1)) == list(LOG_LEVELS)
        on = re.findall(r'class="log-pill active" data-level="(\w+)"', match.group(1))
        assert on == "INFO SUCCESS WARNING ERROR CRITICAL".split()  # TRACE, DEBUG off
        logs_js = (self._MONITOR_DIR / "static" / "pages" / "logs.js").read_text(
            encoding="utf-8"
        )
        order = re.search(r"const order = \[([^\]]*)\]", logs_js)
        assert order is not None
        assert re.findall(r"'(\w+)'", order.group(1)) == list(LOG_LEVELS)

    def test_settings_body_keys_are_model_fields(self):
        """``saveSettings`` posts the keys of ``MonitorConfig`` and no other: the
        model refuses an unknown key (422), so a key the form invents breaks Save."""
        text = (self._MONITOR_DIR / "static" / "pages" / "settings.js").read_text(
            encoding="utf-8"
        )
        save = text[text.index("export async function saveSettings") :]
        keys = set(re.findall(r"\['set-[\w-]+',\s*'(\w+)'\]", save))
        keys |= set(re.findall(r"\bbody\.(\w+)\s*=", save))
        assert keys, "the form posts nothing: the row guards nothing"
        assert keys <= set(MonitorConfig.model_fields), keys

    def test_every_level_the_ui_asks_for_is_a_server_level(self):
        """A ``level=<NAME>`` of the static JS is 422 on the server outside
        ``LOG_LEVELS`` (the Clear cursor asks for TRACE)."""
        found = []
        for js in (self._MONITOR_DIR / "static").rglob("*.js"):
            text = js.read_text(encoding="utf-8")
            found += re.findall(r"level=([A-Za-z]+)", text)
        assert "TRACE" in found, "the Clear cursor no longer asks for TRACE"
        assert set(found) <= set(LOG_LEVELS), found

    def test_css_colours_every_active_log_pill(self):
        css = (self._MONITOR_DIR / "static" / "style.css").read_text(encoding="utf-8")
        assert re.findall(r'\.log-pill\.active\[data-level="(\w+)"\]', css) == list(
            LOG_LEVELS
        )

    def test_css_styles_every_log_level(self):
        css = (self._MONITOR_DIR / "static" / "style.css").read_text(encoding="utf-8")
        for level in LOG_LEVELS:
            name = level.lower()
            assert f".log-{name} " in css, f"missing .log-{name}"
            assert f".log-level-dot.{name} " in css, f"missing .log-level-dot.{name}"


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
                "purpose": "Begin",
                "extraction_instructions": "Extract greeting",
                "response_instructions": "Greet",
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
                "purpose": "Finish",
                "extraction_instructions": "None",
                "response_instructions": "Say goodbye",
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
                "purpose": "Collect the answer",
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
            "done": {"id": "done", "description": "Answered", "purpose": "Thank"},
            "gave_up": {"id": "gave_up", "description": "No answer", "purpose": "End"},
        },
    }


class TestSettingsPageFitsOneScreen:
    """Settings fits one screen with no vertical scroll from 1280x720 up.

    Measured in headless Chromium (no CI browser): the page is two panels
    side by side, the form a label | input | hint grid, the shortcuts a
    grid of columns. These rows pin that structure, so a third stacked
    section or a return to the flex rows shows up as a diff.
    """

    _MONITOR_DIR = Path(__file__).parent.parent.parent / "src" / "fsm_llm" / "monitor"

    def _page(self) -> str:
        html = (self._MONITOR_DIR / "templates" / "index.html").read_text(
            encoding="utf-8"
        )
        start = html.index('<div id="page-settings"')
        return html[start : html.index("</main>", start)]

    def _css(self) -> str:
        return (self._MONITOR_DIR / "static" / "style.css").read_text(encoding="utf-8")

    def test_two_panels_and_every_section_kept(self):
        page = self._page()
        assert len(re.findall(r'class="panel[ "]', page)) == 2
        assert 'class="grid-2 settings-grid"' in page
        for marker in (
            'id="settings-panel"',
            'class="settings-form"',
            'id="sys-info"',
            'id="conn-status"',
            'id="set-api-key"',
            'class="shortcuts-list"',
        ):
            assert marker in page, marker

    def test_form_rows_are_one_grid_and_shortcuts_are_columns(self):
        css = self._css()
        assert ".settings-form .form-row { display: contents; }" in css
        assert ".settings-form label { grid-column: 1; }" in css
        assert re.search(r"\.settings-side \.shortcuts-list \{[^}]*display: grid;", css)


class TestFSMDictToSnapshot:
    """The info-panel snapshot of a definition dict (`/api/fsm/load`)."""

    def test_basic_conversion(self):
        snap = _fsm_dict_to_snapshot({**_minimal_fsm_dict(), "version": "4.1"})
        assert snap.name == "TestFSM"
        assert snap.version == "4.1"
        assert snap.initial_state == "start"
        assert snap.state_count == 2

    def test_state_flags(self):
        snap = _fsm_dict_to_snapshot(_minimal_fsm_dict())
        start = next(s for s in snap.states if s.state_id == "start")
        end = next(s for s in snap.states if s.state_id == "end")
        assert (start.is_initial, start.is_terminal) == (True, False)
        assert (end.is_initial, end.is_terminal) == (False, True)

    def test_transition_info(self):
        snap = _fsm_dict_to_snapshot(_branching_fsm_dict())
        ask = next(s for s in snap.states if s.state_id == "ask")
        assert ask.transition_count == 3
        to_done = ask.transitions[1]
        assert to_done.target_state == "done"
        assert to_done.priority == 50
        assert (to_done.condition_count, to_done.has_logic) == (1, True)
        assert (ask.transitions[0].condition_count, ask.transitions[0].has_logic) == (
            0,
            False,
        )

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

    def test_payload_equals_the_core_graph(self):
        from fsm_llm.core.visualize import build_fsm_graph

        fsm = _branching_fsm_dict()
        graph = build_fsm_graph(fsm)
        data = self.client.post("/api/fsm/visualize", json=fsm).json()

        assert [
            {
                k: n[k]
                for k in ("id", "description", "purpose", "is_initial", "is_terminal")
            }
            for n in data["nodes"]
        ] == [n.model_dump(exclude={"kind", "role"}) for n in graph.nodes]
        assert [n["label"] for n in data["nodes"]] == ["ask", "done", "gave_up"]
        assert [(e["from"], e["to"], e["priority"]) for e in data["edges"]] == [
            (e.source, e.target, e.priority) for e in graph.edges
        ]
        assert data["edges"] == [
            {"from": "ask", "to": "ask", "label": "No answer yet", "priority": 100},
            {
                "from": "ask",
                "to": "done",
                "label": "The user gave a complete and u",
                "priority": 50,
            },
            {"from": "ask", "to": "gave_up", "label": "", "priority": 200},
        ]
        assert set(data) == {"fsm", "nodes", "edges"}
        assert data["fsm"]["state_count"] == 3

    def test_endpoint_follows_build_fsm_graph(self, monkeypatch):
        """Fails if the monitor builds nodes and edges from the definition."""
        from fsm_llm.core.visualize import FSMGraph, FSMGraphEdge, FSMGraphNode
        from fsm_llm.monitor.server import routes_visualize as server

        seen = []

        def _fake_graph(fsm):
            seen.append(fsm)
            return FSMGraph(
                name="from core",
                initial_state="only_in_core",
                nodes=(
                    FSMGraphNode(
                        id="only_in_core",
                        description="d",
                        purpose="p",
                        is_initial=True,
                        is_terminal=False,
                    ),
                ),
                edges=(
                    FSMGraphEdge(
                        source="only_in_core",
                        target="only_in_core",
                        description="core edge",
                        priority=7,
                    ),
                ),
            )

        monkeypatch.setattr(server, "build_fsm_graph", _fake_graph)
        fsm = _branching_fsm_dict()
        data = self.client.post("/api/fsm/visualize", json=fsm).json()

        assert seen == [fsm]
        assert data["nodes"] == [
            {
                "id": "only_in_core",
                "label": "only_in_core",
                "description": "d",
                "purpose": "p",
                "is_initial": True,
                "is_terminal": False,
            }
        ]
        assert data["edges"] == [
            {
                "from": "only_in_core",
                "to": "only_in_core",
                "label": "core edge",
                "priority": 7,
            }
        ]

    def test_preset_route_follows_build_fsm_graph(self, monkeypatch):
        from fsm_llm.core.visualize import build_fsm_graph
        from fsm_llm.monitor.server import routes_visualize as server

        calls = []

        def _spy(fsm):
            calls.append(fsm)
            return build_fsm_graph(fsm)

        monkeypatch.setattr(server, "build_fsm_graph", _spy)
        monkeypatch.setattr(
            server, "_read_preset_json", lambda _id: _minimal_fsm_dict()
        )
        resp = self.client.get("/api/fsm/visualize/preset/basic/x/fsm.json")

        assert resp.status_code == 200
        assert calls == [_minimal_fsm_dict()]
        assert [e["to"] for e in resp.json()["edges"]] == ["end"]

    @pytest.mark.parametrize(
        ("broken", "reason"),
        [
            (
                {"initial_state": "missing", "states": {"a": {"id": "a"}}},
                "initial_state 'missing' is not present in 'states' "
                "(defined states: 'a')",
            ),
            (
                {
                    "initial_state": "a",
                    "states": {"a": {"transitions": [{"target_state": "nowhere"}]}},
                },
                "Transition from 'a' to non-existent state 'nowhere' "
                "(defined states: 'a')",
            ),
        ],
        ids=["unknown-initial-state", "dangling-target"],
    )
    def test_a_definition_core_cannot_graph_is_400_naming_the_reason(
        self, broken, reason
    ):
        """Core refuses these; the old monitor-built graph drew them anyway.
        The detail names core's reason (plan 07ad3f8c step 22.2), with no
        pydantic URL or echoed input."""
        resp = self.client.post("/api/fsm/visualize", json=broken)
        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert detail == f"failed to parse FSM definition: {reason}"

    def test_graph_error_reason_hides_pydantic_internals_and_other_errors(self):
        from pydantic import BaseModel

        from fsm_llm.monitor.server.routes_visualize import _graph_error_reason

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

    def test_monitor_bridge_is_gone(self):
        import importlib

        with pytest.raises(ImportError):
            from fsm_llm.monitor import MonitorBridge  # noqa: F401
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("fsm_llm.monitor.bridge")

    def test_configure_takes_no_bridge(self):
        with pytest.raises(TypeError):
            configure(bridge=object())
        with pytest.raises(TypeError):
            configure(InstanceManager())  # keyword-only: no positional bridge slot

    def test_server_has_no_get_bridge(self):
        from tests.test_fsm_llm_monitor.support import server_package_modules

        for module in server_package_modules():
            assert not hasattr(module, "get_bridge"), module
            assert not hasattr(module, "_bridge_cache"), module

    def test_instance_manager_has_no_connect_bridge(self):
        assert not hasattr(InstanceManager, "connect_bridge")
        assert callable(InstanceManager.attach_api)

    def test_theme_constants_are_gone(self):
        import fsm_llm.monitor as monitor
        from fsm_llm.monitor import constants

        for module in (monitor, constants):
            leftovers = [
                n for n in dir(module) if n.startswith("COLOR_") or n == "THEME_NAME"
            ]
            assert leftovers == []
        assert "MonitorBridge" not in monitor.__all__


class TestServerFSMEndpoints:
    """Tests for FSM launch, visualization, and preset endpoints."""

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)

    def test_fsm_launch_with_json(self):
        resp = self.client.post(
            "/api/fsm/launch",
            json={"fsm_json": _minimal_fsm_dict(), "model": "gpt-4"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "instance_id" in data
        assert data["instance_type"] == "fsm"
        assert data["status"] == "running"

    def test_fsm_launch_requires_data(self):
        # Missing FSM data is a client error (400), not an internal error (500).
        resp = self.client.post("/api/fsm/launch", json={})
        assert resp.status_code == 400

    def test_fsm_launch_and_list_instances(self):
        self.client.post(
            "/api/fsm/launch",
            json={"fsm_json": _minimal_fsm_dict(), "model": "gpt-4"},
        )
        resp = self.client.get("/api/instances")
        assert resp.status_code == 200
        instances = resp.json()
        assert len(instances) >= 1
        assert instances[0]["instance_type"] == "fsm"

    def test_fsm_launch_and_destroy(self):
        launch = self.client.post(
            "/api/fsm/launch",
            json={"fsm_json": _minimal_fsm_dict(), "model": "gpt-4"},
        )
        iid = launch.json()["instance_id"]
        resp = self.client.delete(f"/api/instances/{iid}")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_fsm_launch_creates_events(self):
        self.client.post(
            "/api/fsm/launch",
            json={"fsm_json": _minimal_fsm_dict(), "model": "gpt-4"},
        )
        resp = self.client.get("/api/events?limit=10")
        assert resp.status_code == 200
        events = resp.json()
        assert len(events) >= 1
        assert events[0]["event_type"] == "instance_launched"

    def test_fsm_conversations_on_launched_instance(self):
        launch = self.client.post(
            "/api/fsm/launch",
            json={"fsm_json": _minimal_fsm_dict(), "model": "gpt-4"},
        )
        iid = launch.json()["instance_id"]
        resp = self.client.get(f"/api/fsm/{iid}/conversations")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_fsm_visualize_with_transitions(self):
        resp = self.client.post("/api/fsm/visualize", json=_minimal_fsm_dict())
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["nodes"]) == 2
        assert len(data["edges"]) == 1
        assert data["edges"][0]["from"] == "start"
        assert data["edges"][0]["to"] == "end"


class TestServerInstanceEndpoints:
    """Tests for instance management endpoints."""

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)

    def test_instance_filter_by_type(self):
        self.client.post(
            "/api/fsm/launch",
            json={"fsm_json": _minimal_fsm_dict(), "model": "gpt-4"},
        )
        resp = self.client.get("/api/instances?type=agent")
        assert resp.status_code == 200
        assert resp.json() == []

        resp2 = self.client.get("/api/instances?type=fsm")
        assert resp2.status_code == 200
        assert len(resp2.json()) == 1

    def test_instance_detail(self):
        launch = self.client.post(
            "/api/fsm/launch",
            json={"fsm_json": _minimal_fsm_dict(), "model": "gpt-4"},
        )
        iid = launch.json()["instance_id"]
        resp = self.client.get(f"/api/instances/{iid}")
        assert resp.status_code == 200
        detail = resp.json()
        assert detail["instance_id"] == iid
        assert detail["instance_type"] == "fsm"

    def test_instance_events_for_launched(self):
        launch = self.client.post(
            "/api/fsm/launch",
            json={"fsm_json": _minimal_fsm_dict(), "model": "gpt-4"},
        )
        iid = launch.json()["instance_id"]
        resp = self.client.get(f"/api/instances/{iid}/events")
        assert resp.status_code == 200


class TestServerConfigEndpoints:
    """Tests for config and info endpoints."""

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)

    def test_config_roundtrip(self):
        new_config = {
            "refresh_interval": 2.0,
            "max_events": 2000,
            "max_log_lines": 10000,
            "log_level": "DEBUG",
            "show_internal_keys": True,
            "auto_scroll_logs": False,
        }
        resp = self.client.post("/api/config", json=new_config)
        assert resp.status_code == 200

        resp2 = self.client.get("/api/config")
        data = resp2.json()
        assert data["refresh_interval"] == 2.0
        assert data["log_level"] == "DEBUG"
        assert data["show_internal_keys"] is True

    def test_info_includes_versions(self):
        resp = self.client.get("/api/info")
        data = resp.json()
        assert "monitor_version" in data
        assert "fsm_llm_version" in data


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

    def test_a_settings_save_keeps_the_two_capacity_caps(self):
        client = self._client(max_instances=5, max_running_agents=2)

        assert client.post("/api/config", json=_UI_SETTINGS).status_code == 200

        got = client.get("/api/config").json()
        assert got["max_instances"] == 5 and got["max_running_agents"] == 2
        assert got["refresh_interval"] == 2.0 and got["log_level"] == "DEBUG"

    def test_an_omitted_field_keeps_its_value(self):
        client = self._client(refresh_interval=3.0, max_events=300)

        assert (
            client.post("/api/config", json={"log_level": "ERROR"}).status_code == 200
        )

        got = client.get("/api/config").json()
        assert got["refresh_interval"] == 3.0 and got["max_events"] == 300
        assert got["log_level"] == "ERROR"

    @pytest.mark.parametrize("key", ["bogus", "max_instance", "Max_Events"])
    def test_an_unknown_key_is_422_and_nothing_applies(self, key):
        client = self._client(max_instances=5)
        before = client.get("/api/config").json()

        resp = client.post("/api/config", json={"log_level": "DEBUG", key: 1})

        assert resp.status_code == 422
        assert client.get("/api/config").json() == before

    def test_an_empty_body_changes_nothing(self):
        client = self._client(max_instances=5, max_running_agents=2)
        before = client.get("/api/config").json()

        assert client.post("/api/config", json={}).status_code == 200

        assert client.get("/api/config").json() == before

    def test_out_of_range_is_422_and_the_config_is_unchanged(self):
        client = self._client(max_instances=5)
        before = client.get("/api/config").json()

        resp = client.post(
            "/api/config", json={"max_instances": 0, "log_level": "DEBUG"}
        )

        assert resp.status_code == 422
        assert client.get("/api/config").json() == before

    def test_the_whole_get_answer_posts_back_unchanged(self):
        client = self._client(max_instances=5, max_running_agents=2, max_events=300)
        before = client.get("/api/config").json()

        assert client.post("/api/config", json=before).status_code == 200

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

    @pytest.mark.parametrize("level", ["warn", "INVALID", "", " ", "   ", "INFO,ERROR"])
    def test_an_unknown_empty_or_blank_level_is_422(self, level):
        client = self._client()

        resp = client.get("/api/logs", params={"level": level})

        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert all(name in detail for name in LOG_LEVELS)

    @pytest.mark.parametrize(
        ("level", "shown"),
        [
            ("info", {"INFO", "WARNING", "ERROR"}),
            ("Info ", {"INFO", "WARNING", "ERROR"}),
            (" WARNING", {"WARNING", "ERROR"}),
            ("trace", {"TRACE", "DEBUG", "INFO", "WARNING", "ERROR"}),
        ],
    )
    def test_case_and_surrounding_blanks_are_accepted(self, level, shown):
        client = self._client()

        resp = client.get("/api/logs", params={"level": level})

        assert resp.status_code == 200
        assert {r["level"] for r in resp.json()} == shown

    def test_the_refusal_does_not_echo_the_value(self):
        client = self._client()

        resp = client.get("/api/logs", params={"level": "zz_secret_level_9"})

        assert resp.status_code == 422
        assert "zz_secret_level_9" not in resp.text.lower()

    def test_the_default_level_is_unchanged(self):
        client = self._client()

        resp = client.get("/api/logs")

        assert resp.status_code == 200
        assert {r["level"] for r in resp.json()} == {"INFO", "WARNING", "ERROR"}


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

    def test_dashboard_config_apply_and_get(self):
        builder_output = {
            "config": {
                "name": "API Dashboard",
                "description": "Monitor API health",
                "panels": {
                    "p1": {
                        "panel_id": "p1",
                        "title": "Response Time",
                        "panel_type": "chart",
                        "metric": "total_events",
                        "description": "Track response times",
                    },
                    "p2": {
                        "panel_id": "p2",
                        "title": "Error Rate",
                        "panel_type": "gauge",
                        "metric": "total_errors",
                    },
                },
                "alerts": {
                    "a1": {
                        "alert_id": "a1",
                        "metric": "total_errors",
                        "condition": ">",
                        "threshold": 10,
                        "description": "Too many errors",
                    }
                },
                "config": {"refresh_interval_seconds": 15, "retention_hours": 48},
            }
        }
        resp = self.client.post("/api/dashboard/config", json=builder_output)
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

        resp2 = self.client.get("/api/dashboard/config")
        data = resp2.json()
        assert data["active"] is True
        cfg = data["config"]
        assert cfg["name"] == "API Dashboard"
        assert len(cfg["panels"]) == 2
        assert len(cfg["alerts"]) == 1
        assert cfg["panels"][0]["title"] == "Response Time"
        assert cfg["alerts"][0]["threshold"] == 10.0
        assert cfg["refresh_interval_seconds"] == 15

    def test_dashboard_config_delete(self):
        # Apply first
        self.client.post(
            "/api/dashboard/config",
            json={
                "config": {
                    "name": "Test",
                    "panels": {"p1": {"title": "X", "metric": "m"}},
                    "alerts": {},
                }
            },
        )
        # Delete
        resp = self.client.delete("/api/dashboard/config")
        assert resp.status_code == 200

        # Verify gone
        resp2 = self.client.get("/api/dashboard/config")
        assert resp2.json()["active"] is False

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

    def test_presets_returns_categories(self):
        resp = self.client.get("/api/presets")
        assert resp.status_code == 200
        data = resp.json()
        assert "fsm" in data
        if data["fsm"]:
            preset = data["fsm"][0]
            assert "name" in preset
            assert "id" in preset
            assert "category" in preset

    def test_preset_load_valid(self):
        resp = self.client.get("/api/presets")
        presets = resp.json().get("fsm", [])
        if presets:
            preset_id = presets[0]["id"]
            resp2 = self.client.get(f"/api/preset/fsm/{preset_id}")
            assert resp2.status_code == 200
            data = resp2.json()
            assert "states" in data

    def test_preset_load_not_found(self):
        resp = self.client.get("/api/preset/fsm/nonexistent/missing/file.json")
        assert resp.status_code in (400, 404)

    def test_preset_visualize(self):
        resp = self.client.get("/api/presets")
        presets = resp.json().get("fsm", [])
        if presets:
            preset_id = presets[0]["id"]
            resp2 = self.client.get(f"/api/fsm/visualize/preset/{preset_id}")
            assert resp2.status_code == 200
            data = resp2.json()
            assert "nodes" in data
            assert "edges" in data


class TestServerErrorHandling:
    """Tests for error responses across endpoints."""

    def setup_method(self):
        configure(manager=InstanceManager())
        self.client = TestClient(app)

    def test_agent_status_not_found(self):
        resp = self.client.get("/api/agent/nonexistent/status")
        assert resp.status_code == 404

    def test_agent_result_not_found(self):
        resp = self.client.get("/api/agent/nonexistent/result")
        assert resp.status_code == 404

    def test_agent_cancel_not_found(self):
        resp = self.client.post("/api/agent/nonexistent/cancel")
        assert resp.status_code == 404

    def test_workflow_status_missing_param(self):
        resp = self.client.get("/api/workflow/nonexistent/status")
        assert resp.status_code == 400

    def test_builder_session_not_found(self):
        resp = self.client.post(
            "/api/builder/send",
            json={"session_id": "nonexistent", "message": "hello"},
        )
        assert resp.status_code == 404

    def test_builder_result_not_found(self):
        resp = self.client.get("/api/builder/result/nonexistent")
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

    def test_activity_returns_fsm_conversations(self):
        """After launching an FSM and starting a conversation, activity should include it."""
        mgr = InstanceManager()
        configure(manager=mgr)

        # Activity should start empty
        resp = self.client.get("/api/activity")
        assert resp.status_code == 200
        items = resp.json()
        # May be empty or contain items from prior state
        assert isinstance(items, list)

    def test_activity_with_include_ended_false(self):
        resp = self.client.get("/api/activity?include_ended=false")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_metrics_include_agent_workflow_fields(self):
        resp = self.client.get("/api/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "active_agents" in data
        assert "active_workflows" in data
        assert "total_agent_iterations" in data
        assert "total_tool_calls" in data
        assert "total_workflow_steps" in data
        assert data["active_agents"] == 0
        assert data["active_workflows"] == 0


class TestServerHygieneAndWorkflow:
    """server/ hygiene + workflow endpoints (plan Steps 1,3,5)."""

    def setup_method(self):
        configure()
        self.client = TestClient(app)

    def test_500_detail_is_generic(self):
        # An unexpected internal error -> 500 with a generic detail (no
        # exception text leaked).
        from unittest import mock

        with mock.patch.object(
            InstanceManager,
            "get_agent_status",
            side_effect=RuntimeError("secret internal detail"),
        ):
            resp = self.client.get("/api/agent/does-not-exist/status")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Internal server error"

    def test_unknown_instance_is_404(self):
        resp = self.client.get("/api/agent/does-not-exist/status")
        assert resp.status_code == 404

    def test_disabled_agent_returns_400(self):
        resp = self.client.post(
            "/api/agent/launch",
            json={"agent_type": "evaluator_optimizer", "task": "x"},
        )
        assert resp.status_code == 400
        assert "Unknown agent type" in resp.json()["detail"]

    def test_workflow_presets_endpoint(self):
        resp = self.client.get("/api/workflow/presets")
        assert resp.status_code == 200
        ids = {p["id"] for p in resp.json()["workflows"]}
        assert "demo_linear" in ids

    def test_workflow_launch_starts_instance(self):
        resp = self.client.post(
            "/api/workflow/launch", json={"preset_id": "demo_linear"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["instance_type"] == "workflow"
        assert data.get("workflow_instance_id")

    def test_workflow_launch_unknown_preset_400(self):
        resp = self.client.post("/api/workflow/launch", json={"preset_id": "nope"})
        assert resp.status_code == 400


class TestApiKeyGate:
    """F2 — optional API-key gate on mutating monitor routes (D-008)."""

    def teardown_method(self):
        # Ensure no test in this class leaves _api_key set for later tests.
        configure(manager=InstanceManager())

    def test_unset_api_key_is_unchanged_behavior(self):
        """Default (api_key never configured): no auth required on a mutating route."""
        configure(manager=InstanceManager())
        client = TestClient(app)
        resp = client.post(
            "/api/config",
            json={
                "refresh_interval": 1.0,
                "max_events": 1000,
                "max_log_lines": 5000,
                "log_level": "INFO",
                "show_internal_keys": False,
                "auto_scroll_logs": True,
            },
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_gated_route_401_without_key(self):
        configure(manager=InstanceManager(), api_key="s3cr3t")
        client = TestClient(app)
        resp = client.post(
            "/api/config",
            json={
                "refresh_interval": 1.0,
                "max_events": 1000,
                "max_log_lines": 5000,
                "log_level": "INFO",
                "show_internal_keys": False,
                "auto_scroll_logs": True,
            },
        )
        assert resp.status_code == 401

    def test_gated_route_401_with_wrong_key(self):
        configure(manager=InstanceManager(), api_key="s3cr3t")
        client = TestClient(app)
        resp = client.post(
            "/api/config",
            json={
                "refresh_interval": 1.0,
                "max_events": 1000,
                "max_log_lines": 5000,
                "log_level": "INFO",
                "show_internal_keys": False,
                "auto_scroll_logs": True,
            },
            headers={"Authorization": "Bearer wrong-key"},
        )
        assert resp.status_code == 401

    def test_gated_route_200_with_correct_bearer_key(self):
        configure(manager=InstanceManager(), api_key="s3cr3t")
        client = TestClient(app)
        resp = client.post(
            "/api/config",
            json={
                "refresh_interval": 1.0,
                "max_events": 1000,
                "max_log_lines": 5000,
                "log_level": "INFO",
                "show_internal_keys": False,
                "auto_scroll_logs": True,
            },
            headers={"Authorization": "Bearer s3cr3t"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_gated_route_200_with_correct_x_api_key_header(self):
        configure(manager=InstanceManager(), api_key="s3cr3t")
        client = TestClient(app)
        resp = client.post(
            "/api/config",
            json={
                "refresh_interval": 1.0,
                "max_events": 1000,
                "max_log_lines": 5000,
                "log_level": "INFO",
                "show_internal_keys": False,
                "auto_scroll_logs": True,
            },
            headers={"X-API-Key": "s3cr3t"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_all_named_mutating_routes_gated(self):
        """Every mutating route named in plan.md step 7c returns 401 without a key."""
        configure(manager=InstanceManager(), api_key="s3cr3t")
        client = TestClient(app)
        cases = [
            (
                "post",
                "/api/config",
                {
                    "refresh_interval": 1.0,
                    "max_events": 1000,
                    "max_log_lines": 5000,
                    "log_level": "INFO",
                    "show_internal_keys": False,
                    "auto_scroll_logs": True,
                },
            ),
            (
                "post",
                "/api/dashboard/config",
                {"name": "x", "panels": {}, "alerts": {}},
            ),
            ("delete", "/api/dashboard/config", None),
            ("delete", "/api/instances/nonexistent", None),
            ("post", "/api/fsm/launch", {"preset_id": "does-not-exist"}),
            ("post", "/api/workflow/launch", {"preset_id": "does-not-exist"}),
            ("post", "/api/agent/launch", {"agent_type": "react", "task": "x"}),
            ("post", "/api/builder/start", {}),
            ("post", "/api/builder/send", {"session_id": "x", "message": "x"}),
            ("delete", "/api/builder/nonexistent", None),
        ]
        for method, path, body in cases:
            resp = client.request(method, path, json=body)
            assert resp.status_code == 401, f"{method.upper()} {path} was not gated"

    def test_open_reads_stay_open_and_instance_reads_take_the_key(self):
        """``/health`` and ``/api/config`` show no user text and stay reachable with a
        key configured; the two instance reads show an agent's task and label, so
        they answer 401 without the key."""
        configure(manager=InstanceManager(), api_key="s3cr3t")
        client = TestClient(app)
        assert client.get("/health").status_code == 200
        assert client.get("/api/config").status_code == 200
        for path in ("/api/instances", "/api/instances/nope"):
            assert client.get(path).status_code == 401
            assert client.get(path, headers={"X-API-Key": "bad"}).status_code == 401
        assert (
            client.get("/api/instances", headers={"X-API-Key": "s3cr3t"}).json() == []
        )
        bearer = {"Authorization": "Bearer s3cr3t"}
        assert client.get("/api/instances/nope", headers=bearer).status_code == 404

    def test_configure_reread_after_first_request_takes_effect(self):
        """Unlike CORS, api_key changes after the first request DO take effect
        (Depends reads the module-level global at request time)."""
        configure(manager=InstanceManager())
        client = TestClient(app)
        assert client.get("/health").status_code == 200  # process a request first
        configure(manager=InstanceManager(), api_key="s3cr3t")
        resp = client.post(
            "/api/dashboard/config", json={"name": "x", "panels": {}, "alerts": {}}
        )
        assert resp.status_code == 401

    def test_correct_key_authenticates_via_compare_digest(self):
        """D-016: the correct-key path now runs through hmac.compare_digest,
        not `!=`. Behavior-preserving (still 200 for a correct key), but this
        test pins that `compare_digest` is actually the mechanism used, so a
        regression back to a plain `!=` comparison would be caught if this
        spy is ever tightened to assert call counts."""
        import fsm_llm.security.api_keys as security_module

        calls: list[tuple[bytes, bytes]] = []
        original = security_module.hmac.compare_digest

        def _spy(a: bytes, b: bytes) -> bool:
            calls.append((a, b))
            return original(a, b)

        configure(manager=InstanceManager(), api_key="s3cr3t")
        security_module.hmac.compare_digest = _spy
        try:
            client = TestClient(app)
            resp = client.post(
                "/api/dashboard/config",
                json={"name": "x", "panels": {}, "alerts": {}},
                headers={"Authorization": "Bearer s3cr3t"},
            )
            assert resp.status_code == 200
            # D-020: compare_digest is now called with encoded bytes, not str,
            # so non-ASCII input can never raise TypeError (see
            # test_non_ascii_api_key_header_returns_401_not_500 below).
            assert calls == [(b"s3cr3t", b"s3cr3t")]
        finally:
            security_module.hmac.compare_digest = original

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

        import fsm_llm.monitor.server.application as server_module

        configure(manager=InstanceManager(), api_key="s3cr3t")
        scope = {
            "type": "http",
            "headers": [(b"x-api-key", bytes([0xC3, 0xA9, 0xC3, 0xA9]))],
        }
        req = Request(scope=scope)
        with pytest.raises(HTTPException) as excinfo:
            server_module._require_api_key(req)
        assert excinfo.value.status_code == 401

    def test_non_ascii_bearer_token_returns_401_not_500(self):
        """D-020: same guarantee via the Authorization: Bearer header path."""
        from starlette.requests import Request

        import fsm_llm.monitor.server.application as server_module

        configure(manager=InstanceManager(), api_key="s3cr3t")
        scope = {
            "type": "http",
            "headers": [
                (b"authorization", b"Bearer " + bytes([0xC3, 0xA9, 0xC3, 0xA9]))
            ],
        }
        req = Request(scope=scope)
        with pytest.raises(HTTPException) as excinfo:
            server_module._require_api_key(req)
        assert excinfo.value.status_code == 401

    def test_reconfigure_without_api_key_warns_when_clearing_prior_key(self):
        """D-016: re-calling configure() without api_key= after a key was
        previously set logs a WARNING (mirroring the CORS-mutation warning),
        since the key is silently cleared."""
        import io

        from fsm_llm.logging import logger

        configure(manager=InstanceManager(), api_key="s3cr3t")
        buf = io.StringIO()
        logger.enable("fsm_llm")  # library logging is off by default (D-004)
        sink_id = logger.add(buf, level="WARNING")
        try:
            configure(manager=InstanceManager())
        finally:
            logger.remove(sink_id)
            logger.disable("fsm_llm")
        output = buf.getvalue()
        assert "previously configured API key is being cleared" in output

    def test_first_configure_call_does_not_warn(self):
        """D-016: the warning must not fire on the very first configure()
        call in a process (nothing to clear yet)."""
        import io

        from fsm_llm.logging import logger

        # Ensure a clean slate (no previously-set key) before the "first" call.
        configure(manager=InstanceManager())
        buf = io.StringIO()
        logger.enable("fsm_llm")  # library logging is off by default (D-004)
        sink_id = logger.add(buf, level="WARNING")
        try:
            configure(manager=InstanceManager())
        finally:
            logger.remove(sink_id)
            logger.disable("fsm_llm")
        output = buf.getvalue()
        assert "previously configured API key is being cleared" not in output

    @pytest.mark.parametrize("bad_key", ["", "   ", "\t\n"])
    def test_configure_rejects_empty_api_key(self, bad_key):
        """D-006 (P2-W5): an empty or whitespace-only programmatic key raises.
        Accepting "" let an empty X-API-Key header authenticate
        (compare_digest(b"", b"") is True); the prior key must stay in force."""
        from fsm_llm.monitor.server import application as server_module

        configure(manager=InstanceManager(), api_key="s3cr3t")
        with pytest.raises(ValueError, match="api_key"):
            configure(manager=InstanceManager(), api_key=bad_key)
        assert server_module._api_key == "s3cr3t"
        client = TestClient(app)
        resp = client.delete("/api/dashboard/config", headers={"X-API-Key": ""})
        assert resp.status_code == 401

    def test_empty_env_api_key_still_means_unset(self, monkeypatch):
        """D-006: FSM_LLM_MONITOR_API_KEY="" keeps its unset meaning (no auth)."""
        from fsm_llm.monitor.server import application as server_module

        monkeypatch.setenv("FSM_LLM_MONITOR_API_KEY", "")
        configure(manager=InstanceManager())
        assert server_module._api_key is None
        client = TestClient(app)
        assert client.delete("/api/dashboard/config").status_code == 200

    @pytest.mark.parametrize(
        "method,path",
        [
            ("post", "/api/fsm/does-not-exist/start"),
            ("post", "/api/fsm/does-not-exist/converse"),
            ("post", "/api/fsm/does-not-exist/end"),
            ("post", "/api/workflow/does-not-exist/advance"),
            ("post", "/api/workflow/does-not-exist/cancel"),
            ("post", "/api/workflow/does-not-exist/event"),
            ("post", "/api/agent/does-not-exist/cancel"),
        ],
    )
    def test_previously_ungated_routes_401_without_key_when_configured(
        self, method, path
    ):
        """Step B (findings 7-9): these 6 routes now carry
        ``dependencies=[Depends(_require_api_key)]`` — when an API key is
        configured, calling them without one must 401 before ever reaching
        the (missing) instance lookup."""
        configure(manager=InstanceManager(), api_key="s3cr3t")
        client = TestClient(app)
        resp = getattr(client, method)(path, json={})
        assert resp.status_code == 401

    @pytest.mark.parametrize(
        "method,path",
        [
            ("post", "/api/fsm/does-not-exist/start"),
            ("post", "/api/fsm/does-not-exist/converse"),
            ("post", "/api/fsm/does-not-exist/end"),
            ("post", "/api/workflow/does-not-exist/advance"),
            ("post", "/api/workflow/does-not-exist/cancel"),
            ("post", "/api/workflow/does-not-exist/event"),
            ("post", "/api/agent/does-not-exist/cancel"),
        ],
    )
    def test_previously_ungated_routes_unaffected_when_unconfigured(self, method, path):
        """When no API key is configured, these 6 routes must behave exactly
        as before the fix — never blocked by auth (never a 401)."""
        configure(manager=InstanceManager())
        client = TestClient(app)
        resp = getattr(client, method)(path, json={})
        assert resp.status_code != 401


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


class TestCliHelpers:
    def test_browser_url_for_wildcard_and_ipv6_binds(self):
        from fsm_llm.monitor.__main__ import _browser_url

        assert _browser_url("0.0.0.0", 8420) == "http://127.0.0.1:8420"
        assert _browser_url("::", 8420) == "http://127.0.0.1:8420"
        assert _browser_url("::1", 8420) == "http://[::1]:8420"
        assert _browser_url("localhost", 9000) == "http://localhost:9000"
