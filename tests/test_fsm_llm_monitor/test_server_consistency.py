"""
Server consistency fixes of plan 5980fbb7 step 17: visualize routes without a
prior ``get_manager()``, security headers on guard refusals, workflow launch
off the event loop, failures logged on the monitoring routes, a lean ``/ws``
tick, the ``fsm-llm-monitor`` Ctrl-C code, and the two SPA pins that have no
JS harness (4403 close, ``highlightText`` inside entities).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from fsm_llm.constants import CLI_EXIT_INTERRUPTED
from fsm_llm.monitor import server as server_module
from fsm_llm.monitor.collector import EventCollector
from fsm_llm.monitor.constants import MAX_REQUEST_BODY_BYTES
from fsm_llm.monitor.definitions import (
    DashboardConfig,
    InstanceInfo,
    MonitorConfig,
    MonitorEvent,
)
from fsm_llm.monitor.exceptions import MetricCollectionError
from fsm_llm.monitor.instance_manager import InstanceManager
from fsm_llm.monitor.instance_manager.managed import ManagedAgent
from fsm_llm.monitor.server import app, application, configure, routes_builder, support
from tests.test_fsm_llm_monitor.support import _manager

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
    """F-MS-03: the pattern flows load on first use, not on the first
    ``get_manager()`` call (``uvicorn fsm_llm.monitor.server:app`` never
    calls ``configure()``)."""

    @pytest.mark.parametrize(
        "url",
        [
            "/api/agent/visualize?agent_type=react",
            "/api/workflow/visualize?workflow_id=order_processing",
        ],
    )
    def test_first_request_finds_the_flow(self, url, monkeypatch):
        client, _ = _client()
        monkeypatch.setattr(application, "_flows", {})
        resp = client.get(url)
        assert resp.status_code == 200, resp.text
        assert resp.json()["nodes"]

    def test_visualize_payload_carries_no_server_layout(self):
        client, _ = _client()
        data = client.get("/api/agent/visualize?agent_type=react").json()
        assert set(data) == {"fsm", "nodes", "edges"}
        assert all("x" not in n and "y" not in n for n in data["nodes"])
        wf = client.get("/api/workflow/visualize?workflow_id=order_processing").json()
        assert set(wf) == {"info", "nodes", "edges"}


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

    def test_bad_host(self):
        client, _ = _client()
        resp = client.get("/health", headers={"Host": "attacker.example"})
        assert resp.status_code == 400
        self._assert_headers(resp)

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


class TestWorkflowLaunchStaysOffTheLoop:
    """F-MS-10: ``launch_workflow`` evicts finished instances (a thread join,
    an ``API.close``), so it runs in a worker like the other launch routes."""

    def test_launch_workflow_runs_in_a_worker_thread(self):
        client, mgr = _client()
        seen: dict[str, bool] = {}

        def fake_launch(**_kw):
            try:
                asyncio.get_running_loop()
                seen["on_loop"] = True
            except RuntimeError:
                seen["on_loop"] = False
            info = InstanceInfo(instance_id="wf1", instance_type="workflow")
            return SimpleNamespace(
                instance_id="wf1", workflow_id="w", to_info=lambda: info
            )

        async def fake_start(*_a, **_kw):
            return "run-1"

        mgr.launch_workflow = fake_launch  # type: ignore[method-assign]
        mgr.start_workflow_instance = fake_start  # type: ignore[method-assign]
        resp = client.post("/api/workflow/launch", json={"preset_id": "demo_linear"})
        assert resp.status_code == 200, resp.text
        assert resp.json()["workflow_instance_id"] == "run-1"
        assert seen == {"on_loop": False}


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
    (no per-workflow status build, no agent logs, no ``log_count``, no
    dashboard config body)."""

    def _first_tick(self, client):
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "auth", "api_key": ""}))
            return ws.receive_json()

    def test_no_dead_fields(self):
        client, _ = _client()
        data = self._first_tick(client)
        assert data["type"] == "metrics"
        assert "log_count" not in data
        assert "dashboard_config" not in data

    def test_running_workflows_are_ids_and_cost_no_status_build(self):
        client, mgr = _client()
        info = InstanceInfo(
            instance_id="wf1", instance_type="workflow", status="running"
        )
        mgr.list_instances = lambda *a, **k: [info]  # type: ignore[method-assign]
        mgr.get_workflow_instances = mock.Mock(  # type: ignore[method-assign]
            side_effect=AssertionError("per-workflow status built on the tick")
        )
        data = self._first_tick(client)
        assert data["workflow_updates"] == ["wf1"]

    def test_running_agents_ship_a_summary_not_the_log(self):
        client, mgr = _client()
        inst = ManagedAgent(instance_id="ag1", agent_type="react", task="t")
        inst.conversation_log = [{"type": "start"}, {"type": "context", "data": {}}]
        collector = EventCollector()
        collector.record_event(
            MonitorEvent(event_type="state_transition", target_state="think")
        )
        with mgr._lock:
            mgr._instances["ag1"] = inst
            mgr._collectors["ag1"] = collector
        update = self._first_tick(client)["agent_updates"]["ag1"]
        assert "conversation_log" not in update
        assert update["log_entries"] == 2
        assert update["iteration_count"] == 1
        assert update["current_state"] == "think"

    def test_dashboard_config_change_ships_a_version_only(self):
        client, mgr = _client()
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "auth", "api_key": ""}))
            ws.receive_json()
            mgr.dashboard_config = DashboardConfig(name="custom")
            for _ in range(5):
                data = ws.receive_json()
                if "dashboard_config_version" in data:
                    break
            else:
                pytest.fail("dashboard_config_version never pushed")
        assert data["dashboard_config_version"] == mgr.dashboard_config_version
        assert "dashboard_config" not in data


class TestMonitorCliExit:
    """F-MS-13: Ctrl-C ends ``fsm-llm-monitor`` with 130 like every other CLI
    (``uvicorn.run`` swallows ``KeyboardInterrupt`` and exits 0)."""

    def test_ctrl_c_exits_130(self, monkeypatch):
        import uvicorn

        from fsm_llm.monitor import __main__ as monitor_main

        monkeypatch.setattr(sys, "argv", ["fsm-llm-monitor", "--no-browser"])
        monkeypatch.setattr(
            uvicorn.Server, "run", mock.Mock(side_effect=KeyboardInterrupt)
        )
        with pytest.raises(SystemExit) as exc:
            monitor_main.main_cli()
        assert exc.value.code == CLI_EXIT_INTERRUPTED


class TestStaticPins:
    """No JS harness: pin SPA behaviour on the static files."""

    def test_ws_client_stops_on_4403_like_4401(self):
        ws_js = (STATIC / "services" / "ws.js").read_text(encoding="utf-8")
        assert f"= {application._WS_CLOSE_FORBIDDEN};" in ws_js
        assert f"= {application._WS_CLOSE_UNAUTHORIZED};" in ws_js
        assert "WS_FORBIDDEN" in ws_js.split("ws.onclose", 1)[1]

    def test_ws_client_reads_only_what_the_server_sends(self):
        ws_js = (STATIC / "services" / "ws.js").read_text(encoding="utf-8")
        assert "dashboard_config_version" in ws_js
        for dead in ("log_count", "state.agentUpdates", "state.workflowUpdates"):
            assert dead not in ws_js

    @pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
    @pytest.mark.parametrize(
        ("text", "query", "expected"),
        [
            ("a & b", "amp", "a &amp; b"),
            ("x < y", "lt", "x &lt; y"),
            ("it's", "39", "it&#39;s"),
            ("Error: boom", "err", '<span class="search-highlight">Err</span>or: boom'),
            ("a & b", "&", 'a <span class="search-highlight">&amp;</span> b'),
            ("a<b", "<", 'a<span class="search-highlight">&lt;</span>b'),
        ],
    )
    def test_highlight_text_does_not_match_inside_entities(self, text, query, expected):
        dom = (STATIC / "utils" / "dom.js").as_uri()
        script = (
            f"import({json.dumps(dom)}).then(m => "
            f"process.stdout.write(m.highlightText({json.dumps(text)}, "
            f"{json.dumps(query)})))"
        )
        proc = subprocess.run(
            ["node", "-e", script], capture_output=True, text=True, timeout=60
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout == expected

    @pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
    @pytest.mark.parametrize(
        "path", sorted(p.relative_to(STATIC).as_posix() for p in STATIC.rglob("*.js"))
    )
    def test_every_static_module_parses(self, path):
        proc = subprocess.run(
            ["node", "--check", str(STATIC / path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr

    @pytest.mark.parametrize(
        "path", sorted(p.relative_to(STATIC).as_posix() for p in STATIC.rglob("*.js"))
    )
    def test_every_named_import_is_exported_by_its_module(self, path):
        """The un-exports and moves of F-MS-16/17 must not strand an importer."""
        source = (STATIC / path).read_text(encoding="utf-8")
        for names, module in re.findall(
            r"import\s*\{([^}]*)\}\s*from\s*'([^']+)'", source
        ):
            target = (STATIC / path).parent / module
            text = target.read_text(encoding="utf-8")
            exported = set(
                re.findall(
                    r"export\s+(?:async\s+)?(?:function|const|let|class)\s+([\w$]+)",
                    text,
                )
            )
            for group in re.findall(r"export\s*\{([^}]*)\}", text):
                exported |= {n.split(" as ")[-1].strip() for n in group.split(",")}
            wanted = {n.split(" as ")[0].strip() for n in names.split(",") if n.strip()}
            assert wanted <= exported, (path, module, wanted - exported)

    @pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
    def test_pager_is_one_helper_with_the_old_markup(self):
        dom = (STATIC / "utils" / "dom.js").as_uri()
        script = (
            f"import({json.dumps(dom)}).then(m => {{"
            "const one = {style: {}}, two = {style: {}};"
            "m.renderPagination(one, 0, 1, 'x-page');"
            "m.renderPagination(two, 1, 3, 'inst-page');"
            "process.stdout.write(JSON.stringify([one, two]));})"
        )
        proc = subprocess.run(
            ["node", "-e", script], capture_output=True, text=True, timeout=60
        )
        assert proc.returncode == 0, proc.stderr
        one, two = json.loads(proc.stdout)
        assert one == {"style": {"display": "none"}}
        assert two["style"] == {"display": "flex"}
        assert two["innerHTML"] == (
            '<button class="btn btn-sm" data-action="inst-page-prev">&laquo; Prev</button>'
            '<span class="pagination-info">Page 2 of 3</span>'
            '<button class="btn btn-sm" data-action="inst-page-next">Next &raquo;</button>'
        )


_UTF8_SCRIPT = """
import json
from pathlib import Path
from fsm_llm.monitor.server import application, routes_visualize
from fsm_llm.monitor.instance_manager import InstanceManager, find_examples_dir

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
assert application._load_flows()["workflows"]
print("OK")
"""


class TestPresetJsonIsReadAsUtf8:
    """F-MI-12 / F-MS-01: presets and flows.json decode as UTF-8 whatever the
    locale says."""

    def test_presets_load_under_an_ascii_locale(self):
        env = dict(
            os.environ,
            PYTHONUTF8="0",
            PYTHONCOERCECLOCALE="0",
            LC_ALL="C",
            LANG="C",
        )
        proc = subprocess.run(
            [sys.executable, "-c", _UTF8_SCRIPT],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        assert "OK" in proc.stdout


class TestPresetListOrder:
    """O4 of plan 9283c1fd: the files of one example directory are listed in
    name order, whatever order the filesystem returns them in."""

    def test_the_files_of_a_directory_are_listed_by_name(self, tmp_path):
        from pathlib import Path

        from fsm_llm.monitor.server import routes_visualize

        for name in ("b.json", "a.json", "c.json"):
            folder = tmp_path / "basic" / "demo"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text('{"description": "d"}', encoding="utf-8")
        real_glob = Path.glob

        def reverse_glob(self, pattern):
            return iter(sorted(real_glob(self, pattern), reverse=True))

        with (
            mock.patch.object(routes_visualize, "find_examples_dir", lambda: tmp_path),
            mock.patch.object(Path, "glob", reverse_glob),
        ):
            listed = routes_visualize._scan_fsm_presets()["fsm"]

        assert [p["id"] for p in listed] == [
            "basic/demo/a.json",
            "basic/demo/b.json",
            "basic/demo/c.json",
        ]


class TestRouteLaunchedWorkflowIsStopped:
    """REVIEW-C1: ``POST /api/workflow/launch`` runs ``launch_workflow`` in a
    worker thread, where no loop is running; the engine still lives on the
    server loop, so end_instance and close must stop it there."""

    @staticmethod
    def _launch(client, mgr):
        r = client.post(
            "/api/workflow/launch",
            json={"preset_id": mgr.get_workflow_presets()[0]["id"]},
        )
        assert r.status_code == 200, r.text
        inst = mgr._instances[r.json()["instance_id"]]
        stopped: list[int] = []
        original = inst.engine.close

        async def _spy() -> None:
            stopped.append(1)
            await original()

        inst.engine.close = _spy
        return inst, stopped

    @staticmethod
    def _wait(stopped: list[int], timing_factor: float) -> None:
        import time

        deadline = time.monotonic() + 2 * timing_factor
        while not stopped and time.monotonic() < deadline:
            time.sleep(0.02)

    def test_end_instance_stops_the_engine(self, timing_factor):
        from fastapi.testclient import TestClient

        from fsm_llm.monitor import server

        mgr = _manager()
        server.configure(manager=mgr)
        with TestClient(server.app) as client:
            inst, stopped = self._launch(client, mgr)
            assert inst.loop is not None
            r = client.delete(f"/api/instances/{inst.instance_id}")
            assert r.status_code == 200, r.text
            self._wait(stopped, timing_factor)
        assert stopped == [1]

    def test_close_stops_the_engine(self, timing_factor):
        from fastapi.testclient import TestClient

        from fsm_llm.monitor import server

        mgr = _manager()
        server.configure(manager=mgr)
        with TestClient(server.app) as client:
            _inst, stopped = self._launch(client, mgr)
            mgr.close()
            self._wait(stopped, timing_factor)
        assert stopped == [1]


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

    def test_the_app_pulls_at_most_the_cap_and_one_chunk(self):
        _client()
        cap_chunks = MAX_REQUEST_BODY_BYTES // len(_CHUNK)

        status, headers, calls = asyncio.run(_drive_raw(chunks=1024))

        assert status == 413
        assert b"content-security-policy" in {k.lower() for k in headers}
        assert calls <= cap_chunks + 2

    def test_a_wrong_key_with_a_chunked_body_is_still_413_first(self):
        client, _ = _client()
        configure(manager=InstanceManager(), api_key="right")
        wrong = {**_JSON, "X-API-Key": "wrong"}

        # the gate is armed: a small body with the wrong key is 401
        small = client.post("/api/workflow/launch", json={}, headers=wrong)
        assert small.status_code == 401
        # a body over the cap is refused before the key is looked at
        big = client.post("/api/workflow/launch", content=_chunks(32), headers=wrong)
        assert big.status_code == 413

    def test_a_small_chunked_body_is_replayed_whole(self):
        client, _ = _client()

        def small():
            yield b"{"
            yield b"}"

        resp = client.post("/api/config", content=small(), headers=_JSON)

        assert resp.status_code == 200, resp.text
        assert resp.json() == {"status": "ok"}

    def test_a_body_at_the_cap_passes(self):
        client, _ = _client()
        cap = MAX_REQUEST_BODY_BYTES
        padding = b" " * (cap - 2)

        def at_cap():
            yield b"{"
            yield padding
            yield b"}"

        resp = client.post("/api/config", content=at_cap(), headers=_JSON)

        assert resp.status_code == 200, resp.text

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

    def test_lifespan_exit_ends_the_live_conversations(self, monkeypatch):
        from fsm_llm.monitor.instance_manager.handlers import monitor_handlers_on
        from tests.test_fsm_llm_monitor import test_instance_manager as helpers

        mgr, inst, _conv = helpers.TestDestroyClosesBeforeUnregister()._live_manager(
            monkeypatch
        )
        configure(manager=mgr)
        collector = mgr.global_collector

        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            assert collector.get_metrics().active_conversations == 1
            assert monitor_handlers_on(inst.api, collector)

        assert collector.get_metrics().active_conversations == 0
        assert inst.api.list_active_conversations() == []
        assert monitor_handlers_on(inst.api, collector) == []

    def test_leaving_the_lifespan_after_a_manual_close_stops_the_engine_once(self):
        mgr = _manager()
        api = mock.MagicMock()
        api.list_active_conversations.return_value = []
        from fsm_llm.monitor.instance_manager.managed import ManagedFSM

        mgr._instances["f1"] = ManagedFSM(instance_id="f1", api=api)
        configure(manager=mgr)

        with TestClient(app):
            mgr.close()

        api.close.assert_called_once_with()
