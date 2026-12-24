"""``monitor/server.py`` is a package at the same dotted path."""

from __future__ import annotations

import os
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from loguru import logger

import fsm_llm_monitor.server as facade
from fsm_llm_monitor.definitions import MonitorConfig
from fsm_llm_monitor.instance_manager import InstanceManager
from fsm_llm_monitor.server import application, configure
from tests.test_fsm_llm_monitor.support import server_modules


@pytest.fixture(autouse=True)
def _reset_key():
    yield
    with mock.patch.dict(os.environ, {"FSM_LLM_MONITOR_API_KEY": ""}):
        configure(manager=InstanceManager())


def _client(api_key: str | None = None, manager=None) -> TestClient:
    mgr = manager or InstanceManager(config=MonitorConfig(refresh_interval=0.5))
    configure(manager=mgr, api_key=api_key)
    return TestClient(facade.app)


# --------------------------------------------------------------------------
# Registration order
# --------------------------------------------------------------------------

# The module that defines the handler of each route, in registration order.
_ROUTE_HOMES = (
    ["fastapi"] * 4
    + ["starlette"]
    + ["application"] * 3
    + ["routes_monitoring"] * 17
    + ["routes_fsm"] * 15
    + ["routes_agent"] * 5
    + ["routes_visualize"] * 6
    + ["routes_builder"] * 7
    + ["routes_knowledge"] * 14
    + ["websocket"]
)


class TestRegistrationOrder:
    """FastAPI matches routes in registration order and ``app.openapi()`` lists
    paths in it; middleware wraps in the reverse of its registration order. The
    old single module registered them in file order; the package imports its
    modules in that order."""

    def test_each_module_registers_its_own_contiguous_block(self):
        homes = [
            (getattr(r, "endpoint", None) or r.app).__module__.rpartition(".")[2]
            if type(r).__name__ in {"APIRoute", "APIWebSocketRoute"}
            else "fastapi"
            if type(r).__name__ == "Route"
            else "starlette"
            for r in facade.app.routes
        ]
        assert homes == _ROUTE_HOMES


# What a server with a key still answers without one: the page's own bootstrap, the shipped
# presets and the drawing of a definition the caller sent. No run data and no write.
_OPEN_API_ROUTES = {
    ("GET", "/api/auth"),
    ("GET", "/api/metrics"),
    ("GET", "/api/config"),
    ("GET", "/api/info"),
    ("POST", "/api/fsm/load"),
    ("POST", "/api/fsm/visualize"),
    ("GET", "/api/fsm/visualize/preset/{preset_id:path}"),
    ("GET", "/api/presets"),
    ("GET", "/api/preset/fsm/{preset_id:path}"),
}


def test_every_api_route_but_the_open_ones_needs_the_key():
    client = _client(api_key="k")
    routes = {
        (method, route.path)
        for route in facade.app.routes
        if route.path.startswith("/api/") and hasattr(route, "dependencies")
        for method in route.methods
    }
    assert _OPEN_API_ROUTES < routes
    for method, path in sorted(routes - _OPEN_API_ROUTES):
        for headers in ({}, {"X-API-Key": "wrong"}):
            answer = client.request(method, path, headers=headers)
            assert answer.status_code == 401, (method, path)


# --------------------------------------------------------------------------
# One home for each piece of shared state
# --------------------------------------------------------------------------


class TestSharedStateHasOneHome:
    def test_the_builder_lock_is_created_once_and_kept(self):
        # a lock made anew on every call would guard nothing
        from fsm_llm_monitor.server import builder_sessions

        store = builder_sessions._builder_store
        store._lock = None
        try:
            first = store.lock()
            assert store._lock is first
            assert store.lock() is first
        finally:
            store._lock = None


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------


class TestServerPackageLayout:
    def test_no_module_is_over_the_size_limit(self):
        for module, text in server_modules().items():
            assert len(text.splitlines()) <= 800, module

    def test_a_log_record_is_named_after_the_module_that_logs_it(self):
        records: list[tuple[str, str, str]] = []
        logger.enable("fsm_llm")
        sink = logger.add(
            lambda m: records.append(
                (m.record["name"], m.record["module"], m.record["message"])
            ),
            level="DEBUG",
            format="{message}",
        )
        try:
            # application: re-configuring without a key clears a previous one
            configure(manager=InstanceManager(), api_key="k")
            with mock.patch.dict(os.environ, {"FSM_LLM_MONITOR_API_KEY": ""}):
                configure(manager=application._manager)
            # support: an unmapped failure is logged by the error mapping
            mgr = mock.MagicMock(spec=InstanceManager)
            mgr.get_agent_status.side_effect = RuntimeError("boom")
            resp = _client(manager=mgr).get("/api/agent/a1/status")
            assert resp.status_code == 500
            assert resp.json() == {"detail": "Internal server error"}
        finally:
            logger.remove(sink)
        by_message = {m: (n, mod) for n, mod, m in records}
        cleared = next(v for k, v in by_message.items() if "is being cleared" in k)
        assert cleared == ("fsm_llm_monitor.server.application", "application")
        failed = next(v for k, v in by_message.items() if k.startswith("Failed to get"))
        assert failed == ("fsm_llm_monitor.server.support", "support")
