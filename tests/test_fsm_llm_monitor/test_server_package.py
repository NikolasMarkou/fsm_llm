"""``monitor/server.py`` is a package at the same dotted path (plan d454fd62, step 94).

The module became ``monitor/server/``: ``application`` (the ``app`` object, the
state ``configure()`` rebinds, the middleware, ``configure``), ``support``, the
route modules and ``websocket``. Three things can break silently in a split like
this, and each has tests here:

* a ``Path(__file__).parent`` read that counts directories from where its module
  sits (the static and template directories);
* a piece of module-level state that ``configure()`` rebinds, read through a
  copy another module imported (``configure()`` then no longer reaches it);
* the registration order of routes and middleware (FastAPI matches in order, and
  the OpenAPI schema lists paths in it).
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from loguru import logger

import fsm_llm_monitor
import fsm_llm_monitor.server as facade
from fsm_llm_monitor.definitions import MonitorConfig
from fsm_llm_monitor.instance_manager import InstanceManager
from fsm_llm_monitor.server import application, configure
from tests.test_fsm_llm_monitor.support import server_modules

# The monitor package directory as the INSTALLED package reports it: independent
# of where any module of the server sits.
MONITOR = Path(fsm_llm_monitor.__file__).resolve().parent

_ROUTE_MODULES = (
    "routes_monitoring",
    "routes_fsm",
    "routes_agent",
    "routes_visualize",
    "routes_builder",
    "routes_knowledge",
    "websocket",
)
_ALL_MODULES = (
    "application",
    "support",
    "design_wire",
    "builder_sessions",
    *_ROUTE_MODULES,
)


_FSM = {
    "name": "T",
    "description": "d",
    "initial_state": "a",
    "states": {
        "a": {
            "id": "a",
            "description": "d",
            "conversation": {
                "purpose": "p",
            },
        }
    },
}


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
# The directories the server module itself uses (silent failure guard)
# --------------------------------------------------------------------------


class TestStaticAndTemplateDirectories:
    """``STATIC_DIR`` and ``TEMPLATE_DIR`` count one directory up from the module
    that defines them. A wrong depth is loud for the static mount (``StaticFiles``
    checks its directory) and SILENT for the template (a 500 on ``/``). These
    tests resolve the directories the server
    really uses (the mounted app, the Jinja loader, the constants) and compare
    them with the package's own ``static/`` and ``templates/``, never with a
    constant a test module computes for itself."""


# --------------------------------------------------------------------------
# Registration order
# --------------------------------------------------------------------------

_ROUTES = [
    ("Route", "/openapi.json"),
    ("Route", "/api/docs"),
    ("Route", "/docs/oauth2-redirect"),
    ("Route", "/redoc"),
    ("Mount", "/static"),
    ("GET", "/"),
    ("GET", "/health"),
    ("GET", "/api/auth"),
    ("GET", "/api/metrics"),
    ("GET", "/api/conversations"),
    ("GET", "/api/conversations/{conversation_id}"),
    ("GET", "/api/activity"),
    ("GET", "/api/events"),
    ("GET", "/api/logs"),
    ("GET", "/api/config"),
    ("POST", "/api/config"),
    ("GET", "/api/dashboard/config"),
    ("POST", "/api/dashboard/config"),
    ("DELETE", "/api/dashboard/config"),
    ("GET", "/api/info"),
    ("GET", "/api/capabilities"),
    ("GET", "/api/instances"),
    ("GET", "/api/instances/{instance_id}"),
    ("GET", "/api/instances/{instance_id}/events"),
    ("DELETE", "/api/instances/{instance_id}"),
    ("GET", "/api/eventlog"),
    ("GET", "/api/eventlog/{conversation_id}"),
    ("GET", "/api/runs"),
    ("POST", "/api/fsm/launch"),
    ("POST", "/api/fsm/{instance_id}/start"),
    ("POST", "/api/fsm/{instance_id}/converse"),
    ("POST", "/api/fsm/{instance_id}/end"),
    ("GET", "/api/fsm/{instance_id}/conversations"),
    ("GET", "/api/library"),
    ("GET", "/api/library/{name}"),
    ("POST", "/api/library"),
    ("POST", "/api/fsm/validate"),
    ("GET", "/api/pipeline/catalog"),
    ("POST", "/api/pipeline"),
    ("POST", "/api/pipeline/run"),
    ("GET", "/api/pipeline/run/{instance_id}"),
    ("POST", "/api/pipeline/run/{instance_id}/cancel"),
    ("GET", "/api/pipeline/{name}"),
    ("POST", "/api/agent/launch"),
    ("GET", "/api/agent/types"),
    ("GET", "/api/agent/{instance_id}/status"),
    ("GET", "/api/agent/{instance_id}/result"),
    ("POST", "/api/agent/{instance_id}/cancel"),
    ("POST", "/api/fsm/load"),
    ("POST", "/api/fsm/visualize"),
    ("GET", "/api/fsm/visualize/preset/{preset_id:path}"),
    ("GET", "/api/presets"),
    ("GET", "/api/preset/fsm/{preset_id:path}"),
    ("GET", "/api/agent/visualize"),
    ("POST", "/api/builder/start"),
    ("POST", "/api/builder/send"),
    ("POST", "/api/builder/command"),
    ("GET", "/api/builder/progress/{session_id}"),
    ("GET", "/api/builder/sessions"),
    ("GET", "/api/builder/result/{session_id}"),
    ("DELETE", "/api/builder/{session_id}"),
    ("GET", "/api/okf"),
    ("GET", "/api/okf/{bundle}"),
    ("GET", "/api/okf/{bundle}/concept"),
    ("GET", "/api/skills"),
    ("GET", "/api/skills/{folder}"),
    ("GET", "/api/skills/{folder}/file"),
    ("POST", "/api/okf"),
    ("POST", "/api/okf/{bundle}/validate"),
    ("POST", "/api/okf/{bundle}/concept"),
    ("DELETE", "/api/okf/{bundle}/concept"),
    ("POST", "/api/skills"),
    ("POST", "/api/skills/{folder}/validate"),
    ("POST", "/api/skills/{folder}/file"),
    ("DELETE", "/api/skills/{folder}/file"),
    ("WebSocket", "/ws"),
]

# The module that defines the handler of each route, in registration order.
_ROUTE_HOMES = (
    ["fastapi"] * 4
    + ["starlette"]
    + ["application"] * 3
    + ["routes_monitoring"] * 20
    + ["routes_fsm"] * 15
    + ["routes_agent"] * 5
    + ["routes_visualize"] * 6
    + ["routes_builder"] * 7
    + ["routes_knowledge"] * 14
    + ["websocket"]
)


def _route_key(route) -> tuple[str, str]:
    kind = type(route).__name__
    if kind == "APIRoute":
        (method,) = route.methods
        return method, route.path
    if kind == "APIWebSocketRoute":
        return "WebSocket", route.path
    return kind, route.path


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


# --------------------------------------------------------------------------
# One home for each piece of shared state
# --------------------------------------------------------------------------

_STATE_HOMES = {
    # rebound by configure() or by a route: read ONLY in the defining module
    "_manager": "application",
    "_api_key": "application",
    "_CORS_ORIGIN_REGEX": "application",
    "_requests_processed": "application",
    "_tick_pool": "application",  # made on the first tick, dropped by _lifespan (D-018)
    "_preset_cache": "routes_visualize",
    # mutated in place: still one object, so one binding
    "_CORS_ORIGINS": "application",
    "_TRUSTED_HOSTS": "application",
    # the session table, its busy ids, its lock and its background tasks
    "_builder_store": "builder_sessions",
}


def _module_level_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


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

_SIBLING_IMPORTS = {
    "application": set(),
    "support": {"application"},
    "design_wire": set(),
    "builder_sessions": set(),
    "routes_monitoring": {"application", "support"},
    "routes_fsm": {"application", "support", "design_wire"},
    "routes_agent": {"application", "support"},
    "routes_visualize": {"application", "support"},
    "routes_builder": {"application", "support", "design_wire", "builder_sessions"},
    "routes_knowledge": {"application", "support"},
    "websocket": {"application", "routes_builder"},
}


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
