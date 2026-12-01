"""Plan bae35b90 completion fix 9.1 (D-018): the ``/ws`` tick gather has its own small pool.

``asyncio.to_thread`` puts the gather on the loop's default executor, which about thirty other
call sites (a converse, a builder send) hold for minutes, so with enough of them in flight every
client's tick queued and the dashboard stopped updating. The gather now runs on a lazily made
``ThreadPoolExecutor`` named ``monitor-ws-tick``, shut down with the app.

Doubles only: no model, no network.
"""

from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from fsm_llm.monitor.server import app, configure
from fsm_llm.monitor.server import application as application_module
from fsm_llm.monitor.server import websocket as websocket_module
from tests.test_fsm_llm_monitor.support import _manager

pytestmark = pytest.mark.usefixtures("reset_app")


def _client() -> tuple[TestClient, object]:
    mgr = _manager(refresh_interval=0.5)
    configure(manager=mgr)
    return TestClient(app), mgr


def _first_tick(client: TestClient) -> dict:
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "auth", "api_key": ""}))
        return ws.receive_json()


class TestTickThreadIdentity:
    def test_the_gather_runs_on_a_monitor_ws_tick_thread(self):
        client, mgr = _client()
        names: list[str] = []
        real = mgr.list_instances  # type: ignore[attr-defined]

        def probe(*a, **k):
            names.append(threading.current_thread().name)
            return real(*a, **k)

        mgr.list_instances = probe  # type: ignore[attr-defined]
        data = _first_tick(client)
        assert data["type"] == "metrics"
        assert names and all(n.startswith("monitor-ws-tick") for n in names), names

    def test_the_pool_is_small_and_one_per_process(self):
        application_module._shutdown_tick_executor()
        pool = application_module._tick_executor()
        assert isinstance(pool, ThreadPoolExecutor)
        assert pool._max_workers == 2  # type: ignore[attr-defined]
        assert application_module._tick_executor() is pool


class TestTickPoolIsLazyAndShutDown:
    def test_no_pool_before_the_first_tick(self):
        application_module._shutdown_tick_executor()
        assert application_module._tick_pool is None

    def test_a_second_shutdown_is_harmless(self):
        application_module._shutdown_tick_executor()
        application_module._shutdown_tick_executor()
        assert application_module._tick_pool is None

    def test_the_app_shutdown_closes_the_pool_and_a_later_run_makes_a_fresh_one(self):
        client, _ = _client()
        with client:
            _first_tick(client)
            pool = application_module._tick_pool
            assert pool is not None
        assert application_module._tick_pool is None
        assert pool._shutdown  # type: ignore[attr-defined]
        assert application_module._tick_executor() is not pool
        application_module._shutdown_tick_executor()


class TestASaturatedDefaultPoolDoesNotStallATick:
    def test_the_async_gather_finishes_while_the_default_executor_is_blocked(self):
        _, mgr = _client()
        release = threading.Event()

        async def run() -> dict:
            loop = asyncio.get_running_loop()
            loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
            blocker = loop.run_in_executor(None, release.wait)
            try:
                data, _, _ = await asyncio.wait_for(
                    websocket_module._gather_tick_async(mgr, 0, 0),  # type: ignore[arg-type]
                    timeout=10,
                )
                return data
            finally:
                release.set()
                await blocker

        assert asyncio.run(run())["type"] == "metrics"

    def test_an_endpoint_tick_arrives_while_the_default_executor_is_blocked(
        self, monkeypatch
    ):
        client, _ = _client()
        release = threading.Event()
        real_get_manager = websocket_module.get_manager
        saturated: list[bool] = []

        def get_manager_and_saturate():
            # Called on the endpoint's loop: block its default executor once.
            if not saturated:
                saturated.append(True)
                loop = asyncio.get_running_loop()
                loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
                loop.run_in_executor(None, release.wait)
            return real_get_manager()

        monkeypatch.setattr(websocket_module, "get_manager", get_manager_and_saturate)
        received: list[dict] = []
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "auth", "api_key": ""}))
            reader = threading.Thread(
                target=lambda: received.append(ws.receive_json()), daemon=True
            )
            reader.start()
            reader.join(10)
            arrived_while_blocked = bool(received)
            release.set()
            reader.join(10)
        assert saturated == [True]
        assert arrived_while_blocked
        assert received[0]["type"] == "metrics"
