"""Plan bae35b90 step 8: monitor server A (audit claims, each a row that fails on the parent).

(a) an agent is not marked failed while its thread is being started, and a failed start leaves no
ghost instance; (b) a teardown on a closed loop does not abort ``close()`` and a failure inside
``engine.close()`` is logged; (c) ``definition_json`` beside ``preset_id`` is refused, as beside
``library_name``; (d) ``attach_library`` alone serves ``<library>/executables``.

Doubles only: no model, no network, no real thread of an agent.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fsm_llm.agents.meta_builders.executables import compile_workflow
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.monitor.definitions import StubToolConfig
from fsm_llm.monitor.instance_manager import agent as agent_mod
from fsm_llm.monitor.instance_manager import lifecycle as lifecycle_mod
from fsm_llm.monitor.instance_manager.managed import ManagedWorkflow
from fsm_llm.monitor.server import app, configure
from tests.test_fsm_llm_monitor.support import QuickAgent, _manager

pytestmark = pytest.mark.usefixtures("reset_app")

_STUB = StubToolConfig(name="lookup", description="A stub.", stub_response="R")


def _launch(mgr):
    return mgr.launch_agent("react", "t", tools_config=[_STUB])


@pytest.fixture(autouse=True)
def _model(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "stub/double")
    monkeypatch.setattr(agent_mod, "create_agent", lambda *_a, **_k: QuickAgent())


class _SlowStartThread:
    """A thread double whose ``start`` blocks on an event: the window of the launch race."""

    entered = threading.Event()
    release = threading.Event()

    def __init__(self, target=None, args=(), name=None, daemon=None, **_kw):
        self._alive = False

    def start(self) -> None:
        type(self).entered.set()
        assert type(self).release.wait(10)
        self._alive = True

    def is_alive(self) -> bool:
        return self._alive

    def join(self, timeout=None) -> None:
        return None


class _FailingStartThread(_SlowStartThread):
    def start(self) -> None:
        raise RuntimeError("can't start new thread")


class TestAgentLaunchRace:
    def test_a_poll_while_the_thread_starts_still_reads_running(self, monkeypatch):
        _SlowStartThread.entered = threading.Event()
        _SlowStartThread.release = threading.Event()
        # the module's `threading` is replaced, not the global one: the worker below is a real thread
        monkeypatch.setattr(
            agent_mod, "threading", SimpleNamespace(Thread=_SlowStartThread)
        )
        mgr = _manager()
        launched: list[Any] = []
        worker = threading.Thread(
            target=lambda: launched.append(_launch(mgr)),
            daemon=True,
        )
        worker.start()
        try:
            assert _SlowStartThread.entered.wait(10)
            (info,) = mgr.list_instances()
            assert mgr.get_agent_status(info.instance_id)["status"] == "running"
        finally:
            _SlowStartThread.release.set()
            worker.join(10)
        status = mgr.get_agent_status(launched[0].instance_id)["status"]
        assert status == "running"

    def test_a_failed_start_leaves_no_instance_and_raises(self, monkeypatch):
        monkeypatch.setattr(
            agent_mod, "threading", SimpleNamespace(Thread=_FailingStartThread)
        )
        mgr = _manager()
        with pytest.raises(RuntimeError, match="can't start"):
            _launch(mgr)
        assert mgr.list_instances() == []
        assert mgr._collectors == {}


class _ClosedLoop:
    """``is_closed()`` is False at the check, the loop is gone at the call."""

    def is_closed(self) -> bool:
        return False

    def call_soon_threadsafe(self, *_a, **_k) -> None:
        raise RuntimeError("Event loop is closed")


class _Engine:
    def __init__(self) -> None:
        self.closed = 0

    async def close(self) -> None:
        self.closed += 1


def _workflow_instance(mgr, loop: Any, engine: Any) -> ManagedWorkflow:
    managed = ManagedWorkflow(
        instance_id="wf-" + str(id(engine)), label="w", source="s"
    )
    managed.engine, managed.loop = engine, loop
    with mgr._lock:
        mgr._instances[managed.instance_id] = managed
    return managed


class TestTeardownOnAClosedLoop:
    def test_close_survives_a_loop_that_closed_after_the_check(self):
        mgr = _manager()
        _workflow_instance(mgr, _ClosedLoop(), _Engine())
        agent = _launch(mgr)
        agent.thread.join(10)
        mgr.close()  # parent: RuntimeError from run_coroutine_threadsafe
        assert mgr.closed

    def test_a_teardown_error_does_not_stop_the_other_instances(self, monkeypatch):
        mgr = _manager()
        first = _launch(mgr)
        second = _launch(mgr)
        real = mgr._teardown
        calls: list[str] = []

        def flaky(inst, **kw):
            calls.append(inst.instance_id)
            if inst is first:
                raise OSError("boom")
            return real(inst, **kw)

        monkeypatch.setattr(mgr, "_teardown", flaky)
        mgr.close()
        assert set(calls) == {first.instance_id, second.instance_id}
        assert second.cancel_event.is_set()

    def test_an_exception_inside_engine_close_is_logged(self, monkeypatch):
        seen: list[str] = []
        monkeypatch.setattr(
            lifecycle_mod.logger, "warning", lambda msg, *a, **k: seen.append(str(msg))
        )
        future: Future[Any] = Future()

        def fake_threadsafe(coro, loop):
            coro.close()
            return future

        monkeypatch.setattr(
            lifecycle_mod.asyncio, "run_coroutine_threadsafe", fake_threadsafe
        )
        mgr = _manager()
        managed = _workflow_instance(mgr, _ClosedLoop(), _Engine())
        mgr._teardown(managed, join_agent=False)
        future.set_exception(ValueError("engine close failed"))
        assert any("engine close failed" in line for line in seen)


class TestDefinitionJsonBesidePreset:
    def test_the_manager_refuses_it(self):
        mgr = _manager()
        with pytest.raises(ValueError, match="preset_id or definition_json"):
            mgr.launch_workflow(
                preset_id="demo_linear", definition_json={"workflow_id": "x"}
            )
        assert mgr.list_instances() == []

    def test_definition_json_alone_keeps_its_own_message(self):
        with pytest.raises(ValueError, match="Custom workflow JSON is not supported"):
            _manager().launch_workflow(definition_json={"workflow_id": "x"})

    def test_the_route_answers_400(self):
        configure(manager=_manager())
        client = TestClient(app)
        resp = client.post(
            "/api/workflow/launch",
            json={"preset_id": "demo_linear", "definition_json": {"workflow_id": "x"}},
        )
        assert resp.status_code == 400


class TestAttachLibraryAloneServesItsExecutables:
    def _saved(self, lib: Path) -> str:
        doc = compile_workflow(
            "Flow",
            "analyse the text",
            [{"id": "think", "run": "reasoning.analytical", "reads": "input"}],
            {"reasoning.analytical": "problem_statement"},
        )
        target = lib / "executables"
        target.mkdir(parents=True)
        (target / "flow.json").write_text(
            json.dumps({**doc, "id": "flow"}), encoding="utf-8"
        )
        return "flow"

    def test_library_executable_finds_a_saved_workflow(self, tmp_path):
        lib = tmp_path / "lib"
        name = self._saved(lib)
        mgr = _manager()
        mgr.attach_library(lib)
        executable, _registry = mgr.library_executable(name)
        assert executable.id == name

    def test_agent_types_rows_are_rebuilt_for_a_library_attached_later(self, tmp_path):
        lib = tmp_path / "lib"
        name = self._saved(lib)
        mgr = _manager()
        mgr.executable_registry()  # the default one is built before any library
        mgr.attach_library(tmp_path / "other")
        with pytest.raises(LibraryError):
            mgr.library_executable(name)
        mgr.attach_library(lib)
        assert mgr.library_executable(name)[0].id == name

    def test_an_attached_registry_is_never_dropped(self, tmp_path):
        from fsm_llm.agents.meta_builders.executables import default_registry

        mgr = _manager()
        registry = default_registry()
        mgr.attach_executables(registry)
        mgr.attach_library(tmp_path / "lib")
        assert mgr.executable_registry() is registry
