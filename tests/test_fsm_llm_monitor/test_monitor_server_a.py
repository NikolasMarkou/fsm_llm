"""Plan bae35b90 step 8: monitor server A (audit claims, each a row that fails on the parent).

(a) an agent is not marked failed while its thread is being started, and a failed start leaves no
ghost instance; (b) one instance's teardown error does not abort ``close()``; (c)
``attach_library`` alone serves ``<library>/executables``.

Doubles only: no model, no network, no real thread of an agent.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fsm_llm.agents.meta_builders.executables import compile_agent
from fsm_llm.engine.executables import ExecutableNotFoundError
from fsm_llm.monitor.definitions import StubToolConfig
from fsm_llm.monitor.instance_manager import agent as agent_mod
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


class TestTeardownErrors:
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


class TestAttachLibraryAloneServesItsExecutables:
    def _saved(self, lib: Path) -> str:
        doc = compile_agent("Helper", "plans a task", "plan_execute", "{request}", {})
        target = lib / "executables"
        target.mkdir(parents=True)
        (target / "helper.json").write_text(
            json.dumps({**doc, "id": "helper"}), encoding="utf-8"
        )
        return "helper"

    def test_a_saved_agent_is_listed_with_the_library_alone(self, tmp_path):
        lib = tmp_path / "lib"
        name = self._saved(lib)
        mgr = _manager()
        mgr.attach_library(lib)
        assert mgr.executable_registry().get(name).id == name
        assert name in [r["id"] for r in mgr.agent_types()]

    def test_agent_types_rows_are_rebuilt_for_a_library_attached_later(self, tmp_path):
        lib = tmp_path / "lib"
        name = self._saved(lib)
        mgr = _manager()
        mgr.executable_registry()  # the default one is built before any library
        mgr.attach_library(tmp_path / "other")
        with pytest.raises(ExecutableNotFoundError):
            mgr.executable_registry().get(name)
        mgr.attach_library(lib)
        assert mgr.executable_registry().get(name).id == name

    def test_an_attached_registry_is_never_dropped(self, tmp_path):
        from fsm_llm.agents.meta_builders.executables import default_registry

        mgr = _manager()
        registry = default_registry()
        mgr.attach_executables(registry)
        mgr.attach_library(tmp_path / "lib")
        assert mgr.executable_registry() is registry
