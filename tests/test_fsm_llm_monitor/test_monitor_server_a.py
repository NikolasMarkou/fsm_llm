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

import pytest

from fsm_llm.meta.builders.executables import compile_agent
from fsm_llm_monitor.definitions import StubToolConfig
from fsm_llm_monitor.instance_manager import agent as agent_mod
from fsm_llm_monitor.instance_manager import lifecycle as lifecycle_mod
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
    def test_a_failed_start_leaves_no_instance_and_raises(self, monkeypatch):
        monkeypatch.setattr(
            lifecycle_mod, "threading", SimpleNamespace(Thread=_FailingStartThread)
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
        assert second.cancel.cancelled


class TestAttachLibraryAloneServesItsExecutables:
    def _saved(self, lib: Path) -> str:
        doc = compile_agent("Helper", "plans a task", "plan_execute", "{request}", {})
        target = lib / "executables"
        target.mkdir(parents=True)
        (target / "helper.json").write_text(
            json.dumps({**doc, "id": "helper"}), encoding="utf-8"
        )
        return "helper"
