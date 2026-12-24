"""Helpers shared by several test files of this suite. Not collected (no test_ prefix)."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from fsm_llm.core.codes import Status
from fsm_llm.core.results import RunResult
from fsm_llm.meta.definitions import MetaBuilderConfig
from fsm_llm_design import DesignSession
from fsm_llm_monitor import __main__ as monitor_main
from fsm_llm_monitor.definitions import MonitorConfig
from fsm_llm_monitor.instance_manager import InstanceManager
from fsm_llm_monitor.server import builder_sessions
from tests.pattern_runs import ScriptedModel


def _manager(**config) -> InstanceManager:
    mgr = InstanceManager(config=MonitorConfig(**config))
    mgr.global_collector.cleanup()
    return mgr


class AgentDouble:
    """What a ``DesignSession`` asks of its ``MetaBuilderAgent``, with no model: a chat that
    collects and never builds. A row overrides ``start`` or ``send``."""

    def __init__(self, config=None, **_kwargs) -> None:
        self.meta_config = config or MetaBuilderConfig(model="m")

    def start(self, message="", *, artifact_type=None) -> str:
        return "hello"

    def send(self, message) -> str:
        return "ok"

    def is_complete(self) -> bool:
        return False

    def get_draft(self) -> None:
        return None

    def get_internal_state(self) -> dict[str, Any]:
        return {"phase": "collect", "turn_count": 0}


def hold_session(sid: str, agent: Any, ts: float = 0.0) -> DesignSession:
    """Put a design session around *agent* in the table of the builder routes."""
    session = DesignSession(agent=agent)
    builder_sessions._builder_store.sessions[sid] = (session, ts)
    return session


# The Steps pipeline suites (``test_pipeline_*.py``) share one tool file, one pipeline name, one
# two-card pipeline and one held model double. Contract: ``_TOOLS`` is the source of ``notes.py``
# (tools ``lookup`` and the flagged ``send_mail``); each body appends a line to ``<tool>.calls``
# beside the file, so ``_calls(dir, tool)`` is the number of times it ran (0 when it never did).
# ``_Model.hold()`` makes the next request wait for ``go()``; ``entered`` is set when a request
# arrived; ``on_call(n)`` runs inside request ``n`` on the calling thread; ``seen`` is free for
# a row. The ``tools_dir`` fixture of ``conftest.py`` writes ``_TOOLS`` into a fresh directory.
_NAME = "pl"
_WAIT = 30  # seconds a row waits for a thread: an upper bound, never a delay
_TOOLS = '''
from pathlib import Path

from fsm_llm.agents import tool


def _note(name):
    with Path(__file__).with_name(name + ".calls").open("a") as handle:
        handle.write("x\\n")


@tool
def lookup(query: str) -> str:
    """Look up the notes."""
    _note("lookup")
    return "notes about " + query


@tool(requires_approval=True)
def send_mail(to: str) -> str:
    """Send a mail."""
    _note("send_mail")
    return "sent"
'''
_TWO = [
    {"id": "research", "agent": "react", "task": "find the facts", "tools": ["lookup"]},
    {"id": "critique", "agent": "reasoning.analytical", "task": "weigh them"},
]


def _calls(tools_dir: Path, name: str) -> int:
    path = tools_dir / f"{name}.calls"
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


class _Model(ScriptedModel):
    """A ``ScriptedModel`` that can hold a request, count it and call back from inside it."""

    def __init__(self) -> None:
        super().__init__(tool="lookup", tool_input={"query": "q"})
        self.entered = threading.Event()
        self._go = threading.Event()
        self._go.set()
        self.on_call: Any = None
        self.seen: list[Any] = []
        self.settings: dict[str, Any] = {}

    def hold(self) -> None:
        self.entered.clear()
        self._go.clear()

    def go(self) -> None:
        self._go.set()

    def _note(self, call: str, request: Any) -> None:
        super()._note(call, request)
        self.entered.set()
        if self.on_call is not None:
            self.on_call(len(self.log))
        assert self._go.wait(_WAIT), "the row never released the model"


def run_main_cli(monkeypatch, *args: str):
    """Run ``fsm-llm-monitor --no-browser *args`` with the server stubbed out (it stops at once);
    returns the ``SystemExit`` code."""
    import uvicorn

    monkeypatch.setattr(sys, "argv", ["fsm-llm-monitor", "--no-browser", *args])
    monkeypatch.setattr(uvicorn.Server, "run", mock.Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(SystemExit) as stop:
        monitor_main.main_cli()
    return stop.value.code


class QuickAgent:
    """The agent a ``create_agent`` double hands back: runs at once, no model (the launch kwargs are ignored)."""

    def __init__(self, **kwargs):
        pass

    def run(self, task):
        return RunResult(status=Status.OK, answer="done")


def server_package_modules() -> list:
    """The imported module objects of the ``fsm_llm_monitor.server`` package: the
    facade and every module in it."""
    import importlib

    import fsm_llm_monitor.server as facade

    return [facade] + [
        importlib.import_module(f"{facade.__name__}.{name}")
        for name in server_modules()
        if name != "__init__"
    ]


def server_modules() -> dict[str, str]:
    """The source text of every module of the ``fsm_llm_monitor.server`` package,
    by module name (``__init__`` included). The server is a package since step
    94 of plan d454fd62: a test that reads "the server's source" reads all of it,
    never the facade alone."""
    import inspect
    from pathlib import Path

    import fsm_llm_monitor.server as facade

    package = Path(inspect.getsourcefile(facade)).parent  # type: ignore[arg-type]
    return {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted(package.glob("*.py"))
    }
