"""Helpers shared by several test files of this suite. Not collected (no test_ prefix)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from fsm_llm.monitor import __main__ as monitor_main
from fsm_llm.monitor.definitions import MonitorConfig
from fsm_llm.monitor.instance_manager import InstanceManager


def _manager(**config) -> InstanceManager:
    mgr = InstanceManager(config=MonitorConfig(**config))
    mgr.global_collector.cleanup()
    return mgr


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
        return SimpleNamespace(
            success=True, answer="done", trace=None, final_context={}
        )


def server_package_modules() -> list:
    """The imported module objects of the ``fsm_llm.monitor.server`` package: the
    facade and every module in it."""
    import importlib

    import fsm_llm.monitor.server as facade

    return [facade] + [
        importlib.import_module(f"{facade.__name__}.{name}")
        for name in server_modules()
        if name != "__init__"
    ]


def server_modules() -> dict[str, str]:
    """The source text of every module of the ``fsm_llm.monitor.server`` package,
    by module name (``__init__`` included). The server is a package since step
    94 of plan d454fd62: a test that reads "the server's source" reads all of it,
    never the facade alone."""
    import inspect
    from pathlib import Path

    import fsm_llm.monitor.server as facade

    package = Path(inspect.getsourcefile(facade)).parent  # type: ignore[arg-type]
    return {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted(package.glob("*.py"))
    }
