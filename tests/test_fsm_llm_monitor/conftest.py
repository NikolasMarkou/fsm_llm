"""Shared pytest fixtures for tests/test_fsm_llm_monitor/."""

from __future__ import annotations

from pathlib import Path

import pytest

from fsm_llm.monitor.instance_manager import InstanceManager
from fsm_llm.monitor.server import configure
from tests.test_fsm_llm_monitor.support import _TOOLS


@pytest.fixture
def reset_app():
    """After the test, put a fresh manager behind the server app (``configure`` rebinds module state).

    Opt in with ``pytestmark = pytest.mark.usefixtures("reset_app")``.
    """
    yield
    configure(manager=InstanceManager())


@pytest.fixture(autouse=True)
def _clear_monitor_api_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent ambient FSM_LLM_MONITOR_API_KEY from leaking into tests.

    Bug (plan-2026-09-12T065608-089d0ec7/D-020): `configure()`
    (`fsm_llm/monitor/server/application.py`) falls back to
    ``os.environ["FSM_LLM_MONITOR_API_KEY"]`` whenever a test/fixture calls
    it without an explicit ``api_key=`` argument — which almost every
    `setup_method`/test in this package does. If a developer's or CI's
    shell happens to export that variable, `configure()` silently turns on
    the auth gate, and every OTHER test in this package that assumes its
    mutating routes are open starts failing with 401s unrelated to what it
    is actually testing (reproduced: 22 failures in `test_app.py` alone with
    the var set). Tests must not be sensitive to the ambient environment, so
    this autouse fixture removes the var for the duration of every test in
    this package, regardless of what the invoking shell has exported.
    `TestApiKeyGate`'s own tests are unaffected — they always pass
    `api_key=` explicitly (or rely on this cleared-env default), never the
    ambient var.
    """
    monkeypatch.delenv("FSM_LLM_MONITOR_API_KEY", raising=False)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """A ``_Rig`` of ``test_builder_design`` (one monitor over a library, a scripted model) for
    the builder route tests; the module state of the builder routes is cleared after the test."""
    from fsm_llm.monitor.server import builder_sessions
    from tests.test_fsm_llm_monitor.test_builder_design import _Rig

    r = _Rig(tmp_path, monkeypatch)
    yield r
    builder_sessions._builder_store.sessions.clear()
    builder_sessions._builder_store.busy.clear()
    builder_sessions._builder_store.starting.clear()


@pytest.fixture
def tools_dir(tmp_path) -> Path:
    """A fresh ``tools`` directory holding ``notes.py`` (``support._TOOLS``: ``lookup``, ``send_mail``)."""
    path = tmp_path / "tools"
    path.mkdir()
    (path / "notes.py").write_text(_TOOLS, encoding="utf-8")
    return path
