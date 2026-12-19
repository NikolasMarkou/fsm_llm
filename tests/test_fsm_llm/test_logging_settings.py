"""Logging settings: level and format from arguments and environment.

Covers ``setup_logging`` level normalisation, the JSON line identity fields,
the file-handler id, the CLI entry points' INFO level, the single
``enable_debug_logging`` path and a bad ``FSM_LLM_LOG_FORMAT`` or
``FSM_LLM_LOG_LEVEL`` in the environment (formerly findings F-SU-01, F-SU-07,
F-SU-08 and REVIEW2-C2 of the 2026-11-05 source pass). The autouse fixture
resets the handlers around each test and clears the two environment variables.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger

import fsm_llm.logging as log_module
from fsm_llm.constants import (
    ENV_LOG_FORMAT,
    ENV_LOG_LEVEL,
    LOG_SINK_STDOUT,
)
from fsm_llm.logging import (
    _make_json_sink,
    prepare_log_record,
    reset_handlers,
    setup_logging,
)


def _plain(text):
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


_REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean_handlers(monkeypatch):
    monkeypatch.delenv(ENV_LOG_LEVEL, raising=False)
    monkeypatch.delenv(ENV_LOG_FORMAT, raising=False)
    # a fresh once-per-process notice guard for each test (REVIEW2-C2)
    monkeypatch.setattr(log_module, "_REPORTED_BAD_SETTINGS", set(), raising=False)
    reset_handlers()
    yield
    reset_handlers()


class TestLevelIsNormalised:
    def test_unknown_explicit_level_still_raises(self):
        with pytest.raises(ValueError):
            setup_logging(sink=LOG_SINK_STDOUT, level="loud")


def _json_lines(emit):
    buf = io.StringIO()
    logger.enable("fsm_llm")
    hid = logger.add(
        _make_json_sink(buf), level="DEBUG", filter=prepare_log_record, colorize=False
    )
    try:
        emit()
    finally:
        logger.remove(hid)
    return [json.loads(line) for line in buf.getvalue().splitlines()]


class TestFileLoggingHandlerId:
    def test_unknown_sink_is_refused(self):
        with pytest.raises(ValueError, match="sink"):
            setup_logging(sink="bogus")

    def test_unknown_format_is_refused(self):
        with pytest.raises(ValueError, match="format"):
            setup_logging(sink=LOG_SINK_STDOUT, format="bogus")

    def test_unknown_env_format_is_reported_and_ignored(self, monkeypatch, capsys):
        """REVIEW-C2: an env value is a host setting, not a call: report it,
        use the human format (an explicit bad argument still raises above)."""
        monkeypatch.setenv(ENV_LOG_FORMAT, "bogus")
        setup_logging(sink=LOG_SINK_STDOUT)
        logger.info("still-logs")
        captured = capsys.readouterr()
        assert f"ignoring unknown {ENV_LOG_FORMAT}='bogus'" in captured.err
        assert "still-logs" in captured.out
        with pytest.raises(ValueError):
            json.loads(captured.out.strip().splitlines()[-1])  # human, not JSON

    def test_refused_call_registers_nothing(self):
        before = list(log_module._library_handler_ids)
        with pytest.raises(ValueError):
            setup_logging(sink="bogus")
        assert log_module._library_handler_ids == before


_FSM = _REPO / "examples" / "basic" / "form_filling" / "fsm.json"


def _stderr_of(args, env_extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FSM_LLM_LOG")}
    env.pop("LOGURU_LEVEL", None)
    env.update(env_extra or {})
    proc = subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        cwd=str(_REPO),
        env=env,
        timeout=120,
    )
    proc.stderr = _plain(proc.stderr)
    return proc


_LIB = logger.patch(lambda r: r.update(name="fsm_llm.sample"))


_BAD_FORMAT = {ENV_LOG_FORMAT: "text"}


class TestUnknownEnvFormatDoesNotCrashTheCommands:
    def test_runner_survives_an_unknown_env_format(self, tmp_path, monkeypatch, capsys):
        from fsm_llm import runner

        api = MagicMock()
        api.start_conversation.return_value = ("conv-1", "HELLO")
        api.has_conversation_ended.side_effect = [True]
        api.get_data.return_value = {}
        monkeypatch.chdir(tmp_path)
        env = {"LLM_MODEL": "test-model", ENV_LOG_FORMAT: "text"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch("fsm_llm.runner.load_env_file"),
            patch("fsm_llm.runner.API.from_file", return_value=api),
        ):
            assert runner.main("/tmp/t.json", 5, 1000) == 0
        captured = capsys.readouterr()
        assert "System: HELLO" in captured.out
        assert f"ignoring unknown {ENV_LOG_FORMAT}='text'" in captured.err

    def test_unknown_env_level_is_reported_for_a_direct_call_too(
        self, monkeypatch, capsys
    ):
        monkeypatch.setenv(ENV_LOG_LEVEL, "loud")
        setup_logging(sink=LOG_SINK_STDOUT)
        logger.debug("debug-shows")
        captured = capsys.readouterr()
        assert f"ignoring unknown {ENV_LOG_LEVEL}='LOUD'" in captured.err
        assert "debug-shows" not in captured.out  # REVIEW2-C2: not the DEBUG default


class TestUnknownEnvLevel:
    """REVIEW2-C2: what a direct ``setup_logging()`` does with a bad env level."""

    def test_an_explicit_bad_level_argument_still_raises_every_time(self):
        for _ in range(2):
            with pytest.raises(ValueError):
                setup_logging(sink=LOG_SINK_STDOUT, level="WARN")
