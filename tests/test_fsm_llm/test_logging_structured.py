"""Tests for structured logging: setup_logging(), JSON output, env vars, backward compat."""

from __future__ import annotations

import os
import re
import subprocess
import sys

import pytest
from loguru import logger

from fsm_llm.constants import (
    ENV_LOG_FORMAT,
    ENV_LOG_LEVEL,
)
from fsm_llm.logging import (
    _library_handler_ids,
)


@pytest.fixture(autouse=True)
def _clean_logger():
    """Remove all library handlers before/after each test."""
    for hid in list(_library_handler_ids):
        try:
            logger.remove(hid)
        except ValueError:
            pass
    _library_handler_ids.clear()

    yield

    for hid in list(_library_handler_ids):
        try:
            logger.remove(hid)
        except ValueError:
            pass
    _library_handler_ids.clear()

    os.environ.pop(ENV_LOG_LEVEL, None)
    os.environ.pop(ENV_LOG_FORMAT, None)


# ``setup_logging()`` and ``enable_debug_logging()`` own the process's output
# for the library's records: loguru's default stderr handler (id 0) would print
# every ``fsm_llm`` record a second time. The helper replaces it with an
# equivalent sink that skips library records and resolves ``sys.stderr`` at
# write time, so the host's own records keep printing exactly once. Capturing
# needs a child process (process-global handlers). The child imports the
# editable install, which is the tree under test; it needs no ``sys.path`` entry
# (``src/fsm_llm/`` holds ``logging.py`` and must never be put on ``sys.path``).
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_CHILD = """
import sys
import fsm_llm
from loguru import logger
{body}
def named(name):
    def patch(record):
        record["name"] = name
    return logger.patch(patch)
named("fsm_llm.x").warning("LIBREC")
named("fsm_llm_contrib.y").warning("LOOKREC")
named("__main__").warning("HOSTREC")
named("__main__").info("QUIETREC")
"""


def _child(body: str, **env: str) -> list[str]:
    """Run ``body`` in a fresh interpreter; return its stderr lines, no ANSI."""
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LOGURU_", "FSM_LLM_LOG"))
    }
    result = subprocess.run(
        [sys.executable, "-c", _CHILD.format(body=body)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
        env={**clean, **env},
    )
    return _ANSI.sub("", result.stderr).splitlines()


def _count(lines: list[str], marker: str, separator: str) -> int:
    return sum(line.endswith(f" {separator} {marker}") for line in lines)


class TestDefaultHandlerIsReplacedNotDoubled:
    """I-127: a library record printed twice after ``setup_logging()``: once by
    loguru's default handler (format ``... - msg``), once by the library's own
    (``... | msg``). I-149: the library's own stderr handler printed host
    records too, so a host record also printed twice; it now passes library
    records only (JSON and file sinks keep host records)."""

    def test_host_records_are_not_lost_when_the_host_sink_is_gone(self):
        """A host that dropped every sink gets them from the library's handler."""
        lines = _child("logger.remove()\nfsm_llm.setup_logging()")

        assert _count(lines, "HOSTREC", "|") == 1
        assert _count(lines, "HOSTREC", "-") == 0

    def test_a_missing_default_handler_changes_nothing(self):
        """A host that already removed id 0 gets no sink added and no error."""
        lines = _child(
            "logger.remove()\n"
            "from fsm_llm.logging import replace_default_handler\n"
            "replace_default_handler()"
        )

        assert lines == []
