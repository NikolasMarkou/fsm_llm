from __future__ import annotations

"""Tests for fsm_llm.agents.constants module."""

from fsm_llm.agents.constants import (
    Defaults,
    ErrorMessages,
    LogMessages,
)


class TestContextKeys:
    """Tests for ContextKeys constants."""


class TestDefaults:
    """Tests for Defaults constants."""

    def test_timeout_positive(self):
        assert Defaults.TIMEOUT_SECONDS > 0


class TestHandlerNames:
    """Tests for HandlerNames constants."""


class TestErrorMessages:
    """Tests for ErrorMessages templates."""

    def test_format_strings_work(self):
        msg = ErrorMessages.TOOL_NOT_FOUND.format(name="search")
        assert "search" in msg


class TestLogMessages:
    """Tests for LogMessages templates."""

    def test_format_strings_work(self):
        msg = LogMessages.TOOL_SELECTED.format(name="search", input="query")
        assert "search" in msg
