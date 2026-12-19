"""
Unit tests for reasoning engine exception hierarchy.
"""

from fsm_llm.reasoning.exceptions import (
    ReasoningError,
    ReasoningExecutionError,
)


class TestReasoningError:
    """Test base exception."""

    def test_basic(self):
        err = ReasoningError("test error")
        assert str(err) == "test error"
        assert err.details == {}


class TestReasoningExecutionError:
    """Test execution error."""

    def test_basic(self):
        err = ReasoningExecutionError("exec failed")
        assert str(err) == "exec failed"
        assert err.reasoning_type is None
