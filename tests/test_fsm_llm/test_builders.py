"""Tests for the core ``BuildError`` shared by every ``build()``."""

import pytest

from fsm_llm import BuildError, FSMError


class TestBuildError:
    def test_is_fsm_error_and_value_error(self):
        err = BuildError("bad")
        assert isinstance(err, FSMError)
        assert isinstance(err, ValueError)

    def test_caught_as_value_error(self):
        with pytest.raises(ValueError, match="bad"):
            raise BuildError("bad")

    def test_errors_default_is_message(self):
        assert BuildError("bad").errors == ["bad"]

    def test_errors_explicit(self):
        err = BuildError("2 problems", errors=["a", "b"])
        assert err.errors == ["a", "b"]
        assert str(err) == "2 problems"
