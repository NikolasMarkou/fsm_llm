"""The C13 result envelope of core (plan ace7a8c8, roadmap 0.16): ``RunResult`` and ``Identity``.

These rows pin the type only. The adoption by agents, workflows and synthesis has its own
rows (``test_run_result_envelope.py``); no producer exists in this module's scope.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from fsm_llm.core import results
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.results import Identity, RunResult

_PATH = Path(results.__file__)


class TestIdentity:
    def test_frozen(self):
        identity = Identity(template_identity="t")
        with pytest.raises(ValidationError):
            identity.template_identity = "other"  # type: ignore[misc]

    def test_an_unknown_keyword_raises(self):
        with pytest.raises(ValidationError):
            Identity(template="t")  # type: ignore[call-arg]


class TestRunResult:
    def test_defaults(self):
        result = RunResult(status=Status.FAILED)
        assert result.reason is None
        assert result.outputs == {}
        assert result.answer is None
        assert result.detail == {}
        assert result.identity == Identity()
        assert result.identity.template_identity is None
        assert result.handle is None

    def test_a_value_outside_the_vocabulary_raises(self, subtests):
        for field, value in [
            ("status", "bogus"),
            ("reason", "bogus"),
            ("status", None),
            ("status", 3),
        ]:
            with subtests.test(field=field, value=value):
                data = {"status": "ok", field: value}
                with pytest.raises(ValidationError):
                    RunResult(**data)

    def test_frozen(self):
        result = RunResult(status=Status.OK, answer="a")
        with pytest.raises(ValidationError):
            result.answer = "b"  # type: ignore[misc]
        with pytest.raises(ValidationError):
            result.status = Status.FAILED  # type: ignore[misc]

    def test_an_unknown_keyword_raises(self):
        with pytest.raises(ValidationError):
            RunResult(status=Status.OK, steps=[])  # type: ignore[call-arg]

    def test_a_cancelled_run_is_aborted_with_the_cancelled_reason(self):
        result = RunResult(status=Status.ABORTED, reason=Reason.CANCELLED)
        assert not result.success
        assert result.reason == "cancelled"


class TestSource:
    """``core/results.py`` sits in core: it imports the kernel, the codes and pydantic only."""


class TestAsRunResult:
    """``as_run_result`` (plan f2de25c6 step 9.4, D-053): the one reading of "a result a runner reports" for the
    layers below ``agents`` (``ToolRegistry.register_agent`` and the workflow ``AgentStep``)."""

    def test_anything_else_is_none(self, subtests):
        for case_id, value in zip(
            ["str", "none", "int", "object"], ["text", None, 3, object()], strict=True
        ):
            with subtests.test(msg=case_id, value=value):
                assert results.as_run_result(value) is None

    def test_an_object_that_merely_has_an_answer_is_none(self):
        class Duck:
            answer, success = "x", True

        assert results.as_run_result(Duck()) is None

    def test_a_projection_that_is_no_run_result_is_none(self):
        class Wrong:
            def run_result(self):
                return {"answer": "x"}

        assert results.as_run_result(Wrong()) is None
