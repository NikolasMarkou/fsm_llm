"""Tests for ``fsm_llm_design.suggest``: no model call.

Every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.core.verify.check import (
    CheckFinding,
    CheckReport,
)
from fsm_llm.engine.executables import default_registry
from fsm_llm.meta.builders.executables import compile_workflow
from fsm_llm_design import (
    DraftCheck,
    Suggestion,
    change_for,
    check_draft,
    suggestions_from,
)


def _workflow() -> dict[str, Any]:
    return compile_workflow(
        "Flow",
        "d",
        [{"id": "think", "run": "reasoning.analytical", "reads": "input"}],
        {"reasoning.analytical": "problem_statement"},
    )


@pytest.fixture(scope="module")
def registry():
    return default_registry()


# ---------------------------------------------------------------------------
# numbering, order, dedupe, severity
# ---------------------------------------------------------------------------
def _check(*findings: CheckFinding) -> DraftCheck:
    return DraftCheck("fsm", CheckReport("N", tuple(findings)))


def _finding(
    code: str = "silent-state",
    where: str = "s",
    message: str = "m",
    severity: str = "warning",
    fix: str = "",
) -> CheckFinding:
    return CheckFinding(severity, code, where, message, fix)  # type: ignore[arg-type]


class TestNumberingAndOrder:
    def test_errors_come_before_warnings_before_notes_whatever_the_report_order(self):
        check = _check(
            _finding("path-exceeds-budget", "n"),
            _finding("silent-state", "w"),
            _finding("trap", "e", severity="error"),
        )
        got = suggestions_from(check)
        assert [(s.number, s.severity, s.where) for s in got] == [
            (1, "error", "e"),
            (2, "warning", "w"),
            (3, "info", "n"),
        ]

    def test_the_cap_cuts_notes_before_errors(self):
        findings = [_finding("path-exceeds-budget", f"n{i}") for i in range(5)]
        findings.append(_finding("trap", "e", severity="error"))
        got = suggestions_from(_check(*findings), cap=2)
        assert got[0].where == "e" and got[0].number == 1

    def test_a_bad_cap_is_refused(self, subtests):
        for cap in [0, -1, True, 2.5]:
            with subtests.test(cap=cap):
                with pytest.raises(
                    ValueError, match="cap must be an int of at least 1"
                ):
                    suggestions_from(_check(_finding()), cap=cap)  # type: ignore[arg-type]


class TestFixText:
    def _many(self, n: int = 40, where: str = "s") -> tuple[Suggestion, ...]:
        check = _check(
            *(_finding(where=f"{where}{i}", message="m" * 200) for i in range(n))
        )
        return suggestions_from(check)

    def test_a_bad_choice_is_refused_with_a_plain_message(self, subtests):
        for which, message in [
            ([5], "there is no suggestion 5"),
            ([0], "there is no suggestion 0"),
            ([], "choose at least one"),
            (["x"], "whole number"),
            ([True], "whole number"),
            ("some", "say 'all'"),
            ("ALL", "say 'all'"),
        ]:
            with subtests.test(which=which, message=message):
                got = suggestions_from(_check(_finding(where="a"), _finding(where="b")))
                with pytest.raises(ValueError, match=message):
                    change_for(got, which)

    def test_nothing_to_fix_is_refused(self):
        with pytest.raises(ValueError, match="nothing to fix"):
            change_for((), "all")

    def test_all_leaves_the_notes_while_an_error_or_warning_is_open(self):
        got = suggestions_from(
            _check(_finding("path-exceeds-budget", "p"), _finding(where="a"))
        )
        change = change_for(got, "all")
        assert "state 'a'" in change and "state 'p'" not in change


# ---------------------------------------------------------------------------
# workflow and agent documents, judged as a save judges them
# ---------------------------------------------------------------------------
class TestExecutableDocuments:
    def test_a_refused_executable_becomes_a_suggestion_in_the_savers_words(
        self, registry
    ):
        check = check_draft(
            "workflow", _workflow(), registry=registry, only=["reasoning.critical"]
        )
        got = suggestions_from(check)
        assert got and all(s.severity == "error" and s.code == "model" for s in got)
        assert any("not on the allow-list" in s.detail for s in got)
        text = change_for(got, "all")
        assert "allowed executables" in text and "not on the allow-list" in text


# ---------------------------------------------------------------------------
# a code with no template (a future one) is still a suggestion
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# planted mutants: each row fails on one named wrong implementation
# ---------------------------------------------------------------------------
class TestMutants:
    def test_mutant_warnings_before_errors(self):
        got = suggestions_from(
            _check(_finding(where="w"), _finding("trap", "e", severity="error"))
        )
        assert got[0].code == "trap"

    def test_mutant_an_unknown_number_taken_as_all_or_ignored(self):
        got = suggestions_from(_check(_finding()))
        with pytest.raises(ValueError):
            change_for(got, [2])
