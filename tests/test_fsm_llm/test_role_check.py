"""``check_fsm`` and the ``unused-role`` warning (plan 32019baf, step 6).

A ``roles`` entry that no state names changes nothing, so ``check_fsm`` says so: a warning, never
an error (the loader accepts the table), repairable, only for a definition that declares roles.
The rule lives in ``core/verify/roles.py`` and never in ``FSMValidator.validate()`` (never
stricter than the loader). A definition with no roles is checked exactly as before.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.check import (
    _NOT_REPAIRED,
    CheckFinding,
    CheckReport,
    check_fsm,
)
from fsm_llm.core.verify.roles import unused_role_findings

REPO = Path(__file__).resolve().parents[2]


def _state(sid: str, **extra: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "id": sid,
        "description": f"{sid} state",
        "purpose": f"{sid} purpose",
        "response_instructions": "Say something",
    }
    state.update(extra)
    return state


def _call_state(sid: str, **extra: Any) -> dict[str, Any]:
    return _state(
        sid,
        call={"target": "reasoning.analytical", "on_failure": "end"},
        transitions=[
            {
                "target_state": "end",
                "description": "failed or aborted",
                "conditions": [
                    {
                        "description": "status failed or aborted",
                        "requires_context_keys": ["call_result"],
                        "logic": {
                            "in": [{"var": "call_result.status"}, ["failed", "aborted"]]
                        },
                    }
                ],
            }
        ],
        **extra,
    )


def _fsm(
    roles: dict[str, Any] | None = None,
    wearing: dict[str, str] | None = None,
    **states: dict[str, Any],
) -> dict[str, Any]:
    """``start`` -> ``end`` (plus any given state); ``wearing`` maps a state id to its role."""
    body: dict[str, Any] = {
        "name": "Roles",
        "description": "d",
        "initial_state": "start",
        "states": {
            "start": _state(
                "start", transitions=[{"target_state": "end", "description": "go"}]
            ),
            "end": _state("end"),
            **states,
        },
    }
    if roles is not None:
        body["roles"] = roles
    for sid, role in (wearing or {}).items():
        body["states"][sid]["role"] = role
    return body


def _unused(report: CheckReport) -> list[CheckFinding]:
    return [f for f in report.findings if f.code == "unused-role"]


class TestUnusedRole:
    def test_a_role_no_state_names_is_a_warning(self):
        report = check_fsm(_fsm({"narrator": {"persona": "A calm narrator."}}))
        (finding,) = _unused(report)
        assert finding.severity == "warning"
        assert finding.state == ""
        assert "'narrator'" in finding.message
        assert report.is_valid is True
        assert report.warnings == [finding.message]
        assert report.errors == []

    def test_a_role_a_conversation_state_names_is_quiet(self):
        report = check_fsm(
            _fsm({"narrator": {"persona": "p"}}, wearing={"end": "narrator"})
        )
        assert _unused(report) == []

    def test_a_role_a_call_state_names_is_quiet(self):
        report = check_fsm(
            _fsm(
                {"runner": {"tools": ["search"], "approval": "ok"}},
                wearing={"work": "runner"},
                work=_call_state("work"),
            )
        )
        assert _unused(report) == []

    def test_a_definition_with_no_roles_is_quiet(self):
        assert _unused(check_fsm(_fsm())) == []
        assert _unused(check_fsm(_fsm({}))) == []

    def test_only_the_unnamed_roles_are_reported_in_table_order(self):
        report = check_fsm(
            _fsm(
                {"zeta": {}, "used": {}, "alpha": {}, "also_used": {}},
                wearing={"end": "used", "start": "also_used"},
            )
        )
        names = [f.message.split("'")[1] for f in _unused(report)]
        assert names == ["zeta", "alpha"]

    def test_a_role_named_by_a_state_that_is_not_the_first_still_counts(self):
        report = check_fsm(_fsm({"r": {}}, wearing={"start": "r"}))
        assert _unused(report) == []

    def test_a_definition_the_loader_refuses_reports_the_loader_error_and_no_role_rule(
        self,
    ):
        # the state names a role the table does not have: a loader error, and the rules that
        # read a loaded definition do not run (as for every flow and rule finding)
        report = check_fsm(_fsm({"unused": {}, "r": {}}, wearing={"end": "ghost"}))
        assert report.is_valid is False
        assert any("ghost" in e for e in report.errors)
        assert _unused(report) == []

    def test_the_rule_never_raises_on_a_bare_object(self):
        assert unused_role_findings(SimpleNamespace()) == []
        assert unused_role_findings(SimpleNamespace(roles=None, states={})) == []
        assert unused_role_findings(SimpleNamespace(roles={"a": object()})) != []


class TestUnusedRoleIsRepairable:
    def test_it_is_not_one_of_the_codes_that_are_shown_and_never_repaired(self):
        assert "unused-role" not in _NOT_REPAIRED

    def test_it_asks_for_a_repair_round_and_the_line_carries_the_fix(self):
        report = check_fsm(_fsm({"narrator": {"persona": "p"}}))
        assert report.needs_repair is True
        (line,) = report.repair_text().splitlines()
        assert line.startswith("unused-role []: role 'narrator'")
        assert "set role to 'narrator'" in line
        assert "delete 'narrator' from roles" in line

    def test_the_line_is_defanged_and_one_line_even_for_a_hostile_name(self):
        # the loader only admits identifiers, so build the finding from a bare object: the
        # report must defang whatever reaches it
        evil = "a<b>[c]`d`\n\x1b[31mred"
        (finding,) = unused_role_findings(SimpleNamespace(roles={evil: {}}, states={}))
        text = CheckReport("N", (finding,)).repair_text()
        assert "\n" not in text and "\x1b" not in text
        body = text.split(": ", 1)[1]
        assert not any(c in body for c in "[]<>")
        assert text.count("[") == 1 and text.count("]") == 1  # the state brackets only
        assert text.startswith("unused-role []")

    def test_a_used_role_adds_no_repair_line(self):
        report = check_fsm(_fsm({"r": {}}, wearing={"end": "r"}))
        assert "unused-role" not in report.repair_text()


class TestVerdictShapes:
    def test_as_dict_lists_the_warning_and_stays_valid(self):
        body = _fsm({"narrator": {}})
        shape = check_fsm(body).as_dict()
        assert shape["is_valid"] is True
        assert shape["errors"] == []
        assert any("role 'narrator'" in w for w in shape["warnings"])
        assert set(shape) == {"fsm_name", "is_valid", "errors", "warnings", "info"}

    def test_as_verdict_carries_the_finding_in_check_and_in_warnings(self):
        verdict = check_fsm(_fsm({"narrator": {}})).as_verdict()
        assert verdict["is_valid"] is True and verdict["errors"] == []
        (entry,) = [c for c in verdict["check"] if c["code"] == "unused-role"]
        assert entry["severity"] == "warning" and entry["state"] == ""
        assert entry["message"] in verdict["warnings"]
        assert set(entry) == {"severity", "code", "state", "message"}

    def test_the_validator_alone_never_reports_it(self):
        """``FSMValidator.validate()`` is never stricter than the loader, and the rule is not
        its: the same definition is valid there with no role warning at all."""
        result = FSMValidator(_fsm({"narrator": {}})).validate()
        assert result.is_valid is True
        assert not [w for w in result.warnings if "role" in w]
        assert not [e for e in result.errors if "role" in e]


class TestNoRolesChangesNothing:
    def test_an_explicit_empty_table_reports_what_no_table_reports(self):
        bare, empty = _fsm(), _fsm({})
        a, b = check_fsm(bare), check_fsm(empty)
        assert a.as_dict() == b.as_dict()
        assert a.as_verdict() == b.as_verdict()
        assert a.repair_text() == b.repair_text()
        assert [
            (f.severity, f.code, f.state, f.message, f.fix) for f in a.findings
        ] == [(f.severity, f.code, f.state, f.message, f.fix) for f in b.findings]

    def test_a_role_beside_the_other_findings_does_not_move_them(self):
        base = _fsm()
        with_role = copy.deepcopy(base)
        with_role["roles"] = {"unused": {"persona": "p"}}
        before = [f for f in check_fsm(base).findings]
        after = [f for f in check_fsm(with_role).findings if f.code != "unused-role"]
        assert before == after

    def test_no_shipped_fsm_without_roles_gets_the_finding(self):
        """Every example and fixture FSM: none declares roles yet, so none is touched."""
        seen = 0
        for path in sorted(
            [*REPO.glob("examples/**/*.json"), *REPO.glob("tests/fixtures/**/*.json")]
        ):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if not (
                isinstance(data, dict) and "states" in data and "initial_state" in data
            ):
                continue
            seen += 1
            if data.get("roles"):
                continue
            assert _unused(check_fsm(data)) == [], path
        assert seen >= 20  # the walk really reached the corpus


def test_the_rule_module_imports_first_without_a_cycle():
    """``roles.py`` takes ``CheckFinding`` from ``check.py`` and ``check_fsm`` imports the rule
    lazily: importing the rule module alone, in a fresh interpreter, must work."""
    code = (
        "import fsm_llm.core.verify.roles as r; "
        "from fsm_llm.core.verify.check import check_fsm; "
        "print(r.unused_role_findings.__name__)"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "unused_role_findings"
