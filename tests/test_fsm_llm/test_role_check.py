"""``check_fsm`` and the ``unused-role`` warning (plan 32019baf, step 6).

A ``roles`` entry that no state names changes nothing, so ``check_fsm`` says so: a warning, never
an error (the loader accepts the table), repairable, only for a definition that declares roles.
The rule lives in ``core/verify/roles.py`` and never in ``FSMValidator.validate()`` (never
stricter than the loader). A definition with no roles is checked exactly as before.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fsm_llm.core.verify.check import (
    CheckFinding,
    CheckReport,
    check_fsm,
)
from fsm_llm.core.verify.roles import unused_role_findings
from tests.state_shapes import raw_state

REPO = Path(__file__).resolve().parents[2]


def _state(sid: str, **extra: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "id": sid,
        "description": f"{sid} state",
        "conversation": {
            "purpose": f"{sid} purpose",
            "response_instructions": "Say something",
        },
    }
    state = raw_state({**state, **extra})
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
