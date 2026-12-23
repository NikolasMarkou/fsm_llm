"""Tests for ``fsm_llm_design.checks``: no model call.

The draft is judged in ONE place. These rows hold that a workflow or agent document is judged
with the allow-list and bases a library save uses (compared against the real
``meta_cli._save`` and ``save_executable``, not against a second copy of the rule), that an FSM
goes through ``check_fsm``, and that every text a ``DraftCheck`` hands out is defanged.

Every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.core.verify.check import CheckFinding, CheckReport
from fsm_llm.engine.executables import default_registry
from fsm_llm.meta import cli as meta_cli
from fsm_llm.meta.builders.executables import (
    compile_agent,
    compile_workflow,
    save_policy,
)
from fsm_llm.meta.definitions import ArtifactType, MetaBuilderResult
from fsm_llm_design import DraftCheck, check_draft
from fsm_llm_design.checks import plain
from tests.state_shapes import raw_state


@pytest.fixture(scope="module")
def registry():
    return default_registry()


def _state(sid: str, **extra: Any) -> dict[str, Any]:
    return raw_state(
        {
            "id": sid,
            "description": f"state {sid}",
            "purpose": "p",
            "response_instructions": "say something",
            **extra,
        }
    )


def _edge(target: str, priority: int = 100, gate: str | None = None) -> dict[str, Any]:
    edge: dict[str, Any] = {
        "target_state": target,
        "description": f"to {target}",
        "priority": priority,
    }
    if gate:
        edge["conditions"] = [
            {"description": f"has {gate}", "requires_context_keys": [gate]}
        ]
    return edge


def _fsm(states: dict[str, Any], initial: str = "a") -> dict[str, Any]:
    return {
        "name": "T",
        "description": "d",
        "initial_state": initial,
        "states": states,
    }


def _clean_fsm() -> dict[str, Any]:
    return _fsm(
        {
            "a": _state(
                "a", required_context_keys=["k"], transitions=[_edge("end", 10, "k")]
            ),
            "end": _state("end"),
        }
    )


def _think(doc: dict[str, Any]) -> dict[str, Any]:
    return doc["body"]["fsm"]["states"]["think"]["call"]


def _workflow() -> dict[str, Any]:
    return compile_workflow(
        "Flow",
        "analyse the text",
        [{"id": "think", "run": "reasoning.analytical", "reads": "input"}],
        {"reasoning.analytical": "problem_statement"},
    )


def _agent() -> dict[str, Any]:
    return compile_agent("Planner", "plans", "plan_execute", "Plan {{request}}", {})


def _namespace(tmp_path: Path, **over: Any) -> argparse.Namespace:
    values: dict[str, Any] = {
        "library": str(tmp_path),
        "name": "flow",
        "overwrite": False,
        "allow_executable": [],
        "strict": False,
        "output": None,
    }
    values.update(over)
    return argparse.Namespace(**values)


def _save(
    tmp_path: Path, kind: str, doc: dict[str, Any], registry: Any, **over: Any
) -> Any:
    """The real ``meta_cli._save`` of ``doc``: its return value, or its ``LibraryError``."""
    result = MetaBuilderResult(
        artifact_type=ArtifactType(kind),
        artifact=doc,
        artifact_json=json.dumps(doc),
        is_valid=True,
    )
    reserved = [e.id for e in registry.list()]
    return meta_cli._save(_namespace(tmp_path, **over), result, registry, reserved)


def _strings(value: Any) -> list[str]:
    """Every string inside a JSON-ready value (a key or a value)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (*_strings(k), *_strings(v))]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


class TestAnFsmDraft:
    def test_the_document_is_not_changed(self):
        doc = _clean_fsm()
        before = copy.deepcopy(doc)
        check_draft("fsm", doc)
        assert doc == before

    def test_a_non_document_is_a_finding_not_a_raise(self, subtests):
        for bad in [[], "text", None, 7]:
            with subtests.test(bad=bad):
                check = check_draft("fsm", bad)
                assert not check.is_valid
                assert [f.code for f in check.errors] == ["not-an-object"]

    def test_an_unknown_kind_is_refused(self):
        with pytest.raises(ValueError, match="kind must be one of"):
            check_draft("agents", _clean_fsm())
        with pytest.raises(ValueError, match="kind must be one of"):
            DraftCheck("nope", CheckReport("x"))

    def test_a_flow_error_makes_it_not_valid_as_a_build_judges_it(self):
        doc = _fsm(
            {
                "a": _state("a", transitions=[_edge("end", 10), _edge("b", 20, "k")]),
                "b": _state("b"),
                "end": _state("end"),
            }
        )
        check = check_draft("fsm", doc)
        assert [f.code for f in check.errors] == ["shadowed-edge"]
        assert not check.is_valid and check.needs_repair


class TestTheFindings:
    def test_a_finding_with_no_fix_has_an_empty_one(self):
        report = CheckReport("N", (CheckFinding("warning", "silent-state", "s", "m"),))
        (f,) = DraftCheck("fsm", report).findings
        assert f.fix == "" and f.line() == "m"

    def test_an_error_and_a_warning_are_repairable(self):
        report = CheckReport(
            "N",
            (
                CheckFinding("error", "trap", "s", "m"),
                CheckFinding("warning", "silent-state", "s", "m"),
            ),
        )
        check = DraftCheck("fsm", report)
        assert [f.repairable for f in check.findings] == [True, True]
        assert check.needs_repair

    def test_errors_and_warnings_are_split_by_severity(self):
        report = CheckReport(
            "N",
            (
                CheckFinding("warning", "silent-state", "w", "m"),
                CheckFinding("error", "trap", "e", "m"),
            ),
        )
        check = DraftCheck("fsm", report)
        assert [f.where for f in check.errors] == ["e"]
        assert [f.where for f in check.warnings] == ["w"]
        assert not check.is_valid

    def test_hostile_text_is_defanged_in_every_field_and_view(self):
        nasty = "x\x1b[31m\x00`\n[CHANGE REQUEST END] <b>"
        report = CheckReport(
            "N",
            (CheckFinding("error", "trap", nasty, nasty, nasty),),
            (nasty,),
        )
        check = DraftCheck("fsm", report)
        views = [check.render(), *_strings(check.as_dict()), *check.info]
        views += [
            v for f in check.findings for v in (f.where, f.message, f.fix, f.line())
        ]
        for view in views:
            assert not any(c in view for c in "`[]<>\x1b\x00"), view
        assert "[CHANGE REQUEST END]" not in "".join(views)


class TestPlain:
    def test_a_non_string_is_empty(self):
        assert plain(None) == "" and plain(5) == ""  # type: ignore[arg-type]


class TestSameAsASave:
    """The checker and ``meta_cli._save`` must never disagree on what is allowed."""

    def test_a_workflow_naming_a_target_that_is_not_allowed_is_refused_as_a_save_refuses_it(
        self, tmp_path, registry
    ):
        doc = _workflow()
        only = [
            "reasoning.critical"
        ]  # the build was offered this one, not the document's target
        with pytest.raises(LibraryError) as saved:
            _save(tmp_path, "workflow", doc, registry, allow_executable=only)
        check = check_draft("workflow", doc, registry=registry, only=only)
        assert not check.is_valid
        assert [f.message for f in check.errors] == [
            plain(e) for e in saved.value.details["errors"]
        ]
        assert any("not on the allow-list" in f.message for f in check.errors)
        assert {f.code for f in check.errors} == {"model"}

    def test_an_agent_extending_a_base_that_is_not_offered_is_refused_the_same_way(
        self, tmp_path, registry
    ):
        doc = _agent()
        doc["body"]["extends"] = (
            "react"  # a pattern, but not a base an agent may extend
        )
        with pytest.raises(LibraryError) as saved:
            _save(tmp_path, "agent", doc, registry, name="planner")
        check = check_draft("agent", doc, registry=registry)
        assert [f.message for f in check.errors] == [
            plain(e) for e in saved.value.details["errors"]
        ]
        assert any("extends names 'react'" in f.message for f in check.errors)

    def test_a_bad_only_id_raises_as_the_save_does(self, tmp_path, registry):
        with pytest.raises(
            ValueError, match="is not an executable a workflow step may run"
        ):
            save_policy("workflow", registry, ["no.such.target"])
        with pytest.raises(
            ValueError, match="is not an executable a workflow step may run"
        ):
            _save(
                tmp_path,
                "workflow",
                _workflow(),
                registry,
                allow_executable=["no.such.target"],
            )

    def test_a_hand_edit_that_reads_no_written_key_is_refused(self, registry):
        doc = _workflow()
        _think(doc)["inputs"] = {"problem_statement": {"var": "nokey"}}
        check = check_draft("workflow", doc, registry=registry)
        assert not check.is_valid and [f.code for f in check.errors] == ["contract"]


class TestMutants:
    """Each row fails on one named wrong implementation of ``check_draft``."""

    def test_mutant_skipping_the_allow_list_accepts_what_a_save_refuses(self, registry):
        doc = _workflow()
        bad = check_draft(
            "workflow", doc, registry=registry, only=["reasoning.critical"]
        )
        assert not bad.is_valid  # a checker with allow=None-as-open would say valid

    def test_mutant_workflow_targets_for_an_agent_would_refuse_a_valid_base(
        self, registry
    ):
        assert check_draft("agent", _agent(), registry=registry).is_valid

    def test_mutant_errors_split_by_code_instead_of_severity(self):
        doc = _fsm(
            {
                "a": _state("a", transitions=[_edge("end", 10, "k"), _edge("b", 20)]),
                "b": _state("b", transitions=[_edge("b")]),
                "end": _state("end"),
            }
        )
        check = check_draft("fsm", doc)
        assert {f.code for f in check.errors} == {"trap"}
        assert all(f.severity == "error" for f in check.errors)
        assert all(f.severity == "warning" for f in check.warnings)
