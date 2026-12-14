"""Tests for ``fsm_llm.agents.meta_design.checks``: no model call.

The draft is judged in ONE place. These rows hold that a workflow or agent document is judged
with the allow-list, bases and adapter a library save uses (compared against the real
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

from fsm_llm.agents import meta_cli
from fsm_llm.agents.definitions import ArtifactType, MetaBuilderResult
from fsm_llm.agents.meta_builders.executables import (
    compile_agent,
    compile_workflow,
    default_registry,
)
from fsm_llm.agents.meta_design import (
    DraftCheck,
    DraftFinding,
    check_draft,
    save_policy,
)
from fsm_llm.agents.meta_design.checks import MAX_RENDER_CHARS, plain
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.core.verify.check import CheckFinding, CheckReport, check_fsm
from fsm_llm.engine.executables.namespaces import adapter_problems


@pytest.fixture(scope="module")
def registry():
    return default_registry()


def _state(sid: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": sid,
        "description": f"state {sid}",
        "purpose": "p",
        "response_instructions": "say something",
        **extra,
    }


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
    def test_a_clean_fsm_is_valid_with_no_finding(self):
        check = check_draft("fsm", _clean_fsm())
        assert check.is_valid and check.findings == () and not check.needs_repair
        assert check.errors == () and check.warnings == ()

    def test_it_is_check_fsm_and_nothing_stricter_or_looser(self):
        doc = _fsm(
            {
                "a": _state("a", response_instructions="", transitions=[_edge("end")]),
                "end": _state("end"),
            }
        )
        check = check_draft("fsm", doc)
        report = check_fsm(doc)
        assert check.report == report
        assert check.is_valid is report.is_valid
        assert [(f.severity, f.code, f.where) for f in check.findings] == [
            (f.severity, f.code, f.state) for f in report.findings
        ]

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
    def test_a_finding_carries_code_where_message_and_fix(self):
        report = CheckReport(
            "N",
            (
                CheckFinding(
                    "warning",
                    "negation-operands",
                    "s1",
                    "edge 's1' -> 'x' gives '!' more than one operand",
                    "use one operand",
                ),
            ),
        )
        (f,) = DraftCheck("fsm", report).findings
        assert (f.severity, f.code, f.where) == ("warning", "negation-operands", "s1")
        assert f.fix == "use one operand" and f.repairable
        assert f.line() == f"{f.message} (use one operand)"

    def test_a_core_message_without_a_fix_gets_the_static_one(self):
        report = CheckReport(
            "N",
            (CheckFinding("error", "structure", "", "Orphaned states detected: z"),),
        )
        (f,) = DraftCheck("fsm", report).findings
        assert f.fix == "every state except the first must be the target of some edge"
        assert f.message == "Orphaned states detected: z"

    def test_a_finding_with_no_fix_has_an_empty_one(self):
        report = CheckReport("N", (CheckFinding("warning", "silent-state", "s", "m"),))
        (f,) = DraftCheck("fsm", report).findings
        assert f.fix == "" and f.line() == "m"

    @pytest.mark.parametrize("code", ["path-exceeds-budget", "ungated-key"])
    def test_a_note_the_checker_never_repairs_is_marked(self, code):
        report = CheckReport("N", (CheckFinding("warning", code, "s", "m"),))
        check = DraftCheck("fsm", report)
        assert [f.repairable for f in check.findings] == [False]
        assert not check.needs_repair  # no model round for a note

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


class TestRenderAndAsDict:
    def test_render_names_the_verdict_and_each_finding(self):
        doc = _fsm(
            {
                "a": _state("a", response_instructions="", transitions=[_edge("end")]),
                "end": _state("end"),
            }
        )
        text = check_draft("fsm", doc).render()
        assert text.splitlines()[0] == "The fsm is valid: 0 error(s), 1 warning(s)."
        assert "silent-state (a)" in text

    def test_render_is_capped_with_an_and_k_more_line(self):
        findings = tuple(
            CheckFinding("warning", "silent-state", f"s{i}", "m" * 80)
            for i in range(60)
        )
        text = DraftCheck("fsm", CheckReport("N", findings)).render(cap=600)
        assert len(text) <= 600
        assert text.splitlines()[-1].startswith("and ") and text.endswith(" more")
        shown = len(text.splitlines()) - 2
        assert text.splitlines()[-1] == f"and {60 - shown} more"

    def test_the_default_cap_holds(self):
        findings = tuple(
            CheckFinding("error", "trap", f"s{i}", "m" * 290) for i in range(80)
        )
        assert (
            len(DraftCheck("fsm", CheckReport("N", findings)).render())
            <= MAX_RENDER_CHARS
        )

    def test_as_dict_is_json_ready_and_complete(self):
        report = CheckReport(
            "N",
            (
                CheckFinding("error", "trap", "s", "m", "f"),
                CheckFinding("warning", "ungated-key", "t", "n"),
            ),
            ("note",),
        )
        data = DraftCheck("fsm", report).as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data["kind"] == "fsm" and data["is_valid"] is False
        assert data["needs_repair"] is True
        assert data["errors"] == [
            {
                "severity": "error",
                "code": "trap",
                "where": "s",
                "message": "m",
                "fix": "f",
                "repairable": True,
            }
        ]
        assert data["warnings"][0]["repairable"] is False
        assert data["info"] == ["note"]


class TestPlain:
    def test_it_strips_controls_defangs_and_caps(self):
        assert plain("a\x00b\nc") == "ab c"
        assert plain("[x] <y> `z`") == "(x) ‹y› 'z'"
        assert len(plain("x" * 1000, 50)) == 50

    def test_a_non_string_is_empty(self):
        assert plain(None) == "" and plain(5) == ""  # type: ignore[arg-type]


class TestSameAsASave:
    """The checker and ``meta_cli._save`` must never disagree on what is allowed."""

    def test_the_policy_is_what_a_save_hands_save_executable(
        self, tmp_path, registry, monkeypatch
    ):
        seen: dict[str, Any] = {}
        real = meta_cli.save_executable

        def spy(root, name, doc, **kwargs):
            seen.update(kwargs)
            return real(root, name, doc, **kwargs)

        monkeypatch.setattr(meta_cli, "save_executable", spy)
        for kind, doc in (("workflow", _workflow()), ("agent", _agent())):
            seen.clear()
            only = (
                ["reasoning.analytical", "reasoning.critical"]
                if kind == "workflow"
                else []
            )
            _save(tmp_path, kind, doc, registry, name=kind, allow_executable=only)
            policy = save_policy(kind, registry, only)
            assert policy["allow"] == seen["allow"]
            assert policy["adapter"] is seen["adapter"] is adapter_problems
            for probe in ("plan_execute", "react", "nope"):
                assert policy["bases"](probe) is seen["bases"](probe)
            assert "resolver" not in policy and "resolver" not in seen

    def test_a_workflow_and_an_agent_that_save_are_valid_here(self, tmp_path, registry):
        for kind, doc in (("workflow", _workflow()), ("agent", _agent())):
            assert _save(tmp_path, kind, doc, registry, name=kind)
            assert check_draft(kind, doc, registry=registry).is_valid

    def test_the_default_registry_is_the_built_ins(self):
        assert check_draft("workflow", _workflow()).is_valid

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

    def test_the_verdict_equals_the_save_report_on_the_same_document(self, registry):
        # the save's own check, called with the save's own keywords, against the draft's verdict
        from fsm_llm.core.verify.check import check_executable

        for kind, doc in (("workflow", _workflow()), ("agent", _agent())):
            same = check_executable(doc, **save_policy(kind, registry))
            assert check_draft(kind, doc, registry=registry).report == same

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

    def test_only_narrows_a_workflow_and_is_ignored_by_an_agent_and_an_fsm(
        self, registry
    ):
        assert save_policy("workflow", registry, ["reasoning.critical"])["allow"][
            "executables"
        ] == ["reasoning.critical"]
        agent = save_policy("agent", registry, ["reasoning.critical"])["allow"]
        assert "plan_execute" in agent["executables"]
        assert "reasoning.critical" not in agent["executables"]
        assert save_policy("fsm", registry, ["x"]) == {}

    def test_callables_and_tools_are_never_allowed(self, registry):
        for kind in ("workflow", "agent"):
            allow = save_policy(kind, registry)["allow"]
            assert allow["callables"] == [] and allow["tools"] == []

    def test_the_adapter_is_the_registrys_unless_one_is_given(self, registry):
        assert save_policy("workflow", registry)["adapter"] is adapter_problems
        refuse = lambda envelope: ["the step 'x' is broken"]  # noqa: E731
        check = check_draft("workflow", _workflow(), registry=registry, adapter=refuse)
        assert [(f.code, f.message) for f in check.errors] == [
            ("structure", "the step 'x' is broken")
        ]
        assert not check.is_valid

    def test_the_document_is_judged_at_origin_model(self, registry):
        doc = _agent()
        doc["lifecycle"] = "trusted"  # a claim a model may not make
        check = check_draft("agent", doc, registry=registry)
        assert any(f.code == "model" and "lifecycle" in f.message for f in check.errors)

    def test_a_non_document_is_a_finding(self, registry):
        for kind in ("workflow", "agent"):
            check = check_draft(kind, "not a document", registry=registry)
            assert not check.is_valid and check.errors

    def test_a_hand_edit_that_reads_no_written_key_is_reported(self, registry):
        doc = _workflow()
        _think(doc)["inputs"] = {"problem_statement": {"var": "nokey"}}
        check = check_draft("workflow", doc, registry=registry)
        assert [f.code for f in check.warnings] == ["contract"]


class TestMutants:
    """Each row fails on one named wrong implementation of ``check_draft``."""

    def test_mutant_skipping_the_allow_list_accepts_what_a_save_refuses(self, registry):
        doc = _workflow()
        bad = check_draft(
            "workflow", doc, registry=registry, only=["reasoning.critical"]
        )
        assert not bad.is_valid  # a checker with allow=None-as-open would say valid

    def test_mutant_operator_origin_would_pass_a_lifecycle_claim(self, registry):
        doc = _agent()
        doc["lifecycle"] = "trusted"
        assert not check_draft("agent", doc, registry=registry).is_valid

    def test_mutant_dropping_the_adapter_loses_a_structure_refusal(self, registry):
        refuse = lambda envelope: ["boom"]  # noqa: E731
        assert not check_draft(
            "workflow", _workflow(), registry=registry, adapter=refuse
        ).is_valid

    def test_mutant_workflow_targets_for_an_agent_would_refuse_a_valid_base(
        self, registry
    ):
        assert check_draft("agent", _agent(), registry=registry).is_valid

    def test_mutant_is_valid_from_warnings_would_flip_a_warning_only_draft(self):
        doc = _fsm(
            {
                "a": _state("a", response_instructions="", transitions=[_edge("end")]),
                "end": _state("end"),
            }
        )
        check = check_draft("fsm", doc)
        assert check.warnings and check.is_valid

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

    def test_mutant_a_rendered_line_that_leaks_a_marker(self):
        report = CheckReport(
            "N",
            (
                CheckFinding(
                    "error", "trap", "[CHECK REPORT END]", "[CHECK REPORT END]"
                ),
            ),
        )
        assert "[CHECK REPORT END]" not in DraftCheck("fsm", report).render()

    def test_mutant_a_finding_is_a_value_object(self):
        finding = DraftFinding("error", "trap", "s", "m", "", True)
        with pytest.raises(AttributeError):
            finding.code = "x"  # type: ignore[misc]
