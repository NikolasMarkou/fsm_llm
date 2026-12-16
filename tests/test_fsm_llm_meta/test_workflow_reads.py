"""A built workflow step reads every source the model lists, joined into its one input (plan 276ef57a, step 25, D-071).

Before: a step read ONE earlier answer, so a draft step saw a one-word urgency and no complaint (27b), a
verdict saw one view (9b), and a complaint workflow answered "Friday". Now ``reads`` is a list; one
source is read as it stands, two or more are joined into ONE text of labelled parts that code writes.
Rows run the real compiler, the real check and a real run through the registry.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.meta_builder.specs import _WorkflowSpec
from fsm_llm.agents.meta_builders.executables import (
    REQUEST_LABEL,
    Target,
    assemble_workflow,
    check_document,
    compile_workflow,
)
from fsm_llm.agents.meta_prompts import _ARTIFACT_SCHEMAS, _type_example
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.testing import ScriptedLLM

TAKES = {"summarize_text": "text", "classify_urgency": "text", "draft_reply": "text"}
IDS = list(TAKES)


def _steps(*reads: list[str] | str) -> list[dict[str, Any]]:
    ids = ["a", "b", "c", "d"]
    runs = ["summarize_text", "classify_urgency", "draft_reply", "draft_reply"]
    return [{"id": ids[i], "run": runs[i], "reads": r} for i, r in enumerate(reads)]


def _step(doc: dict[str, Any], step_id: str) -> dict[str, Any]:
    return doc["body"]["fsm"]["states"][step_id]["call"]


def _parts(step: dict[str, Any]) -> list[tuple[str, str]]:
    (expression,) = step["inputs"].values()
    pieces = expression["cat"]
    return [
        (pieces[i].removesuffix(":\n"), pieces[i + 1]["var"])
        for i in range(1, len(pieces), 3)
    ]


def _echo(name: str) -> dict[str, Any]:
    """A target that answers ``name(<its input>)`` with no model call."""
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": name,
        "name": name,
        "description": "d",
        "contract": {"inputs": ["text"], "outputs": ["out"]},
        "body": {
            "fsm": {
                "name": name,
                "description": "d",
                "initial_state": "only",
                "states": {
                    "only": {
                        "id": "only",
                        "description": "d",
                        "purpose": "p",
                        "response_instructions": "",
                        "set": {"out": {"cat": [f"{name}(", {"var": "text"}, ")"]}},
                    }
                },
            }
        },
    }


class TestTheCompiledInput:
    def test_one_source_is_read_as_it_stands(self) -> None:
        doc = compile_workflow("W", "d", _steps(["input"], ["a"]), TAKES)
        assert _step(doc, "a")["inputs"] == {"text": {"var": "text"}}
        assert _step(doc, "b")["inputs"] == {"text": {"var": "executable_a_answer"}}

    def test_two_sources_are_one_input_of_two_labelled_parts(self) -> None:
        doc = compile_workflow("W", "d", _steps(["input"], ["input", "a"]), TAKES)
        step = _step(doc, "b")
        assert list(step["inputs"]) == ["text"]
        assert _parts(step) == [
            (REQUEST_LABEL, "text"),
            ("Result of step a", "executable_a_answer"),
        ]

    def test_the_order_the_model_listed_is_the_order_of_the_parts(self) -> None:
        doc = compile_workflow(
            "W", "d", _steps(["input"], ["input", "a"], ["b", "input", "a"]), TAKES
        )
        assert [k for _, k in _parts(_step(doc, "c"))] == [
            "executable_b_answer",
            "text",
            "executable_a_answer",
        ]

    def test_the_input_name_is_the_one_the_target_takes(self) -> None:
        doc = compile_workflow(
            "W",
            "d",
            _steps(["input"], ["input", "a"]),
            {**TAKES, "classify_urgency": "problem"},
        )
        assert list(_step(doc, "b")["inputs"]) == ["problem"]

    def test_a_string_is_one_source_for_a_caller_that_still_writes_one(self) -> None:
        doc = compile_workflow("W", "d", _steps("input", "a"), TAKES)
        assert _step(doc, "b")["inputs"] == {"text": {"var": "executable_a_answer"}}

    def test_the_document_header_is_not_the_input_name(self) -> None:
        doc = compile_workflow("My Flow", "d", _steps(["input"], ["input", "a"]), TAKES)
        assert (doc["name"], doc["id"]) == ("My Flow", "my_flow")

    def test_a_step_id_in_a_label_is_defanged_and_the_label_fits(self) -> None:
        sid = "x" * 100
        doc = compile_workflow(
            "W",
            "d",
            [
                {"id": sid, "run": "summarize_text", "reads": ["input"]},
                {"id": "b", "run": "draft_reply", "reads": ["input", sid]},
            ],
            TAKES,
        )
        (label, _) = _parts(_step(doc, "b"))[1]
        assert label == "Result of step " + "x" * 40
        assert len(label) <= 80 and "\n" not in label


class TestTheRealCheck:
    def test_a_compiled_joined_document_passes_the_model_check(self) -> None:
        doc = compile_workflow(
            "W", "d", _steps(["input"], ["input", "a"], ["input", "a", "b"]), TAKES
        )
        report = check_document(doc, IDS)
        assert report.errors == [], report.errors

    @pytest.mark.parametrize(
        "key", ["executable_draft_reply_answer", "executable_c_answer"]
    )
    def test_a_part_that_names_a_key_no_earlier_step_writes_is_reported(
        self, key: str
    ) -> None:
        doc = compile_workflow(
            "W", "d", _steps(["input"], ["input", "a"], ["input"]), TAKES
        )
        _step(doc, "b")["inputs"]["text"]["cat"][5] = {"var": key}
        report = check_document(doc, IDS)
        assert any(key in f.message for f in report.findings), report.findings


class TestARunSeesTheJoinedInput:
    def test_the_last_step_gets_the_request_and_both_earlier_answers(self) -> None:
        registry = ExecutableRegistry()
        for name in IDS:
            registry.add_document(_echo(name))
        doc = compile_workflow(
            "Flow",
            "d",
            _steps(["input"], ["input", "a"], ["input", "a", "b"]),
            TAKES,
        )
        registry.add_document(doc)
        result = registry.get("flow").run(
            {"text": "late"},
            context=RunContext(registry=registry, llm_interface=ScriptedLLM()),
        )

        a = "summarize_text(late)"
        b = f"classify_urgency(Original request:\nlate\n\nResult of step a:\n{a})"
        assert result.status.value == "ok"
        assert result.outputs["executable_c_answer"] == (
            f"draft_reply(Original request:\nlate\n\nResult of step a:\n{a}"
            f"\n\nResult of step b:\n{b})"
        )


def _assembled(*steps: tuple[str, str, Any]) -> tuple[list[str], Any]:
    return assemble_workflow("W", "d", steps, [Target(i, "text", "") for i in IDS])


class TestTheAssembly:
    def test_reads_is_stored_as_a_list(self) -> None:
        errors, draft = _assembled(
            ("a", "summarize_text", "input"),
            ("b", "classify_urgency", ["input", "a"]),
        )
        assert errors == []
        states = draft.document["body"]["fsm"]["states"]
        assert _parts(_step(draft.document, "b")) == [
            (REQUEST_LABEL, "text"),
            ("Result of step a", "executable_a_answer"),
        ]
        assert states["a"]["call"]["inputs"] == {"text": {"var": "text"}}

    def test_a_string_is_split_at_commas_blanks_and_repeats_dropped(self) -> None:
        _, draft = _assembled(
            ("a", "summarize_text", "input"),
            ("b", "classify_urgency", " input , a,, input "),
        )
        assert _parts(_step(draft.document, "b")) == [
            (REQUEST_LABEL, "text"),
            ("Result of step a", "executable_a_answer"),
        ]

    def test_nothing_listed_means_the_input(self) -> None:
        _, draft = _assembled(("a", "summarize_text", []))
        assert _step(draft.document, "a")["inputs"] == {"text": {"var": "text"}}

    def test_one_unknown_source_among_good_ones_is_refused_by_name(self) -> None:
        errors, draft = _assembled(
            ("a", "summarize_text", "input"),
            ("b", "classify_urgency", ["input", "zzz", "a"]),
        )
        assert len(errors) == 1 and "reads 'zzz'" in errors[0]
        assert "b" not in draft.document["body"]["fsm"]["states"]

    def test_a_step_that_reads_itself_or_a_later_one_is_refused(self) -> None:
        errors, _ = _assembled(
            ("a", "summarize_text", "input"),
            ("b", "classify_urgency", ["input", "b"]),
        )
        assert len(errors) == 1 and "reads 'b'" in errors[0]

    def test_a_refused_step_takes_the_steps_that_read_it_with_it(self) -> None:
        errors, draft = _assembled(
            ("a", "summarize_text", "zzz"),
            ("b", "classify_urgency", ["input", "a"]),
            ("c", "draft_reply", ["input"]),
        )
        assert len(errors) == 2
        assert "a" not in draft.document["body"]["fsm"]["states"]
        assert "c" in draft.document["body"]["fsm"]["states"]

    def test_the_summary_lists_every_source(self) -> None:
        _, draft = _assembled(
            ("a", "summarize_text", "input"),
            ("b", "classify_urgency", ["input", "a"]),
        )
        assert "  - b: runs classify_urgency, reads input, a" in draft.review

    def test_a_built_joined_workflow_validates_and_compiles_the_parts(self) -> None:
        errors, draft = _assembled(
            ("a", "summarize_text", "input"), ("b", "draft_reply", ["input", "a"])
        )
        assert errors == [] and draft.errors == []
        assert _parts(_step(draft.document, "b")) == [
            (REQUEST_LABEL, "text"),
            ("Result of step a", "executable_a_answer"),
        ]


class TestWhatTheModelIsAsked:
    def test_the_reply_schema_takes_a_list_of_strings(self) -> None:
        schema = _ARTIFACT_SCHEMAS[ArtifactType.WORKFLOW]
        reads = schema["properties"]["steps"]["items"]["properties"]["reads"]
        assert reads == {"type": "array", "items": {"type": "string"}}

    def test_the_spec_reads_a_list_or_a_string(self) -> None:
        listed = _WorkflowSpec.model_validate(
            {"steps": [{"id": "a", "run": "x", "reads": ["input", "q"]}]}
        )
        single = _WorkflowSpec.model_validate(
            {"steps": [{"id": "a", "run": "x", "reads": "input"}]}
        )
        assert listed.steps[0].reads == ["input", "q"]
        assert single.steps[0].reads == "input"

    def test_the_example_lists_the_request_beside_the_earlier_step(self) -> None:
        text = _type_example(
            ArtifactType.WORKFLOW,
            [Target("one", "text", ""), Target("two", "text", "")],
        )
        assert '"reads": ["input", "first"]' in text
        assert "lists input too" in text
        assert "ONE earlier" not in text

    def test_a_reads_that_is_neither_text_nor_a_list_of_text_is_refused(
        self, subtests
    ) -> None:
        for bad in [{"reads": 3}, {"reads": [1]}, {"reads": {"a": "b"}}]:
            with subtests.test(bad=bad):
                with pytest.raises(Exception, match="reads"):
                    _WorkflowSpec.model_validate(
                        {"steps": [{"id": "a", "run": "x", **bad}]}
                    )


def test_a_read_of_a_key_nothing_writes_is_refused_for_a_model_document() -> None:
    doc = compile_workflow(
        "x", "d", [{"id": "a", "run": "summarize_text", "reads": ["zz"]}], TAKES
    )
    report = check_document(doc, IDS)

    assert not report.is_valid
    assert "undeclared-input" in report.errors[0]


def test_a_converted_workflow_with_a_hyphen_id_is_read_by_the_design_chat(
    tmp_path: Any,
) -> None:
    import json

    from fsm_llm.agents.meta_design.decompile_read import read_workflow
    from fsm_llm.core.verify.upgrade import upgrade_executable_file

    def step(target: str, after: str, **more: Any) -> dict[str, Any]:
        return {
            "type": "ExecutableStep",
            "target": target,
            "inputs": {"text": "text"},
            "returns": {},
            "error_step_id": None,
            "success_step_id": after,
            **more,
        }

    parts = {"text": [{"label": "Earlier", "key": "executable_s-1_answer"}]}
    document = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "flow",
        "name": "Flow",
        "description": "Two steps",
        "contract": {"inputs": ["text"], "outputs": ["executable_s2_answer"]},
        "requires": {"tools": "none", "executables": ["summarize_text"]},
        "body": {
            "initial_step_id": "s-1",
            "steps": {
                "s-1": step("summarize_text", "s2"),
                "s2": step("draft_reply", "done", inputs={}, input_parts=parts),
                "done": {"type": "AutoStep", "next_step_id": ""},
            },
        },
    }
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert upgrade_executable_file(str(path)).rewritten

    why: list[str] = []
    spec = read_workflow(json.loads(path.read_text("utf-8")), set(IDS), why)

    assert spec is not None, why
