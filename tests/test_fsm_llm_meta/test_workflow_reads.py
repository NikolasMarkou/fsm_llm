"""A built workflow step reads every source the model lists, joined into its one input (plan 276ef57a, step 25, D-071).

Before: a step read ONE earlier answer, so a draft step saw a one-word urgency and no complaint (27b), a
verdict saw one view (9b), and a complaint workflow answered "Friday". Now ``reads`` is a list; one
source is the plain ``inputs`` entry (a saved document stays equal), two or more become ONE input of
labelled parts that code writes (``ExecutableStep.input_parts``). Rows run the real compiler, the real
check and a real run through the registry against recording executables.
"""

from __future__ import annotations

import asyncio
import copy
from typing import Any

import pytest

from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.meta_builder.specs import _WorkflowSpec
from fsm_llm.agents.meta_builders.executables import (
    REQUEST_LABEL,
    Target,
    check_document,
    compile_workflow,
)
from fsm_llm.agents.meta_builders.workflow import WorkflowArtifactBuilder
from fsm_llm.agents.meta_prompts import _ARTIFACT_SCHEMAS, _type_example
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.workflows import executable as _register_workflow_kind  # noqa: F401
from tests.test_fsm_llm_workflows.test_executable_step import _Code

TAKES = {"summarize_text": "text", "classify_urgency": "text", "draft_reply": "text"}
IDS = list(TAKES)


def _steps(*reads: list[str] | str) -> list[dict[str, Any]]:
    ids = ["a", "b", "c", "d"]
    runs = ["summarize_text", "classify_urgency", "draft_reply", "draft_reply"]
    return [{"id": ids[i], "run": runs[i], "reads": r} for i, r in enumerate(reads)]


def _step(doc: dict[str, Any], step_id: str) -> dict[str, Any]:
    return doc["body"]["steps"][step_id]


def _parts(step: dict[str, Any]) -> list[tuple[str, str]]:
    (parts,) = step["input_parts"].values()
    return [(p["label"], p["key"]) for p in parts]


class TestTheCompiledInput:
    def test_one_source_is_the_plain_inputs_entry_as_before(self) -> None:
        doc = compile_workflow("W", "d", _steps(["input"], ["a"]), TAKES)
        assert _step(doc, "a")["inputs"] == {"text": "text"}
        assert _step(doc, "b")["inputs"] == {"text": "executable_a_answer"}
        assert "input_parts" not in _step(doc, "a")
        assert "input_parts" not in _step(doc, "b")

    def test_two_sources_are_one_input_of_two_labelled_parts(self) -> None:
        doc = compile_workflow("W", "d", _steps(["input"], ["input", "a"]), TAKES)
        step = _step(doc, "b")
        assert step["inputs"] == {}
        assert list(step["input_parts"]) == ["text"]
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
        assert list(_step(doc, "b")["input_parts"]) == ["problem"]

    def test_a_string_is_one_source_for_a_caller_that_still_writes_one(self) -> None:
        doc = compile_workflow("W", "d", _steps("input", "a"), TAKES)
        assert _step(doc, "b")["inputs"] == {"text": "executable_a_answer"}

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

    def test_a_part_that_names_a_key_nothing_writes_is_refused(self) -> None:
        doc = compile_workflow("W", "d", _steps(["input"], ["input", "a"]), TAKES)
        _step(doc, "b")["input_parts"]["text"][1]["key"] = (
            "executable_draft_reply_answer"
        )
        errors = check_document(doc, IDS).errors
        assert any("reads 'executable_draft_reply_answer'" in e for e in errors), errors

    def test_a_part_that_names_a_later_step_is_refused(self) -> None:
        doc = compile_workflow(
            "W", "d", _steps(["input"], ["input", "a"], ["input"]), TAKES
        )
        _step(doc, "b")["input_parts"]["text"][1]["key"] = "executable_c_answer"
        assert check_document(doc, IDS).errors

    def test_a_document_written_before_the_change_still_passes(self) -> None:
        """The shape step 14 wrote: a later step reads ONE earlier answer by a plain `inputs` entry."""
        old = compile_workflow("W", "d", _steps(["input"], ["a"], ["b"]), TAKES)
        for sid in "abc":
            assert "input_parts" not in _step(old, sid)
        assert check_document(copy.deepcopy(old), IDS).errors == []


class TestARunSeesTheJoinedInput:
    def test_the_last_step_gets_the_request_and_both_earlier_answers(self) -> None:
        def run(text: str) -> tuple[list[_Code], Any]:
            codes = [_Code(i, inputs=("text",), answer=f"<{i}>") for i in IDS]
            registry = ExecutableRegistry()
            for code in codes:
                registry.register(code)
            doc = compile_workflow(
                "Flow",
                "d",
                _steps(["input"], ["input", "a"], ["input", "a", "b"]),
                TAKES,
            )
            registry.add_document(doc)
            result = asyncio.run(
                registry.get("flow").arun(
                    {"text": text}, context=RunContext(registry=registry)
                )
            )
            return codes, result

        codes, result = run("my parcel is late")
        by_id = {c.id: c for c in codes}
        assert by_id["summarize_text"].runs[0]["inputs"] == {
            "text": "my parcel is late"
        }
        assert by_id["classify_urgency"].runs[0]["inputs"] == {
            "text": "Original request:\nmy parcel is late\n\nResult of step a:\n<summarize_text>"
        }
        assert by_id["draft_reply"].runs[0]["inputs"] == {
            "text": "Original request:\nmy parcel is late\n\n"
            "Result of step a:\n<summarize_text>\n\n"
            "Result of step b:\n<classify_urgency>"
        }
        assert result.status.value == "ok"


class TestTheBuilder:
    def _builder(self) -> WorkflowArtifactBuilder:
        b = WorkflowArtifactBuilder([Target(i, "text", "") for i in IDS])
        return b.set_overview("W", "d")

    def test_reads_is_stored_as_a_list(self) -> None:
        b = self._builder().add_step("a", "summarize_text", "input")
        b.add_step("b", "classify_urgency", ["input", "a"])
        assert [s["reads"] for s in b.steps] == [["input"], ["input", "a"]]

    def test_a_string_is_split_at_commas_blanks_and_repeats_dropped(self) -> None:
        b = self._builder().add_step("a", "summarize_text")
        b.add_step("b", "classify_urgency", " input , a,, input ")
        assert b.steps[1]["reads"] == ["input", "a"]

    def test_nothing_listed_means_the_input(self) -> None:
        b = self._builder().add_step("a", "summarize_text", [])
        assert b.steps[0]["reads"] == ["input"]

    def test_one_unknown_source_among_good_ones_is_refused_by_name(self) -> None:
        from fsm_llm.agents.exceptions import BuilderError

        b = self._builder().add_step("a", "summarize_text")
        with pytest.raises(BuilderError, match="reads 'zzz'"):
            b.add_step("b", "classify_urgency", ["input", "zzz", "a"])
        assert [s["id"] for s in b.steps] == ["a"]

    def test_a_step_that_reads_itself_or_a_later_one_is_refused(self) -> None:
        from fsm_llm.agents.exceptions import BuilderError

        b = self._builder().add_step("a", "summarize_text")
        with pytest.raises(BuilderError):
            b.add_step("b", "classify_urgency", ["input", "b"])

    def test_removing_a_step_removes_every_step_that_reads_it_in_a_list(self) -> None:
        b = self._builder().add_step("a", "summarize_text")
        b.add_step("b", "classify_urgency", ["input", "a"])
        b.add_step("c", "draft_reply", ["input"])
        b.remove_step("a")
        assert [s["id"] for s in b.steps] == ["c"]

    def test_the_summary_lists_every_source(self) -> None:
        b = self._builder().add_step("a", "summarize_text")
        b.add_step("b", "classify_urgency", ["input", "a"])
        assert "  - b: runs classify_urgency, reads input, a" in b.get_summary("full")

    def test_a_built_joined_workflow_validates_and_compiles_the_parts(self) -> None:
        b = self._builder().add_step("a", "summarize_text")
        b.add_step("b", "draft_reply", ["input", "a"])
        assert b.validate_complete() == []
        assert _parts(_step(b.to_dict(), "b")) == [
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
