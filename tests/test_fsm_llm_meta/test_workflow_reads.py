"""A built workflow step reads every source the model lists, joined into its one input (plan 276ef57a, step 25, D-071).

Before: a step read ONE earlier answer, so a draft step saw a one-word urgency and no complaint (27b), a
verdict saw one view (9b), and a complaint workflow answered "Friday". Now ``reads`` is a list; one
source is read as it stands, two or more are joined into ONE text of labelled parts that code writes.
Rows run the real compiler, the real check and a real run through the registry.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.meta.builder.specs import _WorkflowSpec
from fsm_llm.meta.builders.executables import (
    Target,
    assemble_workflow,
    check_document,
    compile_workflow,
)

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


def _assembled(*steps: tuple[str, str, Any]) -> tuple[list[str], Any]:
    return assemble_workflow("W", "d", steps, [Target(i, "text", "") for i in IDS])


class TestTheAssembly:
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


class TestWhatTheModelIsAsked:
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
