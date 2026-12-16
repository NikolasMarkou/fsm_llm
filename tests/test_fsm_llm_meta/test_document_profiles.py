"""The workflow and agent profiles of the meta-builder (``assemble_workflow``, ``assemble_agent``).

A workflow and an agent preset have no builder class (plan 156336e1 step 7, D-017): the typed
reply is assembled into one ``Draft`` record, the same record the FSM assembly returns.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents.meta_builders.executables import (
    AGENT_CLOSING,
    Draft,
    agent_bases,
    assemble_agent,
    assemble_workflow,
    bases_lookup,
    workflow_targets,
)
from fsm_llm.core.definitions.executable import adapter_label
from tests.test_fsm_llm_meta.conftest import meta_registry

ANALYTICAL, CRITICAL, CREATIVE = (
    "reasoning.analytical",
    "reasoning.critical",
    "reasoning.creative",
)


def _wf(
    *steps: tuple[str, str, Any],
    name: str = "Flow",
    description: str = "d",
    targets: Any = None,
) -> tuple[list[str], Draft]:
    registry = meta_registry()
    return assemble_workflow(
        name,
        description,
        steps,
        workflow_targets(registry) if targets is None else targets,
    )


def _agent(
    extends: str = "plan_execute",
    task: str = "Plan: {{request}}",
    options: dict[str, Any] | None = None,
    name: str = "Bot",
    bases: Any = None,
) -> tuple[list[str], Draft]:
    registry = meta_registry()
    return assemble_agent(
        name,
        "My bot",
        extends,
        task,
        options or {},
        agent_bases(registry) if bases is None else bases,
        bases_lookup(registry),
    )


class TestWorkflowProfile:
    def test_the_document_is_the_executable_graph_of_the_steps(self):
        errors, draft = _wf(
            ("think", ANALYTICAL, "input"), ("judge", CRITICAL, "think")
        )
        assert errors == [] and draft.errors == []
        doc = draft.document
        assert adapter_label(doc) == "fsm" and doc["schema"] == "fsm-llm/executable"
        assert doc["id"] == "flow"
        assert list(doc["body"]["fsm"]["states"])[:2] == ["think", "judge"]

    def test_the_closing_states_and_the_outputs_are_the_codes(self):
        _, draft = _wf(("a", ANALYTICAL, "input"), ("b", CRITICAL, "a"))
        doc = draft.document
        states = doc["body"]["fsm"]["states"]
        assert states["b"]["transitions"][0]["target_state"] == "done"
        assert states["done"]["result"] == {"status": "ok"}
        assert states["failed"]["result"] == {"status": "failed"}
        assert doc["contract"] == {
            "inputs": ["text"],
            "outputs": ["executable_b_answer"],
        }
        assert doc["requires"] == {
            "tools": "none",
            "executables": [ANALYTICAL, CRITICAL],
        }

    def test_the_key_a_step_reads_is_codes_own_for_the_step_id(self):
        _, draft = _wf(("first", ANALYTICAL, "input"), ("second", CRITICAL, "first"))
        states = draft.document["body"]["fsm"]["states"]
        assert states["second"]["call"]["inputs"] == {
            "problem_statement": {"var": "executable_first_answer"}
        }
        assert states["first"]["call"]["inputs"] == {
            "problem_statement": {"var": "text"}
        }

    def test_a_blank_reads_means_the_input_and_a_string_is_split_at_commas(self):
        errors, draft = _wf(
            ("s1", ANALYTICAL, "  "),
            ("s2", CRITICAL, "input, s1"),
            ("s3", CREATIVE, "s2"),
        )
        assert errors == [] and draft.errors == []
        assert "executable_s1_answer" in str(
            draft.document["body"]["fsm"]["states"]["s2"]
        )

    def test_the_closing_step_ids_are_reserved(self):
        for sid in ("done", "failed"):
            errors, _ = _wf((sid, ANALYTICAL, "input"))
            assert len(errors) == 1 and "reserved for a closing state" in errors[0]

    def test_the_step_id_input_is_reserved_for_the_request(self):
        # A step named `input` made a later `reads=["input"]` mean that step's result.
        for raw in ("input", " Input "):
            errors, draft = _wf((raw, ANALYTICAL, "input"))
            assert "reserved for the workflow request" in errors[0]
            assert "At least one step is required" in draft.errors

    def test_a_repeated_id_is_named_and_the_first_step_stays(self):
        errors, draft = _wf(("s1", ANALYTICAL, "input"), ("s1", CRITICAL, "input"))
        assert errors == [
            "Step #1 's1': Step id 's1' is used twice; give each step its own id"
        ]
        assert draft.errors == []

    def test_an_empty_id_an_empty_run_and_a_bad_id_are_named(self):
        errors, _ = _wf(
            (" ", ANALYTICAL, "input"),
            ("s1", "", "input"),
            ("a b!", ANALYTICAL, "input"),
        )
        assert "empty" in errors[0] and "names no executable" in errors[1]
        assert "is not an identifier" in errors[2]

    def test_reads_must_name_input_or_an_earlier_step(self):
        errors, draft = _wf(("s1", ANALYTICAL, "input"), ("s2", CRITICAL, "later"))
        assert len(errors) == 1 and "reads 'later'" in errors[0]
        assert next(iter(draft.document["body"]["fsm"]["states"])) == "s1"

    def test_the_empty_workflow_is_two_missing_fields_and_still_a_document(self):
        errors, draft = assemble_workflow("", "", [], [])
        assert errors == []
        assert draft.errors == [
            "Workflow name is required",
            "At least one step is required",
        ]
        assert draft.progress.missing == ["Workflow name", "At least one step"]
        assert draft.progress.total_required == 2 and draft.progress.completed == 0
        assert draft.progress.warnings == [
            "Workflow name not set",
            "No steps defined yet",
        ]
        assert draft.document["body"]["fsm"]["initial_state"] == "done"
        assert draft.document["contract"]["outputs"] == []

    def test_a_valid_workflow_is_complete(self):
        _, draft = _wf(("s1", ANALYTICAL, "input"))
        assert draft.errors == []
        assert draft.progress.completed == 2 and draft.progress.percentage == 100.0

    def test_an_executable_off_the_allow_list_is_an_error(self):
        _, draft = _wf(("s1", "no_such_executable", "input"))
        assert any(
            "no_such_executable" in e and "allow-list" in e for e in draft.errors
        )

    def test_no_targets_pass_no_step(self):
        _, draft = _wf(("s1", ANALYTICAL, "input"), targets=[])
        assert any("allow-list" in e for e in draft.errors)

    def test_the_summary_and_the_review_are_one_text(self):
        _, draft = _wf(("s1", ANALYTICAL, "input"))
        assert draft.summary == draft.review
        assert "Workflow Builder Status" in draft.review
        assert "s1: runs reasoning.analytical, reads input" in draft.review


class TestAgentProfile:
    def test_the_document_is_the_preset(self):
        errors, draft = _agent(options={"max_replans": 1})
        assert errors == [] and draft.errors == []
        d = draft.document
        assert adapter_label(d) == "pattern" and d["id"] == "bot"
        assert d["body"] == {"extends": "plan_execute", "options": {"max_replans": 1}}
        assert d["contract"]["input_templates"] == {
            "task": f"Plan: {{{{request}}}} {AGENT_CLOSING}"
        }
        assert set(d) == {
            "schema",
            "schema_version",
            "id",
            "name",
            "description",
            "contract",
            "body",
        }

    def test_a_base_off_the_list_is_named_and_left_out(self):
        errors, draft = _agent(extends="react")
        assert len(errors) == 1 and "Unknown pattern 'react'" in errors[0]
        assert "The pattern to extend is required" in draft.errors

    def test_with_no_bases_any_name_is_taken_and_the_check_refuses_it(self):
        errors, draft = _agent(bases=[])
        assert errors == [] and draft.errors  # the check of the document refuses it

    def test_an_option_with_no_name_is_named_and_left_out(self):
        errors, draft = _agent(options={" ": 1, "max_replans": 2})
        assert errors == ["Option ' ': Option name cannot be empty"]
        assert draft.document["body"]["options"] == {"max_replans": 2}

    def test_an_empty_reply_lists_every_missing_field(self):
        errors, draft = assemble_agent("", "", "", "", {}, [], None)
        assert errors == []
        assert draft.errors == [
            "The pattern to extend is required",
            "The task text is required",
        ]
        assert draft.progress.missing == ["Pattern", "Task text"]
        assert draft.progress.total_required == 3 and draft.progress.completed == 1
        assert draft.progress.warnings == ["Pattern not set"]

    def test_a_task_without_the_placeholder_is_an_error(self):
        _, draft = _agent(task="Debate something")
        (error,) = draft.errors
        assert "{{request}}" in error

    def test_an_undeclared_option_is_an_error(self):
        _, draft = _agent(options={"temperature": 0.2})
        (error,) = draft.errors
        assert "undeclared options" in error and "temperature" in error

    def test_the_options_are_shown_with_their_defaults(self):
        bases = {t.id: t for t in agent_bases(meta_registry())}
        assert bases["plan_execute"].takes == "max_replans=2"
        assert "debate" not in bases  # its file declares variables a preset cannot fill

    def test_an_agent_document_names_no_model(self):
        _, draft = _agent()
        assert "model" not in str(draft.document)

    def test_the_summary_names_the_pattern_and_the_task(self):
        _, draft = _agent()
        assert "Agent Builder Status" in draft.review and draft.summary == draft.review
        assert "plan_execute" in draft.review and "Plan: {{request}}" in draft.review


@pytest.mark.parametrize("make", [_wf, _agent])
def test_both_profiles_return_the_one_draft_record(make):
    draft = make()[1] if make is _agent else make(("s1", ANALYTICAL, "input"))[1]
    assert isinstance(draft, Draft)
    assert draft.progress.missing == []
