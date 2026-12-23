"""The workflow and agent profiles of the meta-builder (``assemble_workflow``, ``assemble_agent``).

A workflow and an agent preset have no builder class (plan 156336e1 step 7, D-017): the typed
reply is assembled into one ``Draft`` record, the same record the FSM assembly returns.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.engine.executables import bases_lookup
from fsm_llm.meta.builders.executables import (
    Draft,
    agent_bases,
    assemble_agent,
    assemble_workflow,
    workflow_targets,
)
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
    def test_an_empty_id_an_empty_run_and_a_bad_id_are_named(self):
        errors, _ = _wf(
            (" ", ANALYTICAL, "input"),
            ("s1", "", "input"),
            ("a b!", ANALYTICAL, "input"),
        )
        assert "empty" in errors[0] and "names no executable" in errors[1]
        assert "is not an identifier" in errors[2]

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

    def test_an_executable_off_the_allow_list_is_an_error(self):
        _, draft = _wf(("s1", "no_such_executable", "input"))
        assert any(
            "no_such_executable" in e and "allow-list" in e for e in draft.errors
        )


class TestAgentProfile:
    def test_with_no_bases_any_name_is_taken_and_the_check_refuses_it(self):
        errors, draft = _agent(bases=[])
        assert errors == [] and draft.errors  # the check of the document refuses it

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
