"""
Integration tests for the agentic meta builder.

Tests reachability validation and result building.
"""

from __future__ import annotations

from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.agents.meta_builders import FSMArtifactBuilder
from fsm_llm.agents.meta_builders.executables import assemble_workflow, workflow_targets
from fsm_llm.agents.meta_prompts import build_welcome_message
from tests.test_fsm_llm_meta.conftest import meta_registry

# ---------------------------------------------------------------------------
# Reachability validation
# ---------------------------------------------------------------------------


class TestReachabilityValidation:
    def test_unreachable_state_detected(self):
        b = FSMArtifactBuilder()
        b.set_overview("Test", "Test FSM")
        b.add_state("start", "Start", "Start")
        b.add_state("mid", "Mid", "Mid")
        b.add_state("orphan", "Orphan", "Orphan")
        b.add_transition("start", "mid", "go")
        b.initial_state = "start"
        errors = b.validate_complete()
        assert any("orphan" in e.lower() for e in errors)

    def test_all_reachable_no_errors(self):
        b = FSMArtifactBuilder()
        b.set_overview("Test", "Test FSM")
        b.add_state("start", "Start", "Start")
        b.add_state("end", "End", "End")
        b.add_transition("start", "end", "finish")
        b.initial_state = "start"
        errors = b.validate_complete()
        unreachable = [e for e in errors if "unreachable" in e.lower()]
        assert len(unreachable) == 0

    def test_transition_to_nonexistent_state(self):
        b = FSMArtifactBuilder()
        b.set_overview("Test", "Test FSM")
        b.add_state("start", "Start", "Start")
        b.add_state("end", "End", "End")
        b.add_transition("start", "end", "finish")
        b.initial_state = "start"
        b.states["start"]["transitions"].append(
            {
                "target_state": "ghost",
                "description": "bad",
                "priority": 100,
                "conditions": [],
            }
        )
        errors = b.validate_complete()
        assert any("ghost" in e for e in errors)


# ---------------------------------------------------------------------------
# Workflow profile ordering
# ---------------------------------------------------------------------------


class TestWorkflowBuilderOrdering:
    def test_sequential_steps_chain_in_the_order_added(self):
        """Steps run in the order added: each ok edge names the next one."""
        errors, draft = assemble_workflow(
            "Test",
            "Test",
            [
                ("s1", "reasoning.analytical", "input"),
                ("s2", "reasoning.critical", "s1"),
                ("s3", "reasoning.creative", "s2"),
            ],
            workflow_targets(meta_registry()),
        )
        states = draft.document["body"]["fsm"]["states"]
        onward = [
            states[s]["transitions"][0]["target_state"] for s in states if s[0] == "s"
        ]
        assert onward == ["s2", "s3", "done"]
        assert errors == [] and draft.errors == []


# ---------------------------------------------------------------------------
# Welcome message
# ---------------------------------------------------------------------------


class TestWelcomeMessage:
    def test_mentions_artifact_types(self):
        msg = build_welcome_message()
        assert "FSM" in msg
        assert "Workflow" in msg
        assert "Agent" in msg


# ---------------------------------------------------------------------------
# Builder result has final_context
# ---------------------------------------------------------------------------


class TestBuildResultFinalContext:
    def test_has_final_context(self):
        builder = FSMArtifactBuilder()
        builder.set_overview("Test", "A test FSM")
        builder.add_state("start", "Start", "Start")
        builder.initial_state = "start"
        result = MetaBuilderAgent()._result_from(
            {
                "artifact_type": ArtifactType.FSM.value,
                "artifact": builder.to_dict(),
                "build_outcome": "valid",
                "validation_errors": [],
            }
        )
        fc = result.final_context
        assert "artifact_json" in fc
        assert isinstance(fc["artifact_json"], dict)
        assert fc["artifact_type"] == "fsm"

    def test_no_build_empty_context(self):
        assert MetaBuilderAgent()._result_from({}).final_context == {}
