"""
Integration tests for the agentic meta builder.

Tests reachability validation, builder tools,
type detection, and result building.
"""

from __future__ import annotations

from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.agents.meta_builder.hints import _TYPE_ALIASES
from fsm_llm.agents.meta_builders import (
    FSMArtifactBuilder,
    WorkflowArtifactBuilder,
)
from fsm_llm.agents.meta_prompts import build_welcome_message
from fsm_llm.agents.meta_tools import create_builder_tools
from tests.test_fsm_llm_meta.conftest import new_workflow_builder

# ---------------------------------------------------------------------------
# Type alias matching
# ---------------------------------------------------------------------------


class TestTypeAliasMatching:
    def test_longest_match_first(self):
        keys = list(_TYPE_ALIASES)
        assert keys.index("finite state machine") < keys.index("state machine")
        assert keys.index("data pipeline") < keys.index("pipeline")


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
# Workflow builder ordering (by construction via tools)
# ---------------------------------------------------------------------------


class TestWorkflowBuilderOrdering:
    def test_sequential_steps_chain_in_the_order_added(self):
        """Steps run in the order added: each success edge names the next one."""
        b = new_workflow_builder()
        b.set_overview(name="Test", description="Test")
        b.add_step("s1", "reasoning.analytical", "input")
        b.add_step("s2", "reasoning.critical", "s1")
        b.add_step("s3", "reasoning.creative", "s2")
        steps = b.to_dict()["body"]["steps"]
        assert steps["s1"]["success_step_id"] == "s2"
        assert steps["s2"]["success_step_id"] == "s3"
        assert steps["s3"]["success_step_id"] == "done"
        assert b.validate_complete() == []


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


# ---------------------------------------------------------------------------
# Agentic builder creates correct tool registries
# ---------------------------------------------------------------------------


class TestAgenticToolSelection:
    def test_fsm_tools_created(self):
        b = FSMArtifactBuilder()
        tools = create_builder_tools(b, ArtifactType.FSM)
        names = {t.name for t in tools.list_tools()}
        assert "set_overview" in names
        assert "add_state" in names
        assert "add_transition" in names
        assert "validate" in names

    def test_workflow_tools_created(self):
        b = WorkflowArtifactBuilder()
        tools = create_builder_tools(b, ArtifactType.WORKFLOW)
        names = {t.name for t in tools.list_tools()}
        assert "add_step" in names
        assert "remove_step" in names

    def test_builder_tools_mutate_builder(self):
        """Tools modify the builder in place — confirming closure pattern works."""
        from fsm_llm.tools import ToolCall

        b = FSMArtifactBuilder()
        tools = create_builder_tools(b, ArtifactType.FSM)
        tools.execute(
            ToolCall(
                tool_name="set_overview",
                parameters={"name": "Test", "description": "A test"},
            )
        )
        assert b.name == "Test"
        tools.execute(
            ToolCall(
                tool_name="add_state",
                parameters={
                    "state_id": "s1",
                    "description": "State 1",
                    "purpose": "P1",
                },
            )
        )
        assert "s1" in b.states
