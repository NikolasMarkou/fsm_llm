"""
Integration tests for the agentic meta builder.

Tests reachability validation and result building.
"""

from __future__ import annotations

from fsm_llm.meta.builder import MetaBuilderAgent
from fsm_llm.meta.builders import FSMArtifactBuilder

# ---------------------------------------------------------------------------
# Reachability validation
# ---------------------------------------------------------------------------


class TestReachabilityValidation:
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


# ---------------------------------------------------------------------------
# Welcome message
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Builder result has final_context
# ---------------------------------------------------------------------------


class TestBuildResultFinalContext:
    def test_no_build_empty_context(self):
        assert MetaBuilderAgent()._result_from({}).final_context == {}
