from __future__ import annotations

"""Tests for fsm_llm.agents.orchestrator module."""


from fsm_llm.core.definitions import (
    FSMDefinition,
)
from fsm_llm.tools import ToolRegistry
from tests.pattern_fsms import build_orchestrator_fsm


def _dummy_tool(params):
    return "result"


def _make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(_dummy_tool, name="search", description="Search the web")
    return registry


class TestOrchestratorFSM:
    """Tests for build_orchestrator_fsm function."""

    def test_basic_fsm_structure(self):
        fsm = build_orchestrator_fsm()
        assert fsm["name"] == "orchestrator_agent"
        assert fsm["initial_state"] == "orchestrate"
        assert len(fsm["states"]) == 4

    def test_fsm_is_valid_definition(self):
        """The generated FSM should be parseable as an FSMDefinition."""
        fsm = build_orchestrator_fsm()
        fsm_def = FSMDefinition(**fsm)
        assert fsm_def.name == "orchestrator_agent"

    def test_synthesize_is_terminal(self):
        fsm = build_orchestrator_fsm()
        assert fsm["states"]["synthesize"]["transitions"] == []

    def test_builder_takes_no_task(self):
        import inspect

        # The task never enters definition text (D-002 of plan a555dcfe).
        assert (
            "task_description"
            not in inspect.signature(build_orchestrator_fsm).parameters
        )

    def test_default_task_description(self):
        fsm = build_orchestrator_fsm()
        assert fsm["description"] == "Orchestrator-Workers agent"


class TestOrchestratorConstants:
    """Tests for orchestrator-related constants."""


class TestAllCollectedTypedExtraction:
    """D-009: ``collect`` declares ``all_collected`` as a typed bool extraction."""
