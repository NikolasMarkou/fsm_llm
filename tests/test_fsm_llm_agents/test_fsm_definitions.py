from __future__ import annotations

"""Tests for fsm_llm.agents.fsm_definitions module."""


from fsm_llm.core.definitions import State
from fsm_llm.engine.kinds.conversation.executor import ConversationPass1
from fsm_llm.llm.ollama import build_ollama_response_format
from fsm_llm.tools import ToolRegistry
from tests.pattern_fsms import (
    build_plan_execute_fsm,
    build_react_fsm,
    build_reflexion_fsm,
    build_rewoo_fsm,
)


def _dummy_tool(params):
    return "result"


def _make_registry(*tool_names: str) -> ToolRegistry:
    """Create a registry with dummy tools."""
    registry = ToolRegistry()
    for name in tool_names:
        registry.register_function(_dummy_tool, name=name, description=f"Tool: {name}")
    return registry


class TestPlanningStatesRequiredContextKeys:
    """Step 2a: the three planner planning states carry required_context_keys
    for their plan field, routing extraction through the typed per-field path
    (mirroring adapt.decompose.subtasks)."""


def _think_configs(fsm: dict) -> dict:
    """Per-field configs the pipeline derives for the think state, by name."""
    state = State(**fsm["states"]["think"])
    return {
        c.field_name: c
        for c in ConversationPass1._build_field_configs_from_state(state)
    }


def _value_types(cfg) -> set[str]:
    rf = build_ollama_response_format("field_extraction", cfg.field_type)
    return set(rf["json_schema"]["schema"]["properties"]["value"]["type"])


class TestThinkStateToolSelectionTypes:
    """RA-01b (D-024): under the auto-minted ``any`` grammar (no ``object``) the
    9b model returned null for tool_name/tool_input and no tool ever ran (live
    s15 A/B, 0/3). The think state declares both keys explicitly: tool_name as
    ``str``, tool_input as ``dict`` (its grammar admits an object)."""

    def test_think_prompts_are_narrowed_without_agent_trace(self):
        # LOOP-08: every think field names its context; agent_trace never.
        fsm = build_react_fsm(_make_registry("search"), context_keys=("hint",))
        for fc in fsm["states"]["think"]["conversation"]["field_extractions"]:
            keys = fc["context_keys"]
            assert keys[:3] == ["task", "observations", "agent_feedback"]
            assert "hint" in keys
            assert "agent_trace" not in keys


class _QueryRegistry(ToolRegistry):
    """A registry with the semantic retrieval surface (``retrieve`` and a query)."""

    def retrieve(self, query: str, top_k: int = 3) -> list:
        return self.list_tools()

    def to_prompt_description(self, query: str | None = None) -> str:  # type: ignore[override]
        return f"TOOLS FOR [{query}]"


class TestTaskReachesOnlyTheToolRetrieval:
    """D-002 and D-008 of plan a555dcfe: the task is never definition metadata.

    The four builders that keep ``task_description`` hand it to a semantic
    registry as its retrieval query (the tool section of the prompts) and to
    nothing else, so the description and name stay static.
    """

    _BUILDERS = (
        build_react_fsm,
        build_reflexion_fsm,
        build_rewoo_fsm,
        build_plan_execute_fsm,
    )
