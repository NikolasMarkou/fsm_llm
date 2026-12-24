from __future__ import annotations

"""Tests for fsm_llm.agents.fsm_definitions module."""


from fsm_llm.tools import ToolRegistry
from tests.pattern_fsms import (
    build_react_fsm,
)


def _dummy_tool(params):
    return "result"


def _make_registry(*tool_names: str) -> ToolRegistry:
    """Create a registry with dummy tools."""
    registry = ToolRegistry()
    for name in tool_names:
        registry.register_function(_dummy_tool, name=name, description=f"Tool: {name}")
    return registry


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
