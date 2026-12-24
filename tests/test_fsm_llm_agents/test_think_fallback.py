"""CR-01 / F-LIVE-02: a ReAct-family ``think`` state must never BLOCK.

Plan: plan-2026-09-24T045559-3e4eb3e5 / D-002.

Root cause: ``think -> act`` was gated on a valid tool selection
(``tool_name in [...tools, NO_TOOL]``, or ``has_context: tool_calls`` for
ParallelReact). A null or unknown selection left ``think`` BLOCKED, and on a
BLOCKED turn neither the ``act`` entry handler (no-tool feedback, stall
detector) nor any PRE_TRANSITION handler (iteration limiter) runs, so the run
burned the whole 3x loop ceiling and raised ``BudgetExhaustedError``. The fix
makes ``think -> act`` the unconditional lowest-priority fallback, so the
existing no-tool handling runs and the agent concludes.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.agents.plan_execute_steps import StepTools
from fsm_llm.tools import ToolRegistry


def _add_numbers(params: dict[str, Any]) -> str:
    return str(int(params.get("a", 0)) + int(params.get("b", 0)))


def _make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(
        _add_numbers,
        name="add_numbers",
        description="Add two numbers",
        parameter_schema={
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}
        },
    )
    return registry


def _build(pattern: str):
    def factory(registry: ToolRegistry, settings: dict[str, Any], llm):
        return Agent(pattern, registry, **settings, llm_interface=llm)

    return factory


# D-002 review concern 3: an unknown tool name is not evidence. It must take
# the no-tool path (corrective feedback, stall counter, no observation), so a
# hallucinated call cannot satisfy the think->conclude evidence guard.
class TestUnknownToolIsNotEvidence:
    def test_unknown_tool_feedback_names_it_and_counts_as_stall(self):
        handlers = StepTools(_make_registry())
        ctx = {"tool_name": "made_up", "tool_input": {}, "should_terminate": False}

        first = handlers.execute_tool(ctx)
        assert "made_up" in first["agent_feedback"]
        assert "add_numbers" in first["agent_feedback"]
        assert "observations" not in first
        assert "observation_count" not in first
        handlers.execute_tool(ctx)
        third = handlers.execute_tool(ctx)
        assert third["should_terminate"] is True
        assert third["max_iterations_reached"] is True


class TestUnknownToolThenRealTool:
    # D-024: the real call must also SUCCEED. The params-dict form is annotated
    # ``dict[str, Any]`` under ``from __future__ import annotations`` (a string
    # annotation), which every call failed on before step 10.4; plan_execute
    # recorded every step as failed before step 10.5.

    def test_unknown_name_clears_selection(self):
        handlers = StepTools(_make_registry())
        ctx = {
            "tool_name": "made_up",
            "tool_input": {"a": 1},
            "should_terminate": False,
        }

        delta = handlers.execute_tool(ctx)
        assert "tool_name" in delta and delta["tool_name"] is None
        assert "tool_input" in delta and delta["tool_input"] is None
        assert "should_terminate" in delta and delta["should_terminate"] is None
