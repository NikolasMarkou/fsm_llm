"""The agent-bound calls of the handler bodies of three pattern agents.

A run applies them as private tools; the tests read them through these functions.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.pattern_tools import ShownResults
from fsm_llm.agents.plan_execute_steps import (
    StepTools,
    make_result_checker,
    pick_tool,
)
from fsm_llm.engine.api.primitive_run import failure_reason
from fsm_llm.engine.kinds.primitives import primitive_input_problem
from fsm_llm.tools import ToolCall
from tests.rewoo_rows import PlanModel


def execute_all_plans(agent: Any, context: dict[str, Any]) -> dict[str, Any]:
    """The evidence and the trace of a ``rewoo`` run whose model gives the plan of *context*."""
    run = Agent(
        "rewoo",
        agent.tools,
        llm_interface=PlanModel(context[ContextKeys.PLAN_BLUEPRINT]),
    ).run("go")
    trace = run.outputs.get(ContextKeys.AGENT_TRACE, [])
    return {**run.outputs, ContextKeys.REWOO_TRACE: trace}


def apply_step(
    registry: Any, context: dict[str, Any], runner: StepTools | None = None
) -> dict[str, Any]:
    """The updates of one ``plan_execute`` step: ``pick_tool``, the call as the ``run_tool`` state
    applies it, then what the checker is given (``StepTools.record``)."""
    held = {**context, **pick_tool(context, registry)}
    if held[ContextKeys.PLAN_PENDING]:
        name, given = held[ContextKeys.TOOL_NAME], held[ContextKeys.TOOL_INPUT]
        record: dict[str, Any] = {"status": "failed", "reason": "inputs_missing"}
        if primitive_input_problem(registry, name, given) is None:
            outcome = ShownResults(registry).execute(
                ToolCall(tool_name=name, parameters=given)
            )
            record = {"status": "ok", "value": outcome.result}
            if not outcome.success:
                reason = failure_reason(outcome).value
                record = {"status": "failed", "reason": reason}
        held[ContextKeys.ACT_RESULT] = record
    return (runner or StepTools(registry)).record(held)


def result_checker(agent: Any, toolless: bool = False) -> Any:
    return make_result_checker(agent.max_replans, toolless=toolless)
