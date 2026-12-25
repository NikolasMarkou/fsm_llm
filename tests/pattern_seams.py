"""The agent-bound calls of the handler bodies of three pattern agents.

A run applies them as private tools; the tests read them through these functions.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.plan_execute_steps import make_result_checker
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


def result_checker(agent: Any, toolless: bool = False) -> Any:
    return make_result_checker(agent.max_replans, toolless=toolless)
