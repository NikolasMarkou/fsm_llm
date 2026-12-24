"""The agent-bound calls of the handler bodies of three pattern agents.

The agent classes kept thin ``_delegate_to_workers``,
``_execute_all_plans`` and ``_make_result_checker`` methods that only tests called: a run applies the same bodies as private tools. The tests
read them through these functions, with the arguments the methods passed.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.agents.plan_execute_steps import make_result_checker
from fsm_llm.agents.rewoo_plan import execute_plans


def execute_all_plans(agent: Any, context: dict[str, Any]) -> dict[str, Any]:
    return execute_plans(context, agent.tools)


def result_checker(agent: Any, toolless: bool = False) -> Any:
    return make_result_checker(agent.max_replans, toolless=toolless)
