"""The agent-bound calls of the handler bodies of five pattern agents.

The agent classes kept thin ``_run_evaluation``, ``_track_revisions``, ``_delegate_to_workers``,
``_execute_all_plans`` and ``_make_result_checker`` methods that only tests called (plan 32019baf
step 41): a run registers the handler library entries, which call the same bodies. The tests
read them through these functions, with the arguments the methods passed.

Interface contract: each function takes the agent first and the arguments of the method it
replaced, and returns what that method returned.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.agents.handlers import RunEndingErrorHolder
from fsm_llm.agents.handlers.evaluator_optimizer import evaluate_output
from fsm_llm.agents.handlers.maker_checker import track_revisions as _track_revisions
from fsm_llm.agents.handlers.orchestrator import (
    delegate_to_workers as _delegate_to_workers,
)
from fsm_llm.agents.handlers.plan_execute import make_result_checker
from fsm_llm.agents.handlers.rewoo import execute_plans


def run_evaluation(agent: Any, context: dict[str, Any]) -> dict[str, Any]:
    return evaluate_output(context, agent.evaluation_fn, agent.max_refinements)


def track_revisions(agent: Any, context: dict[str, Any]) -> dict[str, Any]:
    return _track_revisions(context, agent.max_revisions, agent.quality_threshold)


def delegate_to_workers(
    agent: Any,
    context: dict[str, Any],
    holder: RunEndingErrorHolder | None = None,
) -> dict[str, Any]:
    return _delegate_to_workers(
        context,
        agent.worker_factory,
        agent.max_workers,
        holder or RunEndingErrorHolder(),
    )


def execute_all_plans(agent: Any, context: dict[str, Any]) -> dict[str, Any]:
    return execute_plans(context, agent.tools)


def result_checker(agent: Any, toolless: bool = False) -> Any:
    return make_result_checker(agent.max_replans, toolless=toolless)
