"""A final reply cut by ``max_tokens`` ends an agent run with ``truncated``."""

from __future__ import annotations

from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import (
    StopReason,
)
from fsm_llm.testing import PromptGroundedLLM
from tests.test_fsm_llm_agents.support import (
    _registry,
)
from tests.test_fsm_llm_agents.test_grounded_patterns import (
    _rewoo_registry,
)


def _react(llm: PromptGroundedLLM, runs: list[str]) -> Any:
    return Agent("react", tools=_registry(runs), llm_interface=llm)


_REWOO_TASK = "What is the capital of France?"


class TestRewooCutPlan:
    def test_a_plan_that_is_just_missing_is_still_the_old_no_result(self):
        """RED guard: no cut, no plan: the old empty-plan outcome is unchanged."""
        calls: list[str] = []
        llm = PromptGroundedLLM(default_response="I have planned the tool executions.")
        agent = Agent("rewoo", tools=_rewoo_registry(calls), llm_interface=llm)

        result = agent.run(_REWOO_TASK)

        assert calls == []
        assert (result.success, result.detail["stop_reason"]) == (
            False,
            StopReason.NO_RESULT,
        )
        assert result.answer == "I have planned the tool executions."
