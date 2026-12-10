"""Tests for VerifiedReactAgent: verify-and-retry + periodic reflection."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from fsm_llm.agents import AgentConfig, ToolRegistry, tool
from fsm_llm.agents.definitions import AgentResult, AgentTrace
from fsm_llm.core.codes import Status
from tests.pattern_runs import VerifiedReactOnAgent


@tool
def noop(query: str) -> str:
    """No-op."""
    return query


def _registry():
    reg = ToolRegistry()
    reg.register(noop._tool_definition)
    return reg


def _result(answer, success=True):
    return AgentResult(
        answer=answer,
        status=Status.OK if success else Status.FAILED,
        trace=AgentTrace(tool_calls=[], total_iterations=1),
    )


def _agent(config, max_verify_retries=1):
    return VerifiedReactOnAgent(
        tools=_registry(), config=config, max_verify_retries=max_verify_retries
    )


class TestConstruction:
    def test_invalid_retries(self):
        with pytest.raises(Exception):
            VerifiedReactOnAgent(tools=_registry(), max_verify_retries=-1)


class TestReflection:
    def _api(self):
        api = MagicMock()
        api.get_data.return_value = {"observations": ["[Step 1] ..."]}
        return api

    def test_no_injection_off_cadence(self):
        agent = _agent(AgentConfig(model="mock/model", reflect_every_n=3))
        api = self._api()
        agent._on_loop_iteration(api, "cid", 2)  # 2 % 3 != 0
        assert not api.update_context.called

    def test_no_injection_when_disabled(self):
        agent = _agent(AgentConfig(model="mock/model"))  # reflect_every_n None
        api = self._api()
        agent._on_loop_iteration(api, "cid", 4)
        assert not api.update_context.called
