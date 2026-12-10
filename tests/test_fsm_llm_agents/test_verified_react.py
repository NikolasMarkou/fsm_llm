"""Tests for the ``verified_react`` preset: verify-and-retry + periodic reflection."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from fsm_llm.agents import Agent, ToolRegistry, tool
from fsm_llm.agents.run_hooks.drive import iteration_hook
from fsm_llm.agents.run_hooks.hooks import NATIVE_HOOKS


@tool
def noop(query: str) -> str:
    """No-op."""
    return query


def _registry():
    reg = ToolRegistry()
    reg.register(noop._tool_definition)
    return reg


def _agent(max_verify_retries=1, **settings):
    return Agent(
        "verified_react",
        tools=_registry(),
        model="mock/model",
        max_verify_retries=max_verify_retries,
        **settings,
    )


def _between_steps(agent, api):
    """The before-step hook the run hooks of *agent* make (``None`` with no ``on_iteration`` hook bound)."""
    return iteration_hook(
        api, agent.envelope.body.run.hooks, agent._hook_context, skip=NATIVE_HOOKS
    )


class TestConstruction:
    def test_invalid_retries(self):
        with pytest.raises(Exception):
            Agent("verified_react", _registry(), max_verify_retries=-1)


class TestReflection:
    def _api(self):
        api = MagicMock()
        api.get_data.return_value = {"observations": ["[Step 1] ..."]}
        return api

    def test_no_injection_off_cadence(self):
        agent = _agent(reflect_every_n=3)
        api = self._api()
        _between_steps(agent, api)("cid", 2)  # 2 % 3 != 0
        assert not api.update_context.called

    def test_no_injection_when_disabled(self):
        agent = _agent()  # reflect_every_n None
        api = self._api()
        _between_steps(agent, api)("cid", 4)
        assert not api.update_context.called
