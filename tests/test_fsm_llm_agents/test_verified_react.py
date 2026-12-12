"""Tests for the ``verified_react`` preset: verify-and-retry; the reflection note is a form of ``react``."""

from __future__ import annotations

import pytest

from fsm_llm.agents import Agent, ToolRegistry, tool
from fsm_llm.agents.run_hooks.drive import iteration_hook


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


class TestConstruction:
    def test_invalid_retries(self):
        with pytest.raises(Exception):
            Agent("verified_react", _registry(), max_verify_retries=-1)


class TestReflection:
    """The note is the ``reflect`` variant of ``react`` (``test_reflect_variant.py``): no hook runs per step."""

    @pytest.mark.parametrize("settings", [{}, {"reflect_every_n": 3}])
    def test_no_hook_runs_between_steps(self, settings):
        agent = _agent(**settings)

        assert (
            iteration_hook(None, agent.envelope.body.run.hooks, agent._hook_context)
            is None
        )
