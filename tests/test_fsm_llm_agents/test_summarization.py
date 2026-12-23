"""Tests for observation summarization (auto_summarize_after)."""

from __future__ import annotations

import pytest

from fsm_llm.agents import (
    Agent,
    ToolRegistry,
    make_observation_summarizer,
    tool,
)
from fsm_llm.agents.constants import Defaults


@tool
def noop(query: str) -> str:
    """No-op."""
    return query


def _registry():
    reg = ToolRegistry()
    reg.register(noop._tool_definition)
    return reg


class TestSummariserDoesNotRewrapItsSummary:
    """F-AP-15: output within the threshold is left alone."""

    def test_a_negative_keep_last_is_refused(self):
        with pytest.raises(ValueError, match="keep_last must be >= 0"):
            make_observation_summarizer(3, keep_last=-1)

    def test_a_threshold_the_list_can_never_reach_is_refused(self):
        Agent(
            "react",
            _registry(),
            model="m",
            auto_summarize_after=Defaults.MAX_OBSERVATIONS - 1,
        )
        with pytest.raises(ValueError, match="auto_summarize_after"):
            Agent(
                "react",
                _registry(),
                model="m",
                auto_summarize_after=Defaults.MAX_OBSERVATIONS,
            )


def _searching_agent(**settings):
    from fsm_llm.agents import Agent, ToolRegistry
    from tests.pattern_runs import ScriptedModel

    registry = ToolRegistry()

    def search(x: str = "") -> str:
        """Search."""
        return "found " + x

    registry.register_function(search, name="search", description="search things")
    return Agent(
        "react",
        registry,
        llm_interface=ScriptedModel(terminate_at=6),
        max_iterations=5,
        **settings,
    )


class TestCondensingInARun:
    """``auto_summarize_after`` is a step of the run's upkeep between two steps."""

    def test_a_run_condenses_the_observations_past_the_threshold(self):
        result = _searching_agent(auto_summarize_after=2).run("what?")

        observations = result.outputs["observations"]
        assert len(observations) <= 3
        assert observations[0].startswith("[Summary of ")
        assert result.outputs["observation_count"] == len(observations)

    def test_a_run_without_the_setting_keeps_every_observation(self):
        result = _searching_agent().run("what?")

        observations = result.outputs["observations"]
        assert len(observations) == 4
        assert not any(entry.startswith("[Summary of ") for entry in observations)

    def test_a_frame_carries_the_setting(self):
        from fsm_llm.agents.frames import refuse_unframeable

        refuse_unframeable(_searching_agent(auto_summarize_after=2))  # no AgentError
