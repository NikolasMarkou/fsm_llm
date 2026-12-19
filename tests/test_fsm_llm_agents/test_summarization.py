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
