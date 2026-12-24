"""Step 24 (API-01 / API-03 / PAT-13): the public agents entry points.

``create_agent`` takes the pattern first, ``AgentConfig`` rejects unknown
fields and carries ``instructions``, and the default model honours
``LLM_MODEL``.
"""

from __future__ import annotations

import warnings
from typing import ClassVar
from unittest import mock

import pytest

from fsm_llm.agents import Agent, AgentError, ToolRegistry, create_agent
from fsm_llm.agents import agent as agent_module
from fsm_llm.agents.outcome import _with_instructions
from fsm_llm.testing import PromptGroundedLLM


def _search(query: str) -> str:
    """Search the web."""
    return "results"


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(_search, name="search", description="Search")
    return registry


class TestCreateAgentPatternFirst:
    def test_short_unknown_name_raises_listing_patterns(self, subtests):
        for name in ["debat", "Reactt", "x" * 32]:
            with subtests.test(name=name):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    with pytest.raises(ValueError, match=r"Available:.*'debate'"):
                        create_agent(name)

    def test_a_pattern_without_tools_refuses_them(self):
        with pytest.raises(TypeError, match="does not take tools"):
            create_agent("debate", [_search])

    def test_an_empty_tool_list_is_no_tools_for_a_pattern_without_tools(self):
        assert type(create_agent("debate", [])) is Agent


class TestAgentSettingsStrict:
    def test_unknown_setting_raises(self):
        with pytest.raises(TypeError, match="bogus"):
            Agent("react", _registry(), model="m", bogus=1)


class TestPromptSlotOverflow:
    """Fix 24.1 (review api #1): instructions plus a tool catalogue that
    overflow core's instruction limit fail with an actionable AgentError, not
    core's bare FSM-load ValueError."""

    @staticmethod
    def _big_registry(count: int) -> ToolRegistry:
        registry = ToolRegistry()
        for i in range(count):
            registry.register_function(
                _search,
                name=f"tool_{i}",
                description=f"Searches the knowledge base for topic {i}. " * 6,
            )
        return registry

    def test_overflow_raises_agent_error_naming_the_budget(self):
        agent = Agent(
            "react",
            self._big_registry(8),
            instructions="Be careful. " * 100,
            llm_interface=PromptGroundedLLM(),
        )

        with pytest.raises(AgentError) as info:
            agent.run("hello")

        message = str(info.value)
        assert "instructions (1199 characters)" in message
        assert "(8 tools)" in message
        assert "5000-character" in message
        assert "states.think" in message
        assert isinstance(info.value.__cause__, ValueError)

    def test_other_load_errors_are_not_rewritten(self):
        agent = Agent("react", _registry(), llm_interface=None)

        with (
            mock.patch.object(
                agent_module, "graph_definition", return_value={"name": "x"}
            ),
            pytest.raises(ValueError, match="Invalid FSM definition"),
        ):
            agent.run("t")


class TestWithInstructions:
    _FSM: ClassVar[dict] = {
        "persona": "p",
        "states": {
            "think": {
                "conversation": {
                    "extraction_instructions": "",
                    "response_instructions": "",
                    "field_extractions": [
                        {"field_name": "a", "extraction_instructions": "get a"}
                    ],
                },
            },
            "conclude": {
                "conversation": {
                    "response_instructions": "answer",
                },
            },
        },
    }

    def test_none_or_blank_returns_the_same_dict(self):
        assert _with_instructions(self._FSM, None) is self._FSM
        assert _with_instructions(self._FSM, "  ") is self._FSM

    def test_fills_only_non_empty_slots_and_copies(self):
        out = _with_instructions(self._FSM, "RULE")
        think = out["states"]["think"]

        assert think["conversation"]["extraction_instructions"] == ""
        assert think["conversation"]["response_instructions"] == ""
        assert think["conversation"]["field_extractions"][0][
            "extraction_instructions"
        ] == ("Agent instructions: RULE\n\nget a")
        assert out["states"]["conclude"]["conversation"][
            "response_instructions"
        ].startswith("Agent instructions: RULE")
        assert out["persona"] == "p"
        assert (
            self._FSM["states"]["think"]["conversation"]["field_extractions"][0][
                "extraction_instructions"
            ]
            == "get a"
        )


class TestTheOldAgentStackIsGone:
    """Plan f2de25c6 step 7.2 (D-046): the base class, its config, result and trace models and the helpers of
    the stack are gone, not aliased; the survivors live where the agents read them. Red on the parent: every
    row below passed the other way round there."""

    def test_the_refusals_name_no_removed_class(self):
        from fsm_llm.agents.outcome import adopt_context
        from fsm_llm.engine.context import RunContext

        with pytest.raises(ValueError, match="set max_iterations") as raised:
            adopt_context(
                Agent("react", _registry(), model="mock/model"),
                RunContext(max_steps=3),
                {},
            )
        assert "AgentConfig" not in str(raised.value)
