from __future__ import annotations

"""Tests for fsm_llm.agents.definitions module."""

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import Defaults
from fsm_llm.tools import ToolCall, ToolDefinition, ToolRegistry, ToolResult


class TestToolDefinition:
    """Tests for ToolDefinition model."""

    def test_basic_creation(self):
        tool = ToolDefinition(name="search", description="Search the web")
        assert tool.name == "search"
        assert tool.description == "Search the web"
        assert tool.parameter_schema == {}
        assert tool.requires_approval is False
        assert tool.execute_fn is None

    def test_invalid_name_special_chars(self):
        with pytest.raises(ValueError, match="alphanumeric"):
            ToolDefinition(name="bad-name!", description="Bad")

    def test_requires_approval(self):
        tool = ToolDefinition(
            name="delete", description="Delete", requires_approval=True
        )
        assert tool.requires_approval is True


class TestToolDefinitionNameCharset:
    """Tool names are a provider function-calling contract: ASCII, 1-64 chars.

    DECISION plan-2026-07-20T040150-876e7164/D-008 [STALE]. These pin BOTH directions —
    a fix that only tightened the charset would break `web-search`, and a fix that
    only capped the length would still accept Unicode.
    """

    def test_rejects_non_ascii_and_malformed_names(self, subtests):
        for name in [
            "検索",  # CJK — accepted by the old str.isalnum() check (G-09)
            "ｆｕｌｌｗｉｄｔｈ１２３",  # fullwidth letters+digits (G-09)
            "café_lookup",  # Latin-1 accent (G-09)
            "search tool",  # embedded whitespace
            "search\n",  # trailing newline must not slip past the end anchor
            "bad-name!",  # punctuation outside the charset
            "",  # empty: rejected before this step and still rejected
        ]:
            with subtests.test(name=name):
                with pytest.raises(ValueError, match="alphanumeric"):
                    ToolDefinition(name=name, description="d")

    def test_length_boundary_is_exactly_64_both_sides(self):
        """An off-by-one in the cap is invisible to a one-sided test."""
        at_limit = "a" * 64
        assert ToolDefinition(name=at_limit, description="d").name == at_limit

        over_limit = "a" * 65
        with pytest.raises(ValueError, match="alphanumeric"):
            ToolDefinition(name=over_limit, description="d")


class TestToolCall:
    """Tests for ToolCall model."""

    def test_basic_creation(self):
        call = ToolCall(tool_name="search", parameters={"query": "test"})
        assert call.tool_name == "search"
        assert call.parameters == {"query": "test"}
        assert call.reasoning == ""


class TestToolResult:
    """Tests for ToolResult model."""

    def test_failure_result(self):
        result = ToolResult(
            tool_name="search",
            success=False,
            error="Network timeout",
        )
        assert result.success is False
        assert "Error: Network timeout" in result.summary


def _agent(**settings):
    """An ``Agent`` of the ``react`` file with the settings given (no model call is made at construction)."""
    tools = ToolRegistry()
    tools.register_function(lambda params: "pong", name="ping", description="Ping")
    settings.setdefault("model", "mock-model")
    return Agent("react", tools, **settings)


class TestAgentSettings:
    """The settings of an ``Agent`` (they were the fields of ``AgentSettings`` until plan f2de25c6 step 6)."""

    def test_defaults(self):
        agent = _agent()
        assert agent.config.max_iterations == 5  # the default of the ``react`` file
        assert agent.config.timeout_seconds == 300.0
        assert agent.config.temperature == 0.5

    def test_invalid_max_iterations(self):
        with pytest.raises(ValueError, match="at least 1"):
            _agent(max_iterations=0)

    def test_custom_values(self):
        agent = _agent(model="gpt-4", max_iterations=20, timeout_seconds=60.0)
        assert agent.config.model == "gpt-4"
        assert agent.config.max_iterations == 20
        assert agent.config.timeout_seconds == 60.0


_NUMERIC_FIELDS = (
    "max_iterations",
    "timeout_seconds",
    "temperature",
    "max_tokens",
    "max_history_size",
    "reflect_every_n",
    "auto_summarize_after",
)


class TestAgentSettingsNumericFields:
    """F-AM-06b: no bool and no non-finite float is a configured number."""

    def test_a_bool_is_refused_for_every_numeric_field(self, subtests):
        for field in _NUMERIC_FIELDS:
            for value in [True, False]:
                with subtests.test(field=field, value=value):
                    with pytest.raises(ValueError, match="not a bool"):
                        _agent(**{field: value})

    def test_non_finite_floats_are_refused(self, subtests):
        for field in ["timeout_seconds", "temperature"]:
            for value in [float("nan"), float("inf"), float("-inf")]:
                with subtests.test(field=field, value=value):
                    with pytest.raises(ValueError):
                        _agent(**{field: value})

    def test_the_timeout_message_names_the_rule(self):
        with pytest.raises(ValueError, match="finite positive"):
            _agent(timeout_seconds=float("nan"))


_INT_FIELDS = ("max_iterations", "max_tokens", "max_history_size", "reflect_every_n")


class TestAgentSettingsIntegerBound:
    """Review pass 3 note 7: ``max_iterations=10**5000`` was accepted and its ``repr()`` raised (4300-digit
    limit), the bug class of ``num_rounds`` in step 12.8. Every int field stops at
    ``Defaults.MAX_INT_LIMIT``."""

    def test_the_limit_itself_is_accepted_and_the_settings_have_a_repr(self, subtests):
        for field in _INT_FIELDS:
            with subtests.test(field=field):
                agent = _agent(**{field: Defaults.MAX_INT_LIMIT})
                assert getattr(agent.config, field) == Defaults.MAX_INT_LIMIT
                assert field in repr(agent.config)

    def test_a_huge_float_for_an_int_field_is_refused_too(self):
        with pytest.raises(ValueError):
            _agent(max_tokens=1e30)


class TestApprovalRequest:
    """Tests for ApprovalRequest model."""
