from __future__ import annotations

"""Tests for fsm_llm.agents.rewoo module and REWOO FSM definition."""


from fsm_llm.agents import Agent
from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
)
from fsm_llm.agents.rewoo_plan import substitute_evidence_refs
from tests.pattern_seams import execute_all_plans
from tests.test_fsm_llm_agents.support import _make_registry

# ---------------------------------------------------------------------------
# rewoo agent creation
# ---------------------------------------------------------------------------


class TestREWOOAgentCreation:
    """Tests for rewoo agent initialization."""

    def test_create_with_tools(self):
        registry = _make_registry()
        agent = Agent("rewoo", registry)
        assert agent.tools is registry
        assert agent.config is not None

    def test_create_default_config(self):
        registry = _make_registry()
        agent = Agent("rewoo", registry)
        assert agent.config.max_iterations == Defaults.MAX_ITERATIONS


# ---------------------------------------------------------------------------
# REWOO FSM definition
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# REWOO evidence substitution
# ---------------------------------------------------------------------------


class TestREWOOEvidenceSubstitution:
    """Tests for the REWOO evidence reference substitution logic."""

    def test_substitute_missing_reference_placeholder(self):
        evidence = {"E1": "value1"}
        result = substitute_evidence_refs("#E3 not found", evidence)
        assert result == "[unavailable] not found"


# ---------------------------------------------------------------------------
# REWOO constants
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# REWOO plan execution handler
# ---------------------------------------------------------------------------


class TestREWOOPlanExecution:
    """Tests for the plan executor (the body of the primitive ``rewoo_execute``)."""

    def test_execute_empty_plan(self):
        registry = _make_registry()
        agent = Agent("rewoo", registry)
        context = {ContextKeys.PLAN_BLUEPRINT: [], ContextKeys.AGENT_TRACE: []}
        result = execute_all_plans(agent, context)
        assert result[ContextKeys.EVIDENCE] == {}
        assert ContextKeys.ITERATION_COUNT not in result

    def test_execute_non_list_plan_returns_empty(self):
        registry = _make_registry()
        agent = Agent("rewoo", registry)
        context = {
            ContextKeys.PLAN_BLUEPRINT: "not a list",
            ContextKeys.AGENT_TRACE: [],
        }
        result = execute_all_plans(agent, context)
        assert result[ContextKeys.EVIDENCE] == {}
