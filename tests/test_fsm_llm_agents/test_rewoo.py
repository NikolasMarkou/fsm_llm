from __future__ import annotations

"""Tests for fsm_llm.agents.rewoo module and REWOO FSM definition."""


from fsm_llm.agents import Agent
from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
)
from fsm_llm.agents.rewoo_plan import substitute_evidence_refs
from fsm_llm.core.definitions import FSMDefinition
from tests.pattern_fsms import build_rewoo_fsm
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


class TestREWOOFSM:
    """Tests for build_rewoo_fsm function."""

    def test_basic_fsm_structure(self):
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)

        assert fsm["name"] == "rewoo_agent"
        assert fsm["initial_state"] == "plan_all"
        assert "persona" in fsm
        assert "states" in fsm

    def test_fsm_is_valid_definition(self):
        """The generated FSM should be parseable as an FSMDefinition."""
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        fsm_def = FSMDefinition(**fsm)
        assert fsm_def.name == "rewoo_agent"

    def test_fsm_has_all_required_states(self):
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        expected_states = {"plan_all", "execute_plans", "plan_cut", "solve"}
        assert set(fsm["states"].keys()) == expected_states

    def test_solve_has_empty_transitions_list(self):
        """Terminal state should have an empty list, not missing transitions key."""
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        assert isinstance(fsm["states"]["solve"]["transitions"], list)
        assert len(fsm["states"]["solve"]["transitions"]) == 0

    def test_task_never_changes_the_definition(self):
        # The task is only a semantic registry's retrieval query: a plain
        # registry gives one definition, one description (D-002 and D-008
        # of plan a555dcfe).
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry, task_description="Some task")
        assert fsm == build_rewoo_fsm(registry)

    def test_default_task_description(self):
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        assert (
            "rewoo" in fsm["description"].lower()
            or "planning" in fsm["description"].lower()
        )

    def test_persona_mentions_plan(self):
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        assert "plan" in fsm["persona"].lower()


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


class TestREWOOConstants:
    """Tests for REWOO-specific constants."""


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
