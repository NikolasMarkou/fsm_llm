from __future__ import annotations

"""Tests for fsm_llm.agents.rewoo module and REWOO FSM definition."""

import pytest

from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    REWOOStates,
)
from fsm_llm.agents.definitions import (
    AgentConfig,
)
from fsm_llm.agents.rewoo import REWOOAgent
from fsm_llm.agents.rewoo_plan import substitute_evidence_refs
from fsm_llm.core.definitions import AgentError, FSMDefinition
from fsm_llm.tools import ToolRegistry
from tests.pattern_fsms import build_rewoo_fsm
from tests.pattern_seams import execute_all_plans
from tests.test_fsm_llm_agents.support import _make_registry

# ---------------------------------------------------------------------------
# REWOOAgent creation
# ---------------------------------------------------------------------------


class TestREWOOAgentCreation:
    """Tests for REWOOAgent initialization."""

    def test_create_with_tools(self):
        registry = _make_registry()
        agent = REWOOAgent(tools=registry)
        assert agent.tools is registry
        assert agent.config is not None

    def test_create_with_config(self):
        registry = _make_registry()
        config = AgentConfig(max_iterations=5, model="gpt-4o-mini")
        agent = REWOOAgent(tools=registry, config=config)
        assert agent.config.max_iterations == 5
        assert agent.config.model == "gpt-4o-mini"

    def test_create_empty_registry_raises(self):
        registry = ToolRegistry()
        with pytest.raises(AgentError, match="empty tool registry"):
            REWOOAgent(tools=registry)

    def test_create_default_config(self):
        registry = _make_registry()
        agent = REWOOAgent(tools=registry)
        assert isinstance(agent.config, AgentConfig)
        assert agent.config.max_iterations == Defaults.MAX_ITERATIONS

    def test_has_register_handlers_method(self):
        registry = _make_registry()
        agent = REWOOAgent(tools=registry)
        assert hasattr(agent, "_register_handlers")
        assert callable(agent._register_handlers)

    def test_has_run_method(self):
        registry = _make_registry()
        agent = REWOOAgent(tools=registry)
        assert hasattr(agent, "run")
        assert callable(agent.run)

    def test_stores_tools_reference(self):
        registry = _make_registry()
        agent = REWOOAgent(tools=registry)
        assert agent.tools is registry
        assert len(agent.tools) == 2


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

    def test_the_states_that_ask_a_model_are_plan_all_and_solve(self):
        """REWOO costs two model calls: the other two states are code only."""
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        asking = {
            name
            for name, state in fsm["states"].items()
            if state.get("field_extractions") or state.get("response_instructions")
        }
        assert asking == {"plan_all", "solve"}

    def test_plan_all_transitions_to_execute_plans(self):
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        targets = {t["target_state"] for t in fsm["states"]["plan_all"]["transitions"]}
        assert targets == {"execute_plans", "plan_cut"}

    def test_execute_plans_transitions_to_solve(self):
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        targets = {
            t["target_state"] for t in fsm["states"]["execute_plans"]["transitions"]
        }
        assert targets == {"solve"}

    def test_solve_is_terminal(self):
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        assert fsm["states"]["solve"]["transitions"] == []

    def test_solve_has_empty_transitions_list(self):
        """Terminal state should have an empty list, not missing transitions key."""
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        assert isinstance(fsm["states"]["solve"]["transitions"], list)
        assert len(fsm["states"]["solve"]["transitions"]) == 0

    def test_every_flow_ends_in_solve(self):
        """plan_all -> execute_plans -> solve; a cut plan goes plan_all -> plan_cut -> solve."""
        registry = _make_registry()
        states = build_rewoo_fsm(registry)["states"]

        assert {
            name: [t["target_state"] for t in state["transitions"]]
            for name, state in states.items()
        } == {
            "plan_all": ["plan_cut", "execute_plans"],
            "execute_plans": ["solve"],
            "plan_cut": ["solve"],
            "solve": [],
        }
        assert states["execute_plans"]["call"]["target"] == "rewoo_execute"
        assert "call" not in states["plan_cut"]

    def test_plan_all_has_no_state_level_bulk_instructions(self):
        # plan 07ad3f8c step 10: the typed plan_blueprint field is the only
        # extraction of plan_all (one LLM call less per run).
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        state = fsm["states"]["plan_all"]
        assert state["extraction_instructions"] == ""
        assert [f["field_name"] for f in state["field_extractions"]] == [
            "plan_blueprint"
        ]

    def test_plan_all_has_tool_info(self):
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        (plan_field,) = fsm["states"]["plan_all"]["field_extractions"]
        assert "search" in plan_field["extraction_instructions"]
        assert "calculate" in plan_field["extraction_instructions"]

    def test_solve_speaks_and_extracts_nothing(self):
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        state = fsm["states"]["solve"]
        assert "extraction_instructions" not in state
        assert state["response_instructions"]

    def test_only_solve_has_response_instructions(self):
        """Intermediate states are silent (empty response_instructions)."""
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        for state_name, state in fsm["states"].items():
            assert "response_instructions" in state, (
                f"State '{state_name}' is missing response_instructions"
            )
            spoken = len(state["response_instructions"]) > 0
            assert spoken is (state_name == "solve"), state_name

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

    def test_substitute_string_reference(self):
        evidence = {"E1": "Paris population: 2M"}
        result = substitute_evidence_refs("The answer is #E1", evidence)
        assert result == "The answer is Paris population: 2M"

    def test_substitute_multiple_references(self):
        evidence = {"E1": "value1", "E2": "value2"}
        result = substitute_evidence_refs("#E1 and #E2", evidence)
        assert result == "value1 and value2"

    def test_substitute_missing_reference_placeholder(self):
        evidence = {"E1": "value1"}
        result = substitute_evidence_refs("#E3 not found", evidence)
        assert result == "[unavailable] not found"

    def test_substitute_in_dict(self):
        evidence = {"E1": "Paris"}
        result = substitute_evidence_refs({"query": "Population of #E1"}, evidence)
        assert result["query"] == "Population of Paris"

    def test_substitute_in_list(self):
        evidence = {"E1": "value"}
        result = substitute_evidence_refs(["#E1", "no ref"], evidence)
        assert result == ["value", "no ref"]

    def test_substitute_non_string_passthrough(self):
        evidence = {"E1": "value"}
        assert substitute_evidence_refs(42, evidence) == 42
        assert substitute_evidence_refs(None, evidence) is None
        assert substitute_evidence_refs(True, evidence) is True

    def test_substitute_nested_dict(self):
        evidence = {"E1": "deep_value"}
        result = substitute_evidence_refs({"outer": {"inner": "#E1"}}, evidence)
        assert result["outer"]["inner"] == "deep_value"


# ---------------------------------------------------------------------------
# REWOO constants
# ---------------------------------------------------------------------------


class TestREWOOConstants:
    """Tests for REWOO-specific constants."""

    def test_rewoo_states_exist(self):
        assert REWOOStates.PLAN_ALL == "plan_all"
        assert REWOOStates.EXECUTE_PLANS == "execute_plans"
        assert REWOOStates.PLAN_CUT == "plan_cut"
        assert REWOOStates.SOLVE == "solve"

    def test_rewoo_context_keys_exist(self):
        assert hasattr(ContextKeys, "EVIDENCE")
        assert hasattr(ContextKeys, "PLAN_BLUEPRINT")

    def test_rewoo_context_key_values(self):
        assert ContextKeys.EVIDENCE == "evidence"
        assert ContextKeys.PLAN_BLUEPRINT == "plan_blueprint"

    def test_states_match_fsm_state_names(self):
        """Constants should match the actual FSM state names."""
        registry = _make_registry()
        fsm = build_rewoo_fsm(registry)
        state_names = set(fsm["states"].keys())

        constant_values = {
            REWOOStates.PLAN_ALL,
            REWOOStates.EXECUTE_PLANS,
            REWOOStates.PLAN_CUT,
            REWOOStates.SOLVE,
        }
        assert state_names == constant_values


# ---------------------------------------------------------------------------
# REWOO plan execution handler
# ---------------------------------------------------------------------------


class TestREWOOPlanExecution:
    """Tests for the plan executor (the body of the primitive ``rewoo_execute``)."""

    def test_execute_empty_plan(self):
        registry = _make_registry()
        agent = REWOOAgent(tools=registry)
        context = {ContextKeys.PLAN_BLUEPRINT: [], ContextKeys.AGENT_TRACE: []}
        result = execute_all_plans(agent, context)
        assert result[ContextKeys.EVIDENCE] == {}
        assert ContextKeys.ITERATION_COUNT not in result

    def test_execute_non_list_plan_returns_empty(self):
        registry = _make_registry()
        agent = REWOOAgent(tools=registry)
        context = {
            ContextKeys.PLAN_BLUEPRINT: "not a list",
            ContextKeys.AGENT_TRACE: [],
        }
        result = execute_all_plans(agent, context)
        assert result[ContextKeys.EVIDENCE] == {}

    def test_execute_single_plan_step(self):
        registry = _make_registry()
        agent = REWOOAgent(tools=registry)
        context = {
            ContextKeys.PLAN_BLUEPRINT: [
                {
                    "plan_id": 1,
                    "tool_name": "search",
                    "tool_input": {"query": "test"},
                    "description": "Search for test",
                }
            ],
            ContextKeys.AGENT_TRACE: [],
        }
        result = execute_all_plans(agent, context)
        assert "E1" in result[ContextKeys.EVIDENCE]
        assert ContextKeys.ITERATION_COUNT not in result
        assert len(result[ContextKeys.REWOO_TRACE]) == 1

    def test_execute_plan_with_evidence_substitution(self):
        registry = _make_registry()
        agent = REWOOAgent(tools=registry)
        context = {
            ContextKeys.PLAN_BLUEPRINT: [
                {
                    "plan_id": 1,
                    "tool_name": "search",
                    "tool_input": {"query": "France population"},
                    "description": "Get population",
                },
                {
                    "plan_id": 2,
                    "tool_name": "search",
                    "tool_input": {"query": "verify #E1"},
                    "description": "Verify population",
                },
            ],
            ContextKeys.AGENT_TRACE: [],
        }
        result = execute_all_plans(agent, context)
        assert "E1" in result[ContextKeys.EVIDENCE]
        assert "E2" in result[ContextKeys.EVIDENCE]
        assert ContextKeys.ITERATION_COUNT not in result

    def test_execute_plan_skips_non_dict_steps(self):
        registry = _make_registry()
        agent = REWOOAgent(tools=registry)
        context = {
            ContextKeys.PLAN_BLUEPRINT: [
                "not a dict",
                42,
                {
                    "plan_id": 1,
                    "tool_name": "search",
                    "tool_input": {"query": "test"},
                    "description": "Valid step",
                },
            ],
            ContextKeys.AGENT_TRACE: [],
        }
        result = execute_all_plans(agent, context)
        # Only the valid dict step should produce evidence
        assert "E1" in result[ContextKeys.EVIDENCE]
        assert len(result[ContextKeys.REWOO_TRACE]) == 1
