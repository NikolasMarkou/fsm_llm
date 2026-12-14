"""
Integration tests for the reasoning solve.

These tests verify end-to-end engine behavior that component-level tests miss.
They exercise actual engine orchestration, FSM stacking, context flow, and
the interaction between extensions and core.
"""

from __future__ import annotations

import inspect

from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.reasoning import solve
from fsm_llm.reasoning.constants import ContextKeys, ReasoningType
from fsm_llm.reasoning.solving import final_solution
from fsm_llm.reasoning.strategy_files import solution_keys
from fsm_llm.reasoning.utilities import map_reasoning_type
from tests.test_fsm_llm_reasoning.test_engine_scripted import (
    _PROBLEM,
    _VALID_SCRIPT,
    _ScriptedLLM,
)

# ============================================================================
# Reasoning Engine Integration Tests
# ============================================================================


class TestReasoningSolveIntegration:
    """Integration tests for a reasoning solve end-to-end.

    Driven by a scripted LLM that answers every extraction, so the solve
    really walks the orchestrator, the classifier and a pushed strategy FSM
    to ``final_answer`` (the old mock answered no extraction, so the solve
    only ever stopped on the iteration cap and asserted nothing).
    """

    def test_solve_returns_a_solution(self):
        """solve() returns the solution the script wrote."""
        llm = _ScriptedLLM(_VALID_SCRIPT)
        result = solve(_PROBLEM, llm_interface=llm)

        assert result.status is Status.OK
        assert result.answer == _VALID_SCRIPT["final_solution"]
        assert "reasoning_trace" in result.detail
        assert "summary" in result.detail
        assert llm.requests, "the scripted LLM must have been called"

    def test_solve_completes_within_iteration_limit(self):
        """solve() finishes, message-free, in a bounded number of calls."""
        llm = _ScriptedLLM(_VALID_SCRIPT)
        solve(_PROBLEM, llm_interface=llm)

        assert 0 < len(llm.requests) < 100
        assert all(request.user_message is None for request in llm.requests)

    def test_solve_does_not_mutate_initial_context(self):
        """F-002 (iter-2): the caller's initial_context is copied."""
        llm = _ScriptedLLM(_VALID_SCRIPT)
        initial_context = {"domain": "math", "difficulty": "easy"}
        solve(_PROBLEM, llm_interface=llm, initial_context=initial_context)

        assert initial_context == {"domain": "math", "difficulty": "easy"}
        assert llm.requests

    def test_a_callers_classification_does_not_skip_the_classifier(self):
        """The choice is the solve's own: a seeded one is dropped and the classifier runs."""
        llm = _ScriptedLLM(_VALID_SCRIPT)
        result = solve(
            _PROBLEM,
            llm_interface=llm,
            initial_context={ContextKeys.CLASSIFIED_PROBLEM_TYPE: "reasoning.creative"},
        )

        context = result.detail["final_context"]
        assert context[ContextKeys.CLASSIFIED_PROBLEM_TYPE] == "reasoning.deductive"
        assert [r.call_type for r in llm.completions] == ["classification"]
        assert not llm.field_requests(ContextKeys.RECOMMENDED_REASONING_TYPE)

    def test_fsm_definitions_have_extraction_instructions(self):
        """All reasoning FSM states must have extraction_instructions populated."""
        from fsm_llm.reasoning.strategy_files import FSM_NAMES, load_fsm

        for fsm_name in FSM_NAMES:
            fsm_dict = load_fsm(fsm_name)
            fsm_def = FSMDefinition(**fsm_dict)
            for state_id, state in fsm_def.states.items():
                if state.set is not None and not state.response_instructions:
                    continue  # its `set` writes the keys: nothing to extract
                if state.result is not None:
                    continue  # the failed end of the orchestrator says nothing
                if state.call is not None:
                    continue  # a call state declares no extraction (D-031)
                assert state.extraction_instructions is not None, (
                    f"FSM '{fsm_name}' state '{state_id}' has no extraction_instructions"
                )
                assert len(state.extraction_instructions.strip()) > 0, (
                    f"FSM '{fsm_name}' state '{state_id}' has empty extraction_instructions"
                )

    def test_fsm_definitions_have_response_instructions(self):
        """All reasoning FSM states must have response_instructions populated."""
        from fsm_llm.reasoning.strategy_files import FSM_NAMES, load_fsm

        for fsm_name in FSM_NAMES:
            fsm_dict = load_fsm(fsm_name)
            fsm_def = FSMDefinition(**fsm_dict)
            for state_id, state in fsm_def.states.items():
                assert state.response_instructions is not None, (
                    f"FSM '{fsm_name}' state '{state_id}' has no response_instructions"
                )

    def test_no_bare_instructions_field(self):
        """No reasoning FSM should use the bare 'instructions' field (silently ignored)."""
        from fsm_llm.reasoning.strategy_files import FSM_NAMES, load_fsm

        for fsm_name in FSM_NAMES:
            fsm_dict = load_fsm(fsm_name)
            for state_id, state_dict in fsm_dict.get("states", {}).items():
                assert "instructions" not in state_dict, (
                    f"FSM '{fsm_name}' state '{state_id}' uses bare 'instructions' field "
                    "(silently ignored by Pydantic State model — use extraction_instructions "
                    "and response_instructions instead)"
                )

    def test_max_total_iterations_constant_exists(self):
        """Defaults.MAX_TOTAL_STEPS must exist to prevent infinite loops."""
        from fsm_llm.reasoning.constants import Defaults

        assert hasattr(Defaults, "MAX_TOTAL_STEPS")
        assert isinstance(Defaults.MAX_TOTAL_STEPS, int)
        assert Defaults.MAX_TOTAL_STEPS > 0


class TestFalsySolutionExtraction:
    """ED-001: final_solution (reasoning/solving.py) must use `is not None` instead of truthiness."""

    def test_calculation_result_zero_is_returned(self):
        """CALCULATION_RESULT=0 must be returned, not dropped."""
        context = {ContextKeys.CALCULATION_RESULT: 0}
        result = _answer(context)
        assert result == "0"

    def test_calculation_result_false_is_returned(self):
        """CALCULATION_RESULT=False must be returned as 'False'."""
        context = {ContextKeys.CALCULATION_RESULT: False}
        result = _answer(context)
        assert result == "False"

    def test_proposed_solution_zero_is_returned(self):
        """PROPOSED_SOLUTION=0 must be returned."""
        context = {ContextKeys.PROPOSED_SOLUTION: 0}
        result = _answer(context)
        assert result == "0"

    def test_empty_string_still_falls_through(self):
        """Empty string is a genuinely absent solution — should fall through."""
        context = {ContextKeys.FINAL_SOLUTION: ""}
        result = _answer(context)
        assert "Solution process completed" in result

    def test_none_still_falls_through(self):
        """None is a genuinely absent solution — should fall through."""
        context = {ContextKeys.FINAL_SOLUTION: None}
        result = _answer(context)
        assert "Solution process completed" in result

    def test_priority_order_respected_with_zero(self):
        """FINAL_SOLUTION=0 takes priority over PROPOSED_SOLUTION='real answer'."""
        context = {
            ContextKeys.FINAL_SOLUTION: 0,
            ContextKeys.PROPOSED_SOLUTION: "real answer",
        }
        result = _answer(context)
        assert result == "0"

    def test_fallback_chain_skips_none_finds_zero(self):
        """First key is None, second key is 0 — should return '0'."""
        context = {
            ContextKeys.FINAL_SOLUTION: None,
            ContextKeys.PROPOSED_SOLUTION: None,
            ContextKeys.CALCULATION_RESULT: 0,
        }
        result = _answer(context)
        assert result == "0"


def _answer(context):
    keys = (
        ContextKeys.FINAL_SOLUTION,
        ContextKeys.PROPOSED_SOLUTION,
        *solution_keys(),
    )
    return final_solution(context, keys)


class TestTypeMappingAliases:
    """ED-003: Natural language aliases must map to correct reasoning types."""

    def test_math_maps_to_calculator(self):
        assert map_reasoning_type("math") == ReasoningType.SIMPLE_CALCULATOR.value

    def test_calculator_maps_to_calculator(self):
        assert map_reasoning_type("calculator") == ReasoningType.SIMPLE_CALCULATOR.value

    def test_compute_maps_to_calculator(self):
        assert map_reasoning_type("compute") == ReasoningType.SIMPLE_CALCULATOR.value

    def test_logic_maps_to_deductive(self):
        assert map_reasoning_type("logic") == ReasoningType.DEDUCTIVE.value

    def test_logical_maps_to_deductive(self):
        assert map_reasoning_type("logical") == ReasoningType.DEDUCTIVE.value

    def test_pattern_maps_to_inductive(self):
        assert map_reasoning_type("pattern") == ReasoningType.INDUCTIVE.value

    def test_observation_maps_to_inductive(self):
        assert map_reasoning_type("observation") == ReasoningType.INDUCTIVE.value

    def test_innovative_maps_to_creative(self):
        assert map_reasoning_type("innovative") == ReasoningType.CREATIVE.value

    def test_brainstorm_maps_to_creative(self):
        assert map_reasoning_type("brainstorm") == ReasoningType.CREATIVE.value

    def test_evaluate_maps_to_critical(self):
        assert map_reasoning_type("evaluate") == ReasoningType.CRITICAL.value

    def test_assessment_maps_to_critical(self):
        assert map_reasoning_type("assessment") == ReasoningType.CRITICAL.value

    def test_hypothesis_maps_to_abductive(self):
        assert map_reasoning_type("hypothesis") == ReasoningType.ABDUCTIVE.value

    def test_abduction_maps_to_abductive(self):
        assert map_reasoning_type("abduction") == ReasoningType.ABDUCTIVE.value

    def test_compare_maps_to_analogical(self):
        assert map_reasoning_type("compare") == ReasoningType.ANALOGICAL.value

    def test_case_insensitive(self):
        assert map_reasoning_type("MATH") == ReasoningType.SIMPLE_CALCULATOR.value
        assert map_reasoning_type("Logic") == ReasoningType.DEDUCTIVE.value

    def test_whitespace_stripped(self):
        assert map_reasoning_type("  math  ") == ReasoningType.SIMPLE_CALCULATOR.value

    def test_unknown_still_defaults_to_analytical(self):
        assert (
            map_reasoning_type("quantum_teleportation")
            == ReasoningType.ANALYTICAL.value
        )

    def test_all_canonical_names_map_to_themselves(self):
        """Every ReasoningType enum value should map to itself."""
        for rt in ReasoningType:
            assert map_reasoning_type(rt.value) == rt.value


class TestNoMergeStrategyAlias:
    """H4: no alias of ``ContextMergeStrategy`` comes from the constants module (the solve
    merges nothing itself: the ``call`` state of the orchestrator does, D-031)."""

    def test_the_solve_imports_no_merge_strategy_alias(self):
        from fsm_llm.reasoning import solving

        source = inspect.getsource(solving)
        assert "from .constants import" in source
        import_line = next(
            line for line in source.split("\n") if "from .constants import" in line
        )
        assert "MergeStrategy" not in import_line
        assert "ContextMergeStrategy" not in source
