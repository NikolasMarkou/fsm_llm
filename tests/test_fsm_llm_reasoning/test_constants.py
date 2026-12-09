"""
Unit tests for reasoning engine constants.
"""

from __future__ import annotations

import pytest

from fsm_llm.core.verify import FSMValidator
from fsm_llm.reasoning.constants import (
    ORCHESTRATOR_HANDLER_ONLY_KEYS,
    ContextKeys,
    Defaults,
    ErrorMessages,
    OrchestratorStates,
    ReasoningType,
    solve_step_budget,
)
from fsm_llm.reasoning.primitives import validate_solution
from fsm_llm.reasoning.strategy_files import load_fsm


class TestReasoningType:
    """Test ReasoningType enum."""

    def test_all_values(self):
        expected = {
            "simple_calculator",
            "analytical",
            "deductive",
            "inductive",
            "abductive",
            "analogical",
            "creative",
            "critical",
            "hybrid",
        }
        actual = {rt.value for rt in ReasoningType}
        assert actual == expected

    def test_count(self):
        assert len(ReasoningType) == 9

    def test_string_enum(self):
        assert isinstance(ReasoningType.ANALYTICAL, str)
        assert ReasoningType.ANALYTICAL == "analytical"

    def test_from_value(self):
        assert ReasoningType("analytical") == ReasoningType.ANALYTICAL

    def test_invalid_value(self):
        with pytest.raises(ValueError):
            ReasoningType("nonexistent")


class TestOrchestratorStates:
    """Test OrchestratorStates constants."""

    def test_all_states_defined(self):
        assert OrchestratorStates.PROBLEM_ANALYSIS == "problem_analysis"
        assert OrchestratorStates.STRATEGY_SELECTION == "strategy_selection"
        assert OrchestratorStates.EXECUTE_REASONING == "execute_reasoning"
        assert OrchestratorStates.SYNTHESIZE_SOLUTION == "synthesize_solution"
        assert OrchestratorStates.VALIDATE_REFINE == "validate_refine"
        assert OrchestratorStates.FINAL_ANSWER == "final_answer"
        states = load_fsm("orchestrator")["states"]
        for name in ("CLASSIFY", "SOLVE_FAILED"):
            assert getattr(OrchestratorStates, name) in states


class TestContextKeys:
    """Test ContextKeys has all expected key groups."""

    def test_problem_keys(self):
        assert ContextKeys.PROBLEM_STATEMENT == "problem_statement"
        assert ContextKeys.PROBLEM_TYPE == "problem_type"
        assert ContextKeys.PROBLEM_COMPONENTS == "problem_components"

    def test_solution_keys(self):
        assert ContextKeys.PROPOSED_SOLUTION == "proposed_solution"
        assert ContextKeys.FINAL_SOLUTION == "final_solution"
        assert ContextKeys.KEY_INSIGHTS == "key_insights"

    def test_validation_keys(self):
        assert ContextKeys.VALIDATION_RESULT == "validation_result"
        assert ContextKeys.SOLUTION_CONFIDENCE == "solution_confidence"

    def test_execution_control_keys(self):
        # the push flag and the pushed FSM are gone: the call state pushes (D-031)
        assert not hasattr(ContextKeys, "REASONING_PUSH_PENDING")
        assert not hasattr(ContextKeys, "REASONING_FSM_TO_PUSH")
        assert ContextKeys.CALL_RESULT == "call_result"
        assert ContextKeys.REASONING_TYPE_SELECTED == "reasoning_type_selected"
        assert ContextKeys.RETRY_COUNT == "retry_count"
        assert ContextKeys.MAX_RETRIES_REACHED == "max_retries_reached"

    def test_calculator_keys(self):
        assert ContextKeys.CALCULATION_EXPRESSION == "calculation_expression"
        assert ContextKeys.CALCULATION_RESULT == "calculation_result"
        assert ContextKeys.CALCULATION_ERROR == "calculation_error"

    def test_reasoning_type_result_keys(self):
        """Each reasoning type should have result keys."""
        assert ContextKeys.DEDUCTIVE_CONCLUSION == "deductive_conclusion"
        assert ContextKeys.INDUCTIVE_HYPOTHESIS == "inductive_hypothesis"
        assert ContextKeys.BEST_CREATIVE_SOLUTION == "best_creative_solution"
        assert ContextKeys.CRITICAL_ASSESSMENT == "critical_assessment"
        assert ContextKeys.FINAL_HYBRID_SOLUTION == "final_hybrid_solution"
        assert ContextKeys.BEST_EXPLANATION == "best_explanation"
        assert ContextKeys.ANALOGICAL_SOLUTION == "analogical_solution"


class TestDefaults:
    """Test Defaults configuration values."""

    def test_values(self):
        assert Defaults.MAX_RETRIES == 3
        assert Defaults.MIN_SOLUTION_LENGTH == 20

    def test_solve_steps_budget_is_cumulative(self):
        """D-013: orchestrator steps, one classifier run and one full strategy run per
        attempt. The two budgets are the ``call.max_steps`` of the orchestrator file and
        ``solve_step_budget`` derives the total (plan baa37f40 D-032)."""
        states = load_fsm("orchestrator")["states"]
        strategy = states["execute_reasoning"]["call"]["max_steps"]
        classifier = states["classify"]["call"]["max_steps"]
        assert not hasattr(Defaults, "MAX_SOLVE_STEPS")
        assert solve_step_budget(strategy, classifier) == (
            Defaults.MAX_TOTAL_STEPS
            + classifier
            + (Defaults.MAX_RETRIES + 1) * strategy
        )
        assert solve_step_budget(strategy, classifier) == 180


class TestHandlerOnlyKeys:
    """D-054 of plan 944e2692: the orchestrator's handler-owned keys."""

    def test_orchestrator_list(self):
        assert (
            set(ORCHESTRATOR_HANDLER_ONLY_KEYS)
            == {
                "validation_result",
                "validation_checks",
                "max_retries_reached",
                "retry_count",
                "solution_confidence",
                "reasoning_type_selected",
                "classified_problem_type",
                "calculation_result",  # D-052 of plan 51fde95b: no bulk claim is the answer
                "calculation_error_details",
                "preferred_reasoning_type",  # review iter1: a bulk claim must not pick the strategy
            }
        )

    def test_the_fsm_definitions_carry_them(self):
        assert load_fsm("orchestrator")["handler_only_keys"] == list(
            ORCHESTRATOR_HANDLER_ONLY_KEYS
        )
        assert "handler_only_keys" not in load_fsm("hybrid")
        assert load_fsm("simple_calculator")["handler_only_keys"] == [
            ContextKeys.CALCULATION_RESULT,
            ContextKeys.CALCULATION_ERROR,
        ]

    def test_the_calculator_fsm_validates_clean(self):
        """No D-054 warning: the handler-written keys are not ``required_context_keys``."""
        result = FSMValidator(load_fsm("simple_calculator")).validate()
        assert result.is_valid
        assert not result.warnings


class TestErrorMessages:
    """Test error message templates."""

    def test_format_strings(self):
        assert not hasattr(
            ErrorMessages, "INVALID_REASONING_TYPE"
        )  # the dead branch is gone

    def test_plain_messages(self):
        assert ErrorMessages.MAX_RETRIES_EXCEEDED


class TestRemovedLegacyConstants:
    """Absence pins: each name existed (unread) on the commit before its removal."""

    @pytest.mark.parametrize("name", ["OPERAND1", "OPERAND2", "OPERATOR"])
    def test_context_key_is_gone(self, name):
        assert not hasattr(ContextKeys, name)

    @pytest.mark.parametrize("name", ["MAX_CONTEXT_SIZE", "CONTEXT_PRUNE_THRESHOLD"])
    def test_defaults_name_is_gone(self, name):
        assert not hasattr(Defaults, name)

    @pytest.mark.parametrize(
        "name", ["CONTEXT_TOO_LARGE", "VALIDATION_FAILED", "CALCULATION_ERROR"]
    )
    def test_error_message_name_is_gone(self, name):
        assert not hasattr(ErrorMessages, name)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestMagicNumberConstants:
    """F-011: Magic numbers should be in Defaults, not hardcoded."""

    def test_min_solution_length_constant_exists(self):
        assert hasattr(Defaults, "MIN_SOLUTION_LENGTH")
        assert Defaults.MIN_SOLUTION_LENGTH == 20

    def test_validate_solution_uses_min_solution_length(self):
        """Verify validate_solution uses MIN_SOLUTION_LENGTH constant."""
        context = {
            ContextKeys.PROPOSED_SOLUTION: "short",  # < MIN_SOLUTION_LENGTH
            ContextKeys.KEY_INSIGHTS: "some insight",
            ContextKeys.RETRY_COUNT: 0,
        }
        result = validate_solution(context)
        assert result[ContextKeys.VALIDATION_RESULT] is False
