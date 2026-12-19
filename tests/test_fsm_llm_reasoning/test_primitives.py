"""Tests of the private primitives (``fsm_llm.reasoning.primitives``) and of the answer
helpers of a solve."""

from __future__ import annotations

from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.reasoning.constants import (
    ContextKeys,
    Defaults,
    ErrorMessages,
    ReasoningType,
)
from fsm_llm.reasoning.primitives import (
    execute_calculation,
    validate_solution,
)
from fsm_llm.reasoning.solving import final_solution
from fsm_llm.reasoning.strategy_files import load_fsm, solution_keys


class TestValidateSolution:
    """Test validate_solution."""

    def test_empty_solution(self):
        ctx = {
            ContextKeys.PROPOSED_SOLUTION: "",
            ContextKeys.KEY_INSIGHTS: [],
        }
        result = validate_solution(ctx)

        assert result[ContextKeys.VALIDATION_RESULT] is False
        assert result[ContextKeys.VALIDATION_CHECKS]["has_solution"] is False

    def test_retry_count_incremented_on_failure(self):
        ctx = {
            ContextKeys.PROPOSED_SOLUTION: "",
            ContextKeys.RETRY_COUNT: 0,
        }
        result = validate_solution(ctx)

        assert result[ContextKeys.RETRY_COUNT] == 1
        assert result[ContextKeys.MAX_RETRIES_REACHED] is False


class TestNonStrProblemStatement:
    """A non-str problem_statement reads as empty (the validator is critical,
    D-058, so a raise would stop the solve), as a non-str problem_type does."""

    def test_the_validator_reads_it_as_empty(self, subtests):
        for statement in [42, 3.5, None, ["a b"], {"a": 1}]:
            with subtests.test(statement=statement):
                context = {
                    ContextKeys.PROPOSED_SOLUTION: "x" * 50,
                    ContextKeys.KEY_INSIGHTS: ["i"],
                }
                expected = validate_solution(
                    {**context, ContextKeys.PROBLEM_STATEMENT: ""}
                )
                result = validate_solution(
                    {**context, ContextKeys.PROBLEM_STATEMENT: statement}
                )
                assert result == expected
                assert (
                    result[ContextKeys.VALIDATION_CHECKS]["addresses_problem"] is True
                )


class TestTheRetryLimit:
    """One rule, in the verdict: a failed attempt counts until ``MAX_RETRIES``."""

    def test_a_missing_solution_counts_the_last_attempt(self):
        result = validate_solution(
            {
                ContextKeys.PROBLEM_STATEMENT: "Explain the tides.",
                ContextKeys.RETRY_COUNT: Defaults.MAX_RETRIES - 1,
            }
        )
        assert result[ContextKeys.VALIDATION_RESULT] is False
        assert result[ContextKeys.RETRY_COUNT] == Defaults.MAX_RETRIES
        assert result[ContextKeys.MAX_RETRIES_REACHED] is True

    def test_a_calculator_verdict_costs_no_retry(self):
        result = validate_solution(
            {
                ContextKeys.PROPOSED_SOLUTION: 5,
                ContextKeys.REASONING_TYPE_SELECTED: ReasoningType.SIMPLE_CALCULATOR,
                ContextKeys.PROBLEM_STATEMENT: "What is 2 + 3?",
                ContextKeys.RETRY_COUNT: 0,
            }
        )
        assert result[ContextKeys.VALIDATION_RESULT] is True
        assert result[ContextKeys.RETRY_COUNT] == 0


def _answer(context):
    keys = (
        ContextKeys.FINAL_SOLUTION,
        ContextKeys.PROPOSED_SOLUTION,
        *solution_keys(),
    )
    return final_solution(context, keys)


class TestTheAnswer:
    """The answer of a finished context: the first solution key that holds one."""

    def test_the_retry_limit_says_so(self):
        context = {ContextKeys.MAX_RETRIES_REACHED: True}
        assert _answer(context) == ErrorMessages.MAX_RETRIES_EXCEEDED


_EXPR = ContextKeys.CALCULATION_EXPRESSION
_RESULT = ContextKeys.CALCULATION_RESULT
_ERROR = ContextKeys.CALCULATION_ERROR
_SELECTED = {ContextKeys.REASONING_TYPE_SELECTED: ReasoningType.SIMPLE_CALCULATOR.value}


class TestExecuteCalculation:
    """The calculator: no model call, two keys written, never raises."""

    def test_writes_the_result_and_clears_the_error(self, subtests):
        for expression, value in [
            ("0.15 * 240", 36),
            ("5 - 5", 0),
            ("2 ** 100", 2**100),
        ]:
            with subtests.test(expression=expression, value=value):
                out = execute_calculation({_EXPR: expression, _ERROR: "stale"})
                assert out == {_RESULT: value, _ERROR: None}
                assert type(out[_RESULT]) is type(value)


def _final_solution(context):
    """What ``final_answer`` of the orchestrator sets over *context*."""
    final = load_fsm("orchestrator")["states"]["final_answer"]
    return evaluate_logic(final["set"]["final_solution"], context)


class TestTheFinalAnswerOfACalculatorSolve:
    """Entering ``final_answer`` a calculator run answers with its result or its refusal,
    never with the model's copy; any other solve writes its answer in that state."""

    def test_a_refusal_is_the_final_solution(self):
        context = {
            **_SELECTED,
            ContextKeys.CALCULATION_ERROR_DETAILS: "division by zero",
            ContextKeys.FINAL_SOLUTION: "42",
        }
        assert _final_solution(context) == (
            "The calculation could not be completed: division by zero"
        )
