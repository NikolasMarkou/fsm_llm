"""Tests of the private primitives (``fsm_llm.reasoning.primitives``) and of the answer
helpers of a solve."""

from __future__ import annotations

import pytest

from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.reasoning.constants import (
    ContextKeys,
    Defaults,
    ErrorMessages,
    ReasoningType,
)
from fsm_llm.reasoning.primitives import (
    execute_calculation,
    private_primitives,
    validate_solution,
)
from fsm_llm.reasoning.selection import builtin_choices
from fsm_llm.reasoning.solving import final_solution, reasoning_summary
from fsm_llm.reasoning.strategy_files import load_fsm, solution_keys


class TestValidateSolution:
    """Test validate_solution."""

    def test_valid_complex_solution(self):
        ctx = {
            ContextKeys.PROPOSED_SOLUTION: "This is a detailed solution with multiple steps addressing the problem",
            ContextKeys.KEY_INSIGHTS: ["insight1", "insight2"],
            ContextKeys.PROBLEM_STATEMENT: "How to solve this complex problem?",
        }
        result = validate_solution(ctx)

        assert result[ContextKeys.VALIDATION_RESULT] is True
        assert result[ContextKeys.SOLUTION_CONFIDENCE] == 1.0
        assert result[ContextKeys.VALIDATION_CHECKS]["has_solution"] is True
        assert result[ContextKeys.VALIDATION_CHECKS]["has_insights"] is True
        assert result[ContextKeys.VALIDATION_CHECKS]["sufficient_detail"] is True
        assert result[ContextKeys.VALIDATION_CHECKS]["addresses_problem"] is True

    def test_empty_solution(self):
        ctx = {
            ContextKeys.PROPOSED_SOLUTION: "",
            ContextKeys.KEY_INSIGHTS: [],
        }
        result = validate_solution(ctx)

        assert result[ContextKeys.VALIDATION_RESULT] is False
        assert result[ContextKeys.VALIDATION_CHECKS]["has_solution"] is False

    def test_simple_calculator_relaxed_validation(self):
        """Simple calculator problems should accept short solutions."""
        ctx = {
            ContextKeys.PROPOSED_SOLUTION: "42",
            ContextKeys.PROBLEM_TYPE: "arithmetic",
            ContextKeys.REASONING_STRATEGY: "simple_calculator",
        }
        result = validate_solution(ctx)

        assert result[ContextKeys.VALIDATION_RESULT] is True
        assert result[ContextKeys.VALIDATION_CHECKS]["sufficient_detail"] is True
        assert (
            result[ContextKeys.VALIDATION_CHECKS]["has_insights"] is True
        )  # relaxed for simple

    def test_a_zero_or_false_answer_is_a_solution(self, subtests):
        """Review pass 15 W4: `bool(solution)` took 0 and False for "no
        solution", so "5 - 5 = 0" burned every retry."""
        for answer in [0, 0.0, False]:
            with subtests.test(answer=answer):
                ctx = {
                    ContextKeys.PROPOSED_SOLUTION: answer,
                    ContextKeys.PROBLEM_TYPE: "arithmetic",
                    ContextKeys.RETRY_COUNT: 0,
                }
                result = validate_solution(ctx)

                assert result[ContextKeys.VALIDATION_CHECKS]["has_solution"] is True
                assert result[ContextKeys.VALIDATION_RESULT] is True
                assert result[ContextKeys.RETRY_COUNT] == 0

    @pytest.mark.parametrize("missing", [None, ""])
    def test_only_none_or_an_empty_string_is_no_solution(self, missing):
        ctx = {
            ContextKeys.PROPOSED_SOLUTION: missing,
            ContextKeys.PROBLEM_TYPE: "arithmetic",
        }
        result = validate_solution(ctx)

        assert result[ContextKeys.VALIDATION_CHECKS]["has_solution"] is False
        assert result[ContextKeys.VALIDATION_RESULT] is False

    def test_retry_count_incremented_on_failure(self):
        ctx = {
            ContextKeys.PROPOSED_SOLUTION: "",
            ContextKeys.RETRY_COUNT: 0,
        }
        result = validate_solution(ctx)

        assert result[ContextKeys.RETRY_COUNT] == 1
        assert result[ContextKeys.MAX_RETRIES_REACHED] is False

    def test_max_retries_reached(self):
        ctx = {
            ContextKeys.PROPOSED_SOLUTION: "",
            ContextKeys.RETRY_COUNT: Defaults.MAX_RETRIES,
        }
        result = validate_solution(ctx)

        assert result[ContextKeys.MAX_RETRIES_REACHED] is True

    def test_addresses_problem_overlap(self):
        """Solution should have word overlap with problem."""
        ctx = {
            ContextKeys.PROPOSED_SOLUTION: "The algorithm has time complexity O(n log n) for sorting",
            ContextKeys.KEY_INSIGHTS: ["sorting is key"],
            ContextKeys.PROBLEM_STATEMENT: "What is the time complexity of merge sort algorithm?",
        }
        result = validate_solution(ctx)

        assert result[ContextKeys.VALIDATION_CHECKS]["addresses_problem"] is True

    def test_no_overlap_still_counted(self):
        """Solution with no word overlap should still count addresses_problem if solution exists."""
        ctx = {
            ContextKeys.PROPOSED_SOLUTION: "xyz abc completely unrelated long enough text here",
            ContextKeys.KEY_INSIGHTS: ["insight"],
            ContextKeys.PROBLEM_STATEMENT: "",
        }
        result = validate_solution(ctx)
        # Empty problem_statement -> addresses_problem defaults to has_solution
        assert result[ContextKeys.VALIDATION_CHECKS]["addresses_problem"] is True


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


class TestThePrivateRegistry:
    def test_the_calculator_alone_without_choices(self):
        assert private_primitives().tool_names == ["reasoning_calculate"]

    def test_the_choice_and_the_verdict_with_them(self):
        assert private_primitives(builtin_choices()).tool_names == [
            "reasoning_calculate",
            "reasoning_select",
            "reasoning_validate",
        ]


def _answer(context):
    keys = (
        ContextKeys.FINAL_SOLUTION,
        ContextKeys.PROPOSED_SOLUTION,
        *solution_keys(),
    )
    return final_solution(context, keys)


class TestTheAnswer:
    """The answer of a finished context: the first solution key that holds one."""

    def test_the_final_solution_wins(self):
        context = {
            ContextKeys.FINAL_SOLUTION: "final",
            ContextKeys.PROPOSED_SOLUTION: "proposed",
        }
        assert _answer(context) == "final"

    def test_the_proposed_solution_is_next(self):
        assert _answer({ContextKeys.PROPOSED_SOLUTION: "proposed"}) == "proposed"

    def test_a_strategy_key_is_read(self):
        assert _answer({ContextKeys.CALCULATION_RESULT: "42"}) == "42"

    def test_the_retry_limit_says_so(self):
        context = {ContextKeys.MAX_RETRIES_REACHED: True}
        assert _answer(context) == ErrorMessages.MAX_RETRIES_EXCEEDED

    def test_no_solution_says_so(self):
        assert "no explicit solution" in _answer({}).lower()

    def test_the_summary_lines(self):
        summary = reasoning_summary(
            {
                "total_steps": 5,
                "reasoning_types_used": ["analytical", "deductive"],
                "final_confidence": 0.85,
            }
        )
        assert "5" in summary
        assert "analytical" in summary
        assert "85" in summary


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

    @pytest.mark.parametrize(
        "context",
        [{}, {_EXPR: None}, {_EXPR: ""}, {_EXPR: ["1+1"]}, {_EXPR: 5}]
        + [{_EXPR: text} for text in ("10 / 0", "x + 1", "9 ** 9 ** 9", "2 ^ 3")],
    )
    def test_a_bad_expression_is_an_error_result_not_an_exception(self, context):
        out = execute_calculation(context)
        assert set(out) == {_RESULT, _ERROR}
        assert out[_RESULT] is None
        assert isinstance(out[_ERROR], str) and out[_ERROR]


def _final_solution(context):
    """What ``final_answer`` of the orchestrator sets over *context*."""
    final = load_fsm("orchestrator")["states"]["final_answer"]
    return evaluate_logic(final["set"]["final_solution"], context)


class TestTheFinalAnswerOfACalculatorSolve:
    """Entering ``final_answer`` a calculator run answers with its result or its refusal,
    never with the model's copy; any other solve writes its answer in that state."""

    def test_the_result_is_the_final_solution(self, subtests):
        for result, text in [(36, "36"), (0, "0"), (2**100, str(2**100)), (0.5, "0.5")]:
            with subtests.test(result=result, text=text):
                context = {
                    **_SELECTED,
                    _RESULT: result,
                    ContextKeys.FINAL_SOLUTION: "35",
                }
                assert _final_solution(context) == text

    def test_a_refusal_is_the_final_solution(self):
        context = {
            **_SELECTED,
            ContextKeys.CALCULATION_ERROR_DETAILS: "division by zero",
            ContextKeys.FINAL_SOLUTION: "42",
        }
        assert _final_solution(context) == (
            "The calculation could not be completed: division by zero"
        )

    def test_nothing_else_is_set(self, subtests):
        """``set`` of null drops the key, so ``final_answer`` extracts it itself."""
        for context in [
            {},
            {ContextKeys.REASONING_TYPE_SELECTED: "analytical", _RESULT: 5},
            dict(_SELECTED),
            {**_SELECTED, _RESULT: None},
        ]:
            for written in [None, "the model's text"]:
                with subtests.test(context=context, written=written):
                    if written is not None:
                        context = {**context, ContextKeys.FINAL_SOLUTION: written}
                    assert _final_solution(context) is None
