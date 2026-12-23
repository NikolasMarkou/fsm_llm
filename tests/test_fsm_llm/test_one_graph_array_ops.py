"""JsonLogic array operators (`map filter reduce all some none merge`) and the
work bound of `evaluate_logic` (plan 31d45e86, step 2).

Semantics are those of json-logic-js: a lambda body sees only its element (for
`reduce`, `{current, accumulator}`), never the context. The evaluator stays pure
and bounded: a pathological expression is refused, never hung.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from fsm_llm.constants import (
    MAX_JSONLOGIC_DEPTH,
    MAX_JSONLOGIC_RESULT_CHARS,
)
from fsm_llm.core.definitions import (
    FSMContext,
    FSMDefinition,
    Transition,
    TransitionCondition,
    TransitionEvaluationError,
    TransitionEvaluationResult,
    logic_has_unresolvable_reads,
)
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.core.verify import FSMValidator
from tests.test_fsm_llm.support import _a2_state

_ARRAY_OPERATORS = {"map", "filter", "reduce", "all", "some", "none", "merge"}


def _var(name: str = "") -> dict[str, Any]:
    return {"var": name}


class TestMap:
    def test_non_array_is_empty(self):
        assert evaluate_logic({"map": [{"var": "x"}, _var()]}, {"x": "abc"}) == []
        assert evaluate_logic({"map": [{"var": "x"}, _var()]}, {"x": {"a": 1}}) == []
        assert evaluate_logic({"map": [{"var": "gone"}, _var()]}, {}) == []


class TestFilter:
    def test_non_array_is_empty(self):
        assert evaluate_logic({"filter": [{"var": "x"}, True]}, {"x": 5}) == []

    def test_empty(self):
        assert evaluate_logic({"filter": [[], True]}, {}) == []


class TestReduce:
    def test_initial_defaults_to_null(self):
        logic = {"reduce": [[1, 2], _var("accumulator")]}
        assert evaluate_logic(logic, {}) is None

    def test_empty_array_returns_initial(self):
        logic = {"reduce": [[], _var("current"), 7]}
        assert evaluate_logic(logic, {}) == 7

    def test_undefined_result_is_none(self):
        logic = {"reduce": [[1], {"+": [_var("accumulator"), 1]}]}
        assert evaluate_logic(logic, {}) is None

    def test_string_doubling_is_refused(self):
        # cat of the accumulator with itself: 30 steps would be a gigabyte.
        body = {"cat": [_var("accumulator"), _var("accumulator")]}
        logic = {"reduce": [list(range(40)), body, "ab"]}
        with pytest.raises(TransitionEvaluationError, match="characters"):
            evaluate_logic(logic, {})
        assert MAX_JSONLOGIC_RESULT_CHARS > 0


class TestAllSomeNone:
    def test_none_over_unset_is_true_documented(self):
        # An unset array is "no element matches": gate with requires_context_keys.
        assert evaluate_logic({"none": [{"var": "gone"}, True]}, {}) is True


class TestMerge:
    def test_nothing_is_empty(self):
        assert evaluate_logic({"merge": []}, {}) == []


class TestBounds:
    def test_nested_map_is_refused_not_hung(self):
        # 1000 x 1000 lambda invocations if it were allowed to run. The inner
        # array is a literal: a body sees its element only, never the context.
        logic = {"map": [{"var": "xs"}, {"map": [[1] * 1000, _var()]}]}
        start = time.monotonic()
        with pytest.raises(TransitionEvaluationError, match="operations"):
            evaluate_logic(logic, {"xs": list(range(1000))})
        assert time.monotonic() - start < 5

    def test_nested_filter_and_reduce_are_refused(self):
        xs = [1] * 900
        logic = {
            "reduce": [
                xs,
                {"+": [_var("accumulator"), {"reduce": [xs, 1, 0]}]},
                0,
            ]
        }
        with pytest.raises(TransitionEvaluationError, match="operations"):
            evaluate_logic(logic, {})

    def test_count_is_reset_after_a_refusal(self):
        logic = {"map": [[1] * 1000, {"map": [[1] * 1000, _var()]}]}
        with pytest.raises(TransitionEvaluationError):
            evaluate_logic(logic, {})
        assert evaluate_logic({"==": [1, 1]}, {}) is True

    def test_refusal_in_a_condition_blocks_the_transition(self):
        logic = {"map": [[1] * 1000, {"map": [[1] * 1000, _var()]}]}
        condition = TransitionCondition(description="c", logic=logic)
        result = TransitionEvaluator().evaluate_transitions(
            _a2_state(
                [
                    Transition(
                        target_state="next", description="go", conditions=[condition]
                    )
                ]
            ),
            FSMContext(),
            None,
        )
        assert result.result_type == TransitionEvaluationResult.BLOCKED


class TestPurity:
    def test_deterministic(self):
        logic = {
            "map": [
                {"filter": [{"var": "xs"}, {">": [_var(), 1]}]},
                {"+": [_var(), 1]},
            ]
        }
        data = {"xs": [1, 2, 3, 4]}
        first = evaluate_logic(logic, data)
        assert all(evaluate_logic(logic, data) == first for _ in range(5))
        assert first == [3.0, 4.0, 5.0]

    def test_input_is_not_mutated(self):
        data = {"xs": [{"a": 1}, {"a": 2}]}
        before = repr(data)
        evaluate_logic({"map": [{"var": "xs"}, _var("a")]}, data)
        evaluate_logic({"filter": [{"var": "xs"}, _var("a")]}, data)
        assert repr(data) == before

    def test_wrong_argument_count_raises(self):
        for operator in ("map", "filter", "all", "some", "none"):
            for args in ([], [[1]], [[1], True, True]):
                with pytest.raises(TransitionEvaluationError, match=operator):
                    evaluate_logic({operator: args}, {})
        for args in ([], [[1]], [[1], True, 0, 0]):
            with pytest.raises(TransitionEvaluationError, match="reduce"):
                evaluate_logic({"reduce": args}, {})

    def test_none_never_passes_on_a_malformed_call(self):
        # `none` with a missing body must not read as the vacuous True.
        with pytest.raises(TransitionEvaluationError):
            evaluate_logic({"none": [[]]}, {})


def _fsm(logic: dict[str, Any], *, extracted: bool = True) -> dict[str, Any]:
    start: dict[str, Any] = {
        "id": "start",
        "description": "Start",
        "conversation": {
            "purpose": "Begin",
            "response_instructions": "Say hi",
        },
        "transitions": [
            {
                "target_state": "done",
                "description": "finish",
                "conditions": [{"description": "gate", "logic": logic}],
            }
        ],
    }
    if extracted:
        start["conversation"]["required_context_keys"] = ["items"]
    return {
        "name": "ArrayOps",
        "description": "array operator probe",
        "initial_state": "start",
        "states": {
            "start": start,
            "done": {
                "id": "done",
                "description": "Done",
                "conversation": {
                    "purpose": "End",
                    "response_instructions": "Bye",
                },
            },
        },
    }


_LAMBDA_LOGIC = {"all": [{"var": "items"}, {">": [{"var": "price"}, {"var": "limit"}]}]}


class TestLambdaScope:
    def test_empty_and_dotted_names_in_a_body_are_not_unresolvable(self):
        logic = {"map": [{"var": "items"}, {"var": ""}]}
        assert logic_has_unresolvable_reads(logic) is False
        logic = {"filter": [{"var": "items"}, {"var": {"cat": ["a", "b"]}}]}
        assert logic_has_unresolvable_reads(logic) is False


class TestLoadTimeWalk:
    def test_unknown_operator_in_a_body_is_refused(self):
        logic = {"map": [{"var": "items"}, {"bogus": 1}]}
        with pytest.raises(ValueError, match="bogus"):
            TransitionCondition(description="x", logic=logic)

    def test_unknown_operator_deep_in_a_body_is_refused(self):
        logic = {"all": [{"var": "items"}, {"and": [True, {"eval": ["1"]}]}]}
        with pytest.raises(ValueError):
            TransitionCondition(description="x", logic=logic)

    def test_empty_dict_and_two_keys_in_a_body_are_refused(self):
        for body in ({}, {"var": "a", "!!": 1}):
            with pytest.raises(ValueError):
                TransitionCondition(
                    description="x", logic={"some": [{"var": "items"}, body]}
                )

    def test_depth_in_a_body_is_refused(self):
        body: Any = _var()
        for _ in range(MAX_JSONLOGIC_DEPTH + 1):
            body = {"!!": body}
        with pytest.raises(ValueError, match="depth"):
            TransitionCondition(
                description="x", logic={"map": [{"var": "items"}, body]}
            )

    def test_bad_body_fails_the_loader_and_the_validator(self):
        from pydantic import ValidationError

        data = _fsm({"map": [{"var": "items"}, {"bogus": 1}]})
        with pytest.raises(ValidationError):
            FSMDefinition(**data)
        assert FSMValidator(data).validate().is_valid is False
