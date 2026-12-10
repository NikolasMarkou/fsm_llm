"""JsonLogic array operators (`map filter reduce all some none merge`) and the
work bound of `evaluate_logic` (plan 31d45e86, step 2).

Semantics are those of json-logic-js: a lambda body sees only its element (for
`reduce`, `{current, accumulator}`), never the context. The evaluator stays pure
and bounded: a pathological expression is refused, never hung.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from fsm_llm.constants import (
    ALLOWED_JSONLOGIC_OPERATIONS,
    JSONLOGIC_LAMBDA_ARGUMENT_INDEX,
    JSONLOGIC_LAMBDA_OPERATIONS,
    MAX_JSONLOGIC_DEPTH,
    MAX_JSONLOGIC_ITERATIONS,
    MAX_JSONLOGIC_RESULT_CHARS,
    MAX_JSONLOGIC_RESULT_ITEMS,
)
from fsm_llm.core.definitions import (
    FSMContext,
    FSMDefinition,
    Transition,
    TransitionCondition,
    TransitionEvaluationError,
    TransitionEvaluationResult,
    logic_has_unresolvable_reads,
    logic_referenced_keys,
)
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify import flow as flow_analysis
from tests.test_fsm_llm.support import _a2_state

_ARRAY_OPERATORS = {"map", "filter", "reduce", "all", "some", "none", "merge"}


def _var(name: str = "") -> dict[str, Any]:
    return {"var": name}


class TestOperatorSet:
    def test_new_operators_are_allowed(self):
        assert _ARRAY_OPERATORS <= ALLOWED_JSONLOGIC_OPERATIONS

    def test_lambda_operators_are_the_constant(self):
        assert JSONLOGIC_LAMBDA_OPERATIONS == _ARRAY_OPERATORS - {"merge"}
        assert JSONLOGIC_LAMBDA_ARGUMENT_INDEX == 1


class TestMap:
    def test_maps_each_element(self):
        logic = {"map": [{"var": "xs"}, {"*": [_var(), 2]}]}
        assert evaluate_logic(logic, {"xs": [1, 2, 3]}) == [2.0, 4.0, 6.0]

    def test_field_of_each_element(self):
        logic = {"map": [{"var": "rows"}, _var("name")]}
        data = {"rows": [{"name": "a"}, {"name": "b"}]}
        assert evaluate_logic(logic, data) == ["a", "b"]

    def test_falsy_elements_are_the_scope(self):
        # 0, "" and [] must reach the body as themselves, not as {}.
        logic = {"map": [[0, "", [], None, False], {"!!": _var()}]}
        assert evaluate_logic(logic, {}) == [False] * 5
        logic = {"map": [[0, "", []], _var()]}
        assert evaluate_logic(logic, {}) == [0, "", []]

    def test_non_array_is_empty(self):
        assert evaluate_logic({"map": [{"var": "x"}, _var()]}, {"x": "abc"}) == []
        assert evaluate_logic({"map": [{"var": "x"}, _var()]}, {"x": {"a": 1}}) == []
        assert evaluate_logic({"map": [{"var": "gone"}, _var()]}, {}) == []

    def test_undefined_never_leaks(self):
        logic = {"map": [[{"a": None}], {"+": [_var("a"), 1]}]}
        assert evaluate_logic(logic, {}) == [None]

    def test_body_does_not_see_the_context(self):
        logic = {"map": [{"var": "xs"}, {"var": "outer"}]}
        assert evaluate_logic(logic, {"xs": [1, 2], "outer": "secret"}) == [None, None]


class TestFilter:
    def test_keeps_truthy(self):
        logic = {"filter": [{"var": "xs"}, {">": [_var(), 1]}]}
        assert evaluate_logic(logic, {"xs": [0, 1, 2, 3]}) == [2, 3]

    def test_non_array_is_empty(self):
        assert evaluate_logic({"filter": [{"var": "x"}, True]}, {"x": 5}) == []

    def test_empty(self):
        assert evaluate_logic({"filter": [[], True]}, {}) == []


class TestReduce:
    def test_sum_with_initial(self):
        logic = {
            "reduce": [
                {"var": "xs"},
                {"+": [_var("current"), _var("accumulator")]},
                10,
            ]
        }
        assert evaluate_logic(logic, {"xs": [1, 2, 3]}) == 16

    def test_initial_defaults_to_null(self):
        logic = {"reduce": [[1, 2], _var("accumulator")]}
        assert evaluate_logic(logic, {}) is None

    def test_initial_is_outer_scope(self):
        logic = {"reduce": [[1], _var("accumulator"), {"var": "seed"}]}
        assert evaluate_logic(logic, {"seed": "s"}) == "s"

    def test_empty_array_returns_initial(self):
        logic = {"reduce": [[], _var("current"), 7]}
        assert evaluate_logic(logic, {}) == 7

    def test_non_array_returns_initial(self):
        logic = {"reduce": [{"var": "x"}, _var("current"), 7]}
        assert evaluate_logic(logic, {"x": "abc"}) == 7

    def test_accumulates_a_list_through_merge(self):
        logic = {
            "reduce": [
                [1, 2, 3],
                {"merge": [_var("accumulator"), {"*": [_var("current"), 10]}]},
                [],
            ]
        }
        assert evaluate_logic(logic, {}) == [10.0, 20.0, 30.0]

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
    def test_truth_table(self, subtests):
        for operator, xs, expected in [
            ("all", [2, 3], True),
            ("all", [2, 0], False),
            ("all", [], False),  # json-logic-js: an empty array is not "all"
            ("some", [0, 3], True),
            ("some", [0, 0], False),
            ("some", [], False),
            ("none", [0, 0], True),
            ("none", [0, 3], False),
            ("none", [], True),
        ]:
            with subtests.test(operator=operator, xs=xs, expected=expected):
                logic = {operator: [{"var": "xs"}, {">": [_var(), 1]}]}
                assert evaluate_logic(logic, {"xs": xs}) is expected

    def test_non_array(self, subtests):
        for operator, expected in [("all", False), ("some", False), ("none", True)]:
            with subtests.test(operator=operator, expected=expected):
                logic = {operator: [{"var": "x"}, True]}
                assert evaluate_logic(logic, {"x": "abc"}) is expected
                assert evaluate_logic(logic, {}) is expected

    def test_none_over_unset_is_true_documented(self):
        # An unset array is "no element matches": gate with requires_context_keys.
        assert evaluate_logic({"none": [{"var": "gone"}, True]}, {}) is True


class TestMerge:
    def test_flattens_one_level(self):
        assert evaluate_logic({"merge": [[1, 2], 3, [[4]]]}, {}) == [1, 2, 3, [4]]

    def test_nothing_is_empty(self):
        assert evaluate_logic({"merge": []}, {}) == []

    def test_non_arrays_wrapped(self):
        data = {"a": "x", "b": {"k": 1}}
        assert evaluate_logic({"merge": [{"var": "a"}, {"var": "b"}, None]}, data) == [
            "x",
            {"k": 1},
            None,
        ]

    def test_one_argument(self):
        assert evaluate_logic({"merge": [[1, 2]]}, {}) == [1, 2]
        assert evaluate_logic({"merge": {"var": "xs"}}, {"xs": [1]}) == [1]

    def test_result_cap(self):
        big = list(range(MAX_JSONLOGIC_RESULT_ITEMS))
        assert len(evaluate_logic({"merge": [big]}, {})) == MAX_JSONLOGIC_RESULT_ITEMS
        with pytest.raises(TransitionEvaluationError, match="items"):
            evaluate_logic({"merge": [big, 1]}, {})


class TestBounds:
    def test_constants(self):
        assert MAX_JSONLOGIC_ITERATIONS == 10_000
        assert MAX_JSONLOGIC_RESULT_ITEMS == 1_000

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

    def test_cheap_expression_is_unaffected(self):
        logic = {"all": [{"var": "xs"}, {">": [_var(), 0]}]}
        assert evaluate_logic(logic, {"xs": list(range(1, 2000))}) is True

    def test_map_result_cap(self):
        logic = {"map": [{"var": "xs"}, _var()]}
        with pytest.raises(TransitionEvaluationError, match="items"):
            evaluate_logic(logic, {"xs": list(range(MAX_JSONLOGIC_RESULT_ITEMS + 1))})

    def test_filter_result_cap(self):
        logic = {"filter": [{"var": "xs"}, True]}
        with pytest.raises(TransitionEvaluationError, match="items"):
            evaluate_logic(logic, {"xs": list(range(MAX_JSONLOGIC_RESULT_ITEMS + 1))})

    def test_count_is_per_top_level_call(self):
        logic = {"map": [{"var": "xs"}, _var()]}
        data = {"xs": list(range(900))}
        for _ in range(30):  # 30 x ~1800 units would pass 10k on a shared count
            assert len(evaluate_logic(logic, data)) == 900

    def test_count_is_reset_after_a_refusal(self):
        logic = {"map": [[1] * 1000, {"map": [[1] * 1000, _var()]}]}
        with pytest.raises(TransitionEvaluationError):
            evaluate_logic(logic, {})
        assert evaluate_logic({"==": [1, 1]}, {}) is True

    def test_count_is_per_thread(self):
        logic = {"map": [{"var": "xs"}, _var()]}
        data = {"xs": list(range(800))}
        errors: list[BaseException] = []

        def work() -> None:
            try:
                for _ in range(20):
                    assert len(evaluate_logic(logic, data)) == 800
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []

    def test_depth_bound_applies_inside_a_body(self):
        body: Any = _var()
        for _ in range(MAX_JSONLOGIC_DEPTH + 1):
            body = {"!!": body}
        with pytest.raises(TransitionEvaluationError, match="depth"):
            evaluate_logic({"map": [[1], body]}, {})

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

    def test_dotted_var_inside_body(self):
        logic = {"map": [{"var": "rows"}, {"var": "user.name"}]}
        data = {"rows": [{"user": {"name": "a"}}, {"user": {"name": "b"}}]}
        assert evaluate_logic(logic, data) == ["a", "b"]

    def test_dotted_var_into_array_element(self):
        logic = {"map": [{"var": "rows"}, {"var": "0"}]}
        assert evaluate_logic(logic, {"rows": [[7, 8], [9]]}) == [7, 9]

    def test_has_context_in_a_body_with_a_scalar_element(self):
        logic = {"map": [[1, 2], {"has_context": "x"}]}
        assert evaluate_logic(logic, {"x": 1}) == [False, False]


def _fsm(logic: dict[str, Any], *, extracted: bool = True) -> dict[str, Any]:
    start: dict[str, Any] = {
        "id": "start",
        "description": "Start",
        "purpose": "Begin",
        "response_instructions": "Say hi",
        "transitions": [
            {
                "target_state": "done",
                "description": "finish",
                "conditions": [{"description": "gate", "logic": logic}],
            }
        ],
    }
    if extracted:
        start["required_context_keys"] = ["items"]
    return {
        "name": "ArrayOps",
        "description": "array operator probe",
        "initial_state": "start",
        "states": {
            "start": start,
            "done": {
                "id": "done",
                "description": "Done",
                "purpose": "End",
                "response_instructions": "Bye",
            },
        },
    }


_LAMBDA_LOGIC = {"all": [{"var": "items"}, {">": [{"var": "price"}, {"var": "limit"}]}]}


class TestLambdaScope:
    def test_lambda_var_is_not_a_context_read(self):
        assert logic_referenced_keys(_LAMBDA_LOGIC) == {"items"}

    def test_every_lambda_operator_scopes_its_body(self, subtests):
        for operator in sorted(JSONLOGIC_LAMBDA_OPERATIONS):
            with subtests.test(operator=operator):
                logic = {operator: [{"var": "items"}, {"var": "inside"}]}
                assert logic_referenced_keys(logic) == {"items"}

    def test_reduce_initial_is_outer_scope(self):
        logic = {"reduce": [{"var": "items"}, {"var": "accumulator"}, {"var": "seed"}]}
        assert logic_referenced_keys(logic) == {"items", "seed"}

    def test_empty_and_dotted_names_in_a_body_are_not_unresolvable(self):
        logic = {"map": [{"var": "items"}, {"var": ""}]}
        assert logic_has_unresolvable_reads(logic) is False
        logic = {"filter": [{"var": "items"}, {"var": {"cat": ["a", "b"]}}]}
        assert logic_has_unresolvable_reads(logic) is False

    def test_unresolvable_read_in_the_array_argument_still_counts(self):
        logic = {"map": [{"var": ""}, {"var": "x"}]}
        assert logic_has_unresolvable_reads(logic) is True

    def test_scope_is_sticky_through_nested_operators(self):
        logic = {
            "some": [
                {"var": "items"},
                {"and": [{"var": "a"}, {"all": [{"var": "tags"}, {"var": "t"}]}]},
            ]
        }
        # `tags` is the array argument of an inner `all` in the body: element scope.
        assert logic_referenced_keys(logic) == {"items"}

    def test_outer_read_next_to_a_lambda_still_counts(self):
        logic = {"and": [{"var": "flag"}, _LAMBDA_LOGIC]}
        assert logic_referenced_keys(logic) == {"flag", "items"}

    def test_g3_flow_does_not_flag_lambda_reads(self):
        definition = FSMDefinition(**_fsm(_LAMBDA_LOGIC))
        findings = flow_analysis.analyze_data_flow(definition, inputs=["items"])
        assert [f for f in findings if f.code.endswith("-read")] == []

    def test_g3_flow_still_flags_the_array_argument(self):
        definition = FSMDefinition(**_fsm(_LAMBDA_LOGIC, extracted=False))
        findings = flow_analysis.analyze_data_flow(definition)
        assert [(f.code, f.message) for f in findings if f.code == "undeclared-read"]
        assert all("'price'" not in f.message for f in findings)
        assert all("'limit'" not in f.message for f in findings)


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

    def test_valid_array_logic_loads_and_validates(self):
        data = _fsm(_LAMBDA_LOGIC)
        assert FSMDefinition(**data)
        assert FSMValidator(data).validate().is_valid is True

    def test_bad_body_fails_the_loader_and_the_validator(self):
        from pydantic import ValidationError

        data = _fsm({"map": [{"var": "items"}, {"bogus": 1}]})
        with pytest.raises(ValidationError):
            FSMDefinition(**data)
        assert FSMValidator(data).validate().is_valid is False

    def test_walk_matches_runtime_for_the_new_operators(self, subtests):
        """Mirror of test_b9_walk_visits_exactly_what_evaluate_logic_evaluates for
        the new names, with the argument at each position probed on its own."""
        for operator in sorted(_ARRAY_OPERATORS):
            with subtests.test(operator=operator):
                for position in (0, 1):
                    args: list[Any] = [[1], True]
                    args[position] = {"bogus": 1}
                    logic = {operator: args}
                    try:
                        evaluate_logic(logic, {})
                        runtime = False
                    except TransitionEvaluationError as exc:
                        runtime = "'bogus'" in str(exc)
                    try:
                        TransitionCondition(description="x", logic=logic)
                        load_rejects = False
                    except ValueError:
                        load_rejects = True
                    assert load_rejects == runtime, (operator, position)
