"""The pure JsonLogic operator ``obj`` (One Graph plan 984b4c50, step 1, D-001).

``{"obj": ["k1", expr1, "k2", expr2]}`` builds an object from alternating key and value
arguments. It is an ordinary eager operator: no clock, no effect, no new form. The keys are
evaluated (and so may be computed) and must be non-empty strings; a duplicate key and an odd
argument count are refused; the pair count is bounded by ``MAX_JSONLOGIC_RESULT_ITEMS``.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from fsm_llm.constants import (
    MAX_JSONLOGIC_DEPTH,
    MAX_JSONLOGIC_RESULT_ITEMS,
)
from fsm_llm.core.definitions import (
    FSMDefinition,
    TransitionCondition,
    TransitionEvaluationError,
)
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy


def _eval(logic: Any, data: dict[str, Any] | None = None) -> Any:
    return evaluate_logic(logic, data or {})


class TestSemantics:
    def test_empty_is_the_empty_object(self):
        assert _eval({"obj": []}) == {}

    def test_a_missing_var_value_is_null_and_undefined_never_leaks(self):
        logic = {"obj": ["a", {"var": "nope"}, "b", {"+": [{"var": "nope"}, 1]}]}
        assert _eval(logic) == {"a": None, "b": None}


class TestKeyRules:
    def test_a_non_string_key_is_refused(self, subtests):
        for key in [1, 1.5, True, None, [], ["a"], {"var": "nope"}]:
            with subtests.test(key=key):
                with pytest.raises(TransitionEvaluationError, match="non-empty string"):
                    _eval({"obj": [key, 1]})

    def test_a_non_string_computed_key_is_refused(self):
        with pytest.raises(TransitionEvaluationError, match="non-empty string"):
            _eval({"obj": [{"var": "n"}, 1]}, {"n": 3})

    def test_an_empty_key_is_refused(self):
        with pytest.raises(TransitionEvaluationError, match="non-empty string"):
            _eval({"obj": ["", 1]})

    def test_an_empty_computed_key_is_refused(self):
        with pytest.raises(TransitionEvaluationError, match="non-empty string"):
            _eval({"obj": [{"var": "k"}, 1]}, {"k": ""})


class TestRefusals:
    def test_an_odd_argument_count_is_refused(self, subtests):
        for count in [1, 3, 5]:
            with subtests.test(count=count):
                with pytest.raises(TransitionEvaluationError, match="odd"):
                    _eval({"obj": ["k", 1, "j", 2, "i"][:count]})

    def test_a_duplicate_key_is_refused_not_last_wins(self):
        with pytest.raises(TransitionEvaluationError, match="duplicate"):
            _eval({"obj": ["a", 1, "a", 2]})

    def test_a_computed_duplicate_key_is_refused(self):
        logic = {"obj": ["ab", 1, {"cat": ["a", "b"]}, 2]}
        with pytest.raises(TransitionEvaluationError, match="duplicate"):
            _eval(logic)

    def test_an_error_inside_a_value_propagates(self):
        with pytest.raises(TransitionEvaluationError):
            _eval({"obj": ["a", {"/": [1, 0]}]})

    def test_a_refusal_in_a_condition_blocks_the_transition(self):
        from fsm_llm.core.definitions import FSMContext, Transition
        from fsm_llm.core.transition_evaluator import TransitionEvaluator

        transition = Transition(
            target_state="done",
            description="go",
            conditions=[
                TransitionCondition(
                    description="malformed",
                    logic={"==": [{"obj": ["a", 1, "a", 2]}, {"obj": ["a", 2]}]},
                )
            ],
        )
        state = _single_state_definition(transition).states["start"]
        result = TransitionEvaluator().evaluate_transitions(state, FSMContext())
        assert result.deterministic_transition is None


def _single_state_definition(transition: Any) -> FSMDefinition:
    return FSMDefinition(
        name="Obj",
        description="d",
        initial_state="start",
        states={
            "start": {
                "id": "start",
                "description": "s",
                "conversation": {
                    "purpose": "p",
                    "response_instructions": "hi",
                },
                "transitions": [transition.model_dump()],
            },
            "done": {
                "id": "done",
                "description": "d",
                "conversation": {
                    "purpose": "p",
                    "response_instructions": "bye",
                },
            },
        },
    )


class TestBound:
    def test_one_pair_past_the_cap_is_refused(self):
        args: list[Any] = []
        for index in range(MAX_JSONLOGIC_RESULT_ITEMS + 1):
            args += [f"k{index}", index]
        with pytest.raises(TransitionEvaluationError, match="items"):
            _eval({"obj": args})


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
        start["conversation"]["required_context_keys"] = ["items", "a", "b"]
    return {
        "name": "ObjProbe",
        "description": "obj operator probe",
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


class TestLoadTimeWalk:
    def test_a_bogus_operator_in_a_value_is_refused(self):
        with pytest.raises(ValueError, match="bogus"):
            TransitionCondition(description="x", logic={"obj": ["k", {"bogus": 1}]})

    def test_a_bogus_operator_in_a_key_position_is_refused(self):
        with pytest.raises(ValueError, match="bogus"):
            TransitionCondition(description="x", logic={"obj": [{"bogus": 1}, 1]})

    def test_an_empty_dict_and_two_keys_in_a_value_are_refused(self):
        for value in ({}, {"var": "a", "!!": 1}):
            with pytest.raises(ValueError):
                TransitionCondition(description="x", logic={"obj": ["k", value]})

    def test_depth_through_obj_is_refused_at_load(self):
        logic: Any = {"var": "a"}
        for _ in range(MAX_JSONLOGIC_DEPTH + 1):
            logic = {"obj": ["k", logic]}
        with pytest.raises(ValueError, match="depth"):
            TransitionCondition(description="x", logic=logic)


def _set_definition(set_fields: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "ObjSet",
        "description": "d",
        "initial_state": "a",
        "states": {
            "a": {
                "id": "a",
                "description": "a",
                "transitions": [
                    {"target_state": "b", "description": "go", "priority": 1}
                ],
            },
            "b": {
                "id": "b",
                "description": "b",
                "set": set_fields,
            },
        },
    }


class TestObjKeysAreDataNotContextWrites:
    """The keys of an object an expression builds are data. Only the `set` key becomes a
    context key, so the key judging of `set` (public names only, no grant) sees `x`, not
    the keys inside the object."""

    FORGERY: ClassVar[dict[str, Any]] = {
        "x": {"obj": ["_approval_granted", True, "approval_granted", True]}
    }

    def test_reading_an_internal_key_into_a_value_is_still_refused_for_a_model(self):
        data = _set_definition({"x": {"obj": ["k", {"var": "_approval_granted"}]}})
        assert "internal-key" in [f.code for f in check_policy(data, SynthesisPolicy())]
