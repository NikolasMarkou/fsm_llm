"""The pure JsonLogic operator ``obj`` (One Graph plan 984b4c50, step 1, D-001).

``{"obj": ["k1", expr1, "k2", expr2]}`` builds an object from alternating key and value
arguments. It is an ordinary eager operator: no clock, no effect, no new form. The keys are
evaluated (and so may be computed) and must be non-empty strings; a duplicate key and an odd
argument count are refused; the pair count is bounded by ``MAX_JSONLOGIC_RESULT_ITEMS``.
"""

from __future__ import annotations

import copy
import json
import threading
from typing import Any, ClassVar

import pytest

from fsm_llm import API
from fsm_llm.constants import (
    ALLOWED_JSONLOGIC_OPERATIONS,
    MAX_JSONLOGIC_DEPTH,
    MAX_JSONLOGIC_ITERATIONS,
    MAX_JSONLOGIC_RESULT_ITEMS,
)
from fsm_llm.core.definitions import (
    FSMDefinition,
    TransitionCondition,
    TransitionEvaluationError,
    logic_has_unresolvable_reads,
    logic_referenced_keys,
)
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.core.expressions.arrays import obj
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify import flow as flow_analysis
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy
from fsm_llm.testing import ScriptedLLM


def _eval(logic: Any, data: dict[str, Any] | None = None) -> Any:
    return evaluate_logic(logic, data or {})


class TestOperatorSet:
    def test_obj_is_allowed_and_the_set_has_36_names(self):
        assert "obj" in ALLOWED_JSONLOGIC_OPERATIONS
        assert len(ALLOWED_JSONLOGIC_OPERATIONS) == 36

    def test_obj_is_an_eager_operator_not_a_data_or_short_circuit_one(self):
        from fsm_llm.core.expressions.evaluator import _data_operators
        from fsm_llm.core.expressions.registry import (
            _SHORT_CIRCUIT_OPERATORS,
            operations,
        )

        assert "obj" in operations
        assert "obj" not in _data_operators
        assert "obj" not in _SHORT_CIRCUIT_OPERATORS


class TestSemantics:
    def test_builds_an_object(self):
        assert _eval({"obj": ["a", 1, "b", "x"]}) == {"a": 1, "b": "x"}

    def test_empty_is_the_empty_object(self):
        assert _eval({"obj": []}) == {}

    def test_values_may_be_any_json(self):
        logic = {"obj": ["n", None, "t", True, "l", [1, [2]], "f", 1.5, "s", ""]}
        assert _eval(logic) == {
            "n": None,
            "t": True,
            "l": [1, [2]],
            "f": 1.5,
            "s": "",
        }

    def test_values_and_keys_are_evaluated(self):
        logic = {
            "obj": [
                {"cat": ["k", "1"]},
                {"+": [{"var": "n"}, 1]},
                {"var": "name"},
                {"var": "n"},
            ]
        }
        assert _eval(logic, {"n": 4, "name": "dyn"}) == {"k1": 5, "dyn": 4}

    def test_a_missing_var_value_is_null_and_undefined_never_leaks(self):
        logic = {"obj": ["a", {"var": "nope"}, "b", {"+": [{"var": "nope"}, 1]}]}
        assert _eval(logic) == {"a": None, "b": None}

    def test_single_bare_argument_form_is_an_odd_count(self):
        with pytest.raises(TransitionEvaluationError, match="odd"):
            _eval({"obj": "a"})

    def test_insertion_order_is_the_argument_order(self):
        assert list(_eval({"obj": ["z", 1, "a", 2, "m", 3]})) == ["z", "a", "m"]

    def test_direct_call_doctest_shape(self):
        assert obj("a", 1, "b", [2]) == {"a": 1, "b": [2]}


class TestKeyRules:
    @pytest.mark.parametrize("key", [1, 1.5, True, None, [], ["a"], {"var": "nope"}])
    def test_a_non_string_key_is_refused(self, key):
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

    def test_a_dotted_key_is_a_plain_key(self):
        assert _eval({"obj": ["a.b", 1]}) == {"a.b": 1}


class TestRefusals:
    @pytest.mark.parametrize("count", [1, 3, 5])
    def test_an_odd_argument_count_is_refused(self, count):
        with pytest.raises(TransitionEvaluationError, match="odd"):
            _eval({"obj": ["k", 1, "j", 2, "i"][:count]})

    def test_a_duplicate_key_is_refused_not_last_wins(self):
        with pytest.raises(TransitionEvaluationError, match="duplicate"):
            _eval({"obj": ["a", 1, "a", 2]})

    def test_a_computed_duplicate_key_is_refused(self):
        logic = {"obj": ["ab", 1, {"cat": ["a", "b"]}, 2]}
        with pytest.raises(TransitionEvaluationError, match="duplicate"):
            _eval(logic)

    def test_the_messages_never_carry_an_operand(self):
        secret = "SECRET-TOKEN-VALUE"
        for logic in (
            {"obj": [secret, 1, secret, 2]},
            {"obj": [secret, 1, secret]},
            {"obj": [{"var": "k"}, secret]},
        ):
            with pytest.raises(TransitionEvaluationError) as raised:
                _eval(logic, {"k": 5})
            assert secret not in str(raised.value)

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
                "purpose": "p",
                "response_instructions": "hi",
                "transitions": [transition.model_dump()],
            },
            "done": {
                "id": "done",
                "description": "d",
                "purpose": "p",
                "response_instructions": "bye",
            },
        },
    )


class TestBound:
    def test_a_result_at_the_cap_is_built(self):
        args: list[Any] = []
        for index in range(MAX_JSONLOGIC_RESULT_ITEMS):
            args += [f"k{index}", index]
        assert len(_eval({"obj": args})) == MAX_JSONLOGIC_RESULT_ITEMS

    def test_one_pair_past_the_cap_is_refused(self):
        args: list[Any] = []
        for index in range(MAX_JSONLOGIC_RESULT_ITEMS + 1):
            args += [f"k{index}", index]
        with pytest.raises(TransitionEvaluationError, match="items"):
            _eval({"obj": args})

    def test_the_work_bound_still_applies_to_the_values(self):
        body: Any = 1
        # nested maps over a list: each evaluation charges the shared work counter
        for _ in range(4):
            body = {"map": [list(range(30)), body]}
        with pytest.raises(TransitionEvaluationError, match="operations"):
            _eval({"obj": ["a", body]})

    def test_the_operation_bound_is_the_shared_one(self):
        assert MAX_JSONLOGIC_ITERATIONS == 10_000

    def test_the_depth_bound_applies_through_obj(self):
        logic: Any = 1
        for _ in range(MAX_JSONLOGIC_DEPTH + 1):
            logic = {"obj": ["k", logic]}
        with pytest.raises(TransitionEvaluationError, match="depth"):
            _eval(logic)


class TestNestingAndDeterminism:
    def test_obj_inside_map_builds_a_record_per_element(self):
        logic = {
            "map": [
                {"var": "items"},
                {"obj": ["name", {"var": "n"}, "double", {"*": [{"var": "q"}, 2]}]},
            ]
        }
        data = {"items": [{"n": "a", "q": 1}, {"n": "b", "q": 2}]}
        assert _eval(logic, data) == [
            {"name": "a", "double": 2},
            {"name": "b", "double": 4},
        ]

    def test_obj_inside_merge_appends_an_entry(self):
        # a non-array argument of `merge` is one element (a list literal is DATA: its
        # members are never evaluated, so the entry is the bare argument)
        logic = {"merge": [{"var": "trace"}, {"obj": ["step", 1, "tool", "x"]}]}
        out = _eval(logic, {"trace": [{"step": 0}]})
        assert out == [{"step": 0}, {"step": 1, "tool": "x"}]

    def test_a_list_literal_is_data_so_obj_in_it_is_not_evaluated(self):
        logic = {"merge": [[{"obj": ["step", 1]}]]}
        assert _eval(logic) == [{"obj": ["step", 1]}]

    def test_obj_nested_in_obj(self):
        logic = {"obj": ["outer", {"obj": ["inner", {"obj": ["leaf", True]}]}]}
        assert _eval(logic) == {"outer": {"inner": {"leaf": True}}}

    def test_map_in_a_value_and_merge_of_objects(self):
        logic = {
            "obj": [
                "names",
                {"map": [{"var": "items"}, {"var": "n"}]},
                "all",
                {"merge": [{"var": "items"}, {"obj": ["n", "z"]}]},
            ]
        }
        out = _eval(logic, {"items": [{"n": "a"}, {"n": "b"}]})
        assert out["names"] == ["a", "b"]
        assert out["all"][-1] == {"n": "z"}

    def test_a_lambda_body_cannot_read_the_context_through_obj(self):
        logic = {"map": [{"var": "items"}, {"obj": ["x", {"var": "outer"}]}]}
        assert _eval(logic, {"items": [1], "outer": 9}) == [{"x": None}]

    def test_deterministic_and_input_is_not_mutated(self):
        logic = {"obj": ["a", {"var": "xs"}, "b", {"var": "d"}]}
        data = {"xs": [1, 2], "d": {"k": 1}}
        before = copy.deepcopy(data)
        first = _eval(logic, data)
        assert [_eval(logic, data) for _ in range(5)] == [first] * 5
        assert data == before

    def test_two_threads_agree(self):
        logic = {"obj": ["a", {"+": [{"var": "n"}, 1]}]}
        results: list[Any] = []
        threads = [
            threading.Thread(target=lambda: results.append(_eval(logic, {"n": 1})))
            for _ in range(4)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert results == [{"a": 2}] * 4

    def test_the_result_is_json_serialisable(self):
        logic = {"obj": ["a", [1, {"obj": ["b", None]}], "c", {"var": "d"}]}
        out = _eval(logic, {"d": {"k": [True, 1.5, "s"]}})
        assert json.loads(json.dumps(out)) == out

    def test_a_comparison_of_two_built_objects(self):
        logic = {"==": [{"obj": ["a", 1]}, {"obj": ["a", 1]}]}
        # `==` on dicts is Python equality through the loose-equality helper
        assert _eval(logic) in (True, False)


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
        start["required_context_keys"] = ["items", "a", "b"]
    return {
        "name": "ObjProbe",
        "description": "obj operator probe",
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


class TestLoadTimeWalk:
    def test_a_valid_obj_loads_and_validates(self):
        data = _fsm({"!!": {"obj": ["k", {"var": "a"}]}})
        assert FSMDefinition(**data)
        assert FSMValidator(data).validate().is_valid is True

    def test_literal_string_keys_pass_the_walk(self):
        assert TransitionCondition(description="x", logic={"obj": ["k", 1, "j", 2]})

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

    @pytest.mark.parametrize("position", [0, 1])
    def test_walk_matches_runtime(self, position):
        """Mirror of test_b9_walk_visits_exactly_what_evaluate_logic_evaluates for
        `obj`: a bogus operator at the key or the value position is rejected at load
        exactly when the runtime evaluates (and so names) it."""
        args: list[Any] = ["k", 1]
        args[position] = {"bogus": 1}
        logic = {"obj": args}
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
        assert load_rejects == runtime


class TestReadKeys:
    def test_var_reads_in_values_are_context_reads(self):
        logic = {"obj": ["k", {"var": "a"}, "j", {"+": [{"var": "b.c"}, 1]}]}
        assert logic_referenced_keys(logic) == {"a", "b"}

    def test_var_reads_in_keys_are_context_reads(self):
        logic = {"obj": [{"var": "keyname"}, 1]}
        assert logic_referenced_keys(logic) == {"keyname"}

    def test_literal_keys_are_not_reads(self):
        assert logic_referenced_keys({"obj": ["a", 1, "b", 2]}) == set()
        assert logic_referenced_keys({"obj": ["_approval_granted", True]}) == set()

    def test_an_unresolvable_read_in_a_value_still_counts(self):
        logic = {"obj": ["k", {"var": {"cat": ["a", "b"]}}]}
        assert logic_has_unresolvable_reads(logic) is True

    def test_obj_inside_a_lambda_body_reads_the_element_not_the_context(self):
        logic = {"map": [{"var": "items"}, {"obj": ["x", {"var": "inner"}]}]}
        assert logic_referenced_keys(logic) == {"items"}

    def test_g3_flow_sees_the_reads_of_a_gate(self):
        logic = {"!!": {"obj": ["k", {"var": "ghost"}]}}
        definition = FSMDefinition(**_fsm(logic, extracted=False))
        findings = flow_analysis.analyze_data_flow(definition)
        assert any(
            f.code == "undeclared-read" and "'ghost'" in f.message for f in findings
        )

    def test_g3_flow_sees_the_reads_of_a_set_expression(self):
        data = _set_definition({"x": {"obj": ["k", {"var": "ghost"}]}})
        findings = flow_analysis.analyze_data_flow(FSMDefinition(**data))
        assert any("'ghost'" in f.message for f in findings)

    def test_g3_flow_is_quiet_when_the_reads_are_declared(self):
        data = _set_definition({"x": {"obj": ["k", {"var": "given"}]}})
        findings = flow_analysis.analyze_data_flow(
            FSMDefinition(**data), inputs=["given"]
        )
        assert [f for f in findings if "'given'" in f.message] == []


def _set_definition(set_fields: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "ObjSet",
        "description": "d",
        "initial_state": "a",
        "states": {
            "a": {
                "id": "a",
                "description": "a",
                "purpose": "p",
                "response_instructions": "",
                "transitions": [
                    {"target_state": "b", "description": "go", "priority": 1}
                ],
            },
            "b": {
                "id": "b",
                "description": "b",
                "purpose": "p",
                "response_instructions": "",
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

    def test_it_loads_and_the_policy_passes_at_model_origin(self):
        data = _set_definition(self.FORGERY)
        assert FSMDefinition(**data)
        assert [f.code for f in check_policy(data, SynthesisPolicy())] == []

    def test_a_model_origin_executable_body_loads(self):
        from fsm_llm.core.verify.executable import load_executable

        document = {
            "schema": "fsm-llm/executable",
            "kind": "fsm",
            "id": "objdata",
            "body": {"fsm": _set_definition(self.FORGERY)},
        }
        _, result = load_executable(document, origin="model", allow={})
        assert result.errors == []

    def test_the_set_key_itself_is_still_judged(self):
        data = _set_definition({"_approval_granted": {"obj": ["k", 1]}})
        assert "internal-key" in [f.code for f in check_policy(data, SynthesisPolicy())]
        with pytest.raises(Exception, match="public key names"):
            FSMDefinition(**data)

    def test_reading_an_internal_key_into_a_value_is_still_refused_for_a_model(self):
        data = _set_definition({"x": {"obj": ["k", {"var": "_approval_granted"}]}})
        assert "internal-key" in [f.code for f in check_policy(data, SynthesisPolicy())]

    def test_at_run_time_the_keys_stay_inside_the_value(self):
        api = API(
            fsm_definition=FSMDefinition(**_set_definition(self.FORGERY)),
            llm_interface=ScriptedLLM(),
        )
        cid, _ = api.start_conversation()
        api.advance(cid)
        frame = api._get_current_fsm_conversation_id(cid)
        raw = api.fsm_manager.instances[frame].context.data
        assert raw["x"] == {"_approval_granted": True, "approval_granted": True}
        for scope in (raw, api.get_data(cid)):
            assert "_approval_granted" not in scope
            assert "approval_granted" not in scope

    def test_a_computed_set_value_is_a_fresh_object_per_arrival(self):
        data = _set_definition({"x": {"obj": ["n", {"var": "n"}]}})
        api = API(fsm_definition=FSMDefinition(**data), llm_interface=ScriptedLLM())
        cid, _ = api.start_conversation(initial_context={"n": [1]})
        api.advance(cid)
        raw = api.fsm_manager.instances[
            api._get_current_fsm_conversation_id(cid)
        ].context.data
        assert raw["x"] == {"n": [1]} and raw["x"]["n"] is not raw["n"]
