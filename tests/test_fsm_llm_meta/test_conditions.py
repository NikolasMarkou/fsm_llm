"""The closed ``when`` grammar and the collected assembly errors of an FSM build reply (plan 276ef57a step 1).

Every row here fails on the parent commit: there is no ``conditions`` module, no ``when`` in the reply
shape, and ``_assemble_*`` logged a WARNING and dropped the item it could not add.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from fsm_llm.meta.builder import MetaBuilderAgent
from fsm_llm.meta.builder.conditions import ConditionError, compile_when
from fsm_llm.meta.builders import FSMArtifactBuilder
from fsm_llm.meta.builders.executables import Draft
from fsm_llm.meta.definitions import ArtifactType
from fsm_llm.meta.exceptions import BuilderError
from tests.test_fsm_llm_meta.conftest import (
    agent_reply,
    assemble_reply,
    workflow_reply,
)

# ---------------------------------------------------------------------------
# compile_when
# ---------------------------------------------------------------------------

_EXACT = [
    (
        {"key": "size", "op": "==", "value": "large"},
        {"==": [{"var": "size"}, "large"]},
    ),
    (
        {"key": "size", "op": "!=", "value": "large"},
        {"!=": [{"var": "size"}, "large"]},
    ),
    ({"key": "age", "op": ">", "value": "18"}, {">": [{"var": "age"}, 18]}),
    ({"key": "age", "op": ">=", "value": "18"}, {">=": [{"var": "age"}, 18]}),
    ({"key": "age", "op": "<", "value": "18.5"}, {"<": [{"var": "age"}, 18.5]}),
    ({"key": "age", "op": "<=", "value": "-3"}, {"<=": [{"var": "age"}, -3]}),
    (
        {"key": "topping", "op": "in", "value": "ham, olives ,,cheese"},
        {"in": [{"var": "topping"}, ["ham", "olives", "cheese"]]},
    ),
]


class TestCompileWhen:
    def test_every_op_with_a_missing_or_wrong_typed_value_is_refused(self, subtests):
        for op in ["==", "!=", ">", ">=", "<", "<=", "in"]:
            for value in ["", "   ", None, True, ["a"], {"a": 1}]:
                with subtests.test(op=op, value=value):
                    with pytest.raises(
                        ConditionError, match=f"op '{op}' needs a value"
                    ):
                        compile_when({"key": "a", "op": op, "value": value})

    def test_a_missing_value_says_exists_needs_none_and_the_default_edge_is_ungated(
        self, subtests
    ):
        for op in ["==", "!=", ">", ">=", "<", "<="]:
            with subtests.test(op=op):
                with pytest.raises(ConditionError) as raised:
                    compile_when({"key": "a", "op": op, "value": ""})
                text = str(raised.value)
                assert "exists takes no value" in text
                assert "an edge with no when (the default, tried last)" in text

    def test_an_empty_key_says_a_state_must_collect_it(self):
        with pytest.raises(BuilderError) as raised:
            compile_when({"key": "", "op": "exists", "value": ""})
        assert "a state collects in its required_context_keys" in str(raised.value)

    def test_the_repair_text_of_a_build_lists_an_equal_assembly_error_once(self):
        error = "Transition 'a' -> 'b': Condition op 'in' needs a value"
        data = {
            "validation_errors": [error, error, "other"],
            "build_outcome": "malformed",
        }
        assert MetaBuilderAgent._repair_text(data).splitlines() == [error, "other"]

    def test_an_ordered_op_with_a_non_number_is_refused(self, subtests):
        for op in [">", ">=", "<", "<="]:
            for value in [
                "many",
                "1e3",
                "inf",
                "nan",
                "1_000",
                "5 6",
                "--1",
                "٣",
                "0x10",
            ]:
                with subtests.test(op=op, value=value):
                    with pytest.raises(
                        ConditionError, match=f"op '{op}' needs a number"
                    ):
                        compile_when({"key": "a", "op": op, "value": value})

    def test_in_with_an_empty_list_is_refused(self):
        with pytest.raises(ConditionError, match="at least one value"):
            compile_when({"key": "a", "op": "in", "value": " , ,"})

    def test_an_op_outside_the_list_is_refused(self, subtests):
        for op in ["", "=", "===", "and", "or", "!", "var", "regex", "EXISTS", None, 3]:
            with subtests.test(op=op):
                with pytest.raises(ConditionError, match="is not one of"):
                    compile_when({"key": "a", "op": op, "value": "x"})

    def test_an_over_long_value_is_refused(self):
        with pytest.raises(ConditionError, match="over 200 characters"):
            compile_when({"key": "a", "op": "==", "value": "x" * 201})
        assert compile_when({"key": "a", "op": "==", "value": "x" * 200})


# ---------------------------------------------------------------------------
# The builder keeps required_context_keys
# ---------------------------------------------------------------------------


class TestBuilderKeys:
    def test_update_state_replaces_the_keys_and_refuses_a_non_list(self):
        builder = FSMArtifactBuilder()
        builder.add_state("a", "d", "p", required_context_keys=["x"])
        builder.update_state("a", required_context_keys=["y", "z"])
        assert builder.states["a"]["required_context_keys"] == ["y", "z"]
        with pytest.raises(BuilderError, match="must be a list"):
            builder.update_state("a", required_context_keys="y")
        with pytest.raises(BuilderError, match="looks like a secret"):
            builder.update_state("a", required_context_keys=["api_key"])
        assert builder.states["a"]["required_context_keys"] == ["y", "z"]


# ---------------------------------------------------------------------------
# Assembly: gated edges, and every refused item is an error
# ---------------------------------------------------------------------------


def _state(sid: str, *keys: str, **extra: Any) -> dict[str, Any]:
    return {
        "state_id": sid,
        "description": f"{sid} state",
        "purpose": f"{sid} purpose",
        "extraction_instructions": f"Extract {', '.join(keys)}" if keys else "",
        "response_instructions": f"Reply in {sid}",
        "required_context_keys": list(keys),
        **extra,
    }


def _edge(a: str, b: str, when: dict[str, Any] | None = None, **extra: Any):
    edge: dict[str, Any] = {"from_state": a, "target_state": b, "description": "go"}
    if when is not None:
        edge["when"] = when
    return {**edge, **extra}


def _spec(states: list[dict], transitions: list[dict], **extra: Any) -> str:
    return json.dumps(
        {
            "name": "Bot",
            "description": "A bot",
            "states": states,
            "transitions": transitions,
            **extra,
        }
    )


def _assemble(text: str) -> tuple[str, list[str], Draft]:
    return assemble_reply(ArtifactType.FSM, text)


class TestAssemblyOfGatedEdges:
    def test_an_empty_when_object_is_no_gate(self):
        blank = {"key": "", "op": "", "value": ""}
        outcome, errors, draft = _assemble(
            _spec([_state("a"), _state("b")], [_edge("a", "b", blank)])
        )
        assert (outcome, errors) == ("valid", [])
        (edge,) = draft.document["states"]["a"]["transitions"]
        assert edge["priority"] == 900
        assert "conditions" not in edge


class TestAssemblyErrorsAreNotSwallowed:
    """Each refused item is a validation error that names it (the parent logged a WARNING and said valid)."""

    def test_an_edge_to_an_unknown_state_is_an_error_naming_the_edge(self):
        outcome, errors, _ = _assemble(
            _spec([_state("a"), _state("b")], [_edge("a", "nowhere"), _edge("a", "b")])
        )
        assert outcome == "invalid"
        assert any(
            e.startswith("Transition 'a' -> 'nowhere'") and "'nowhere' not found" in e
            for e in errors
        )

    def test_an_edge_from_an_unknown_state_is_an_error(self):
        outcome, errors, _ = _assemble(
            _spec([_state("a"), _state("b")], [_edge("a", "b"), _edge("ghost", "b")])
        )
        assert outcome == "invalid"
        assert any(e.startswith("Transition 'ghost' -> 'b'") for e in errors)

    def test_a_duplicate_state_id_is_an_error_and_the_first_state_stays(self):
        outcome, errors, draft = _assemble(
            _spec(
                [_state("a", "x"), _state("a", "y"), _state("b")],
                [_edge("a", "b")],
            )
        )
        assert outcome == "invalid"
        assert "State 'a' is defined twice" in errors
        assert draft.document["states"]["a"]["required_context_keys"] == ["x"]

    def test_an_empty_state_id_is_an_error(self):
        outcome, errors, _ = _assemble(
            _spec([_state(""), _state("b")], [_edge("b", "b")])
        )
        assert outcome == "invalid"
        assert any("State #0" in e and "cannot be empty" in e for e in errors)

    def test_two_edges_with_no_gate_to_different_targets_are_an_error(self):
        outcome, errors, _ = _assemble(
            _spec(
                [_state("a"), _state("b"), _state("c")],
                [_edge("a", "b"), _edge("a", "c")],
            )
        )
        assert outcome == "invalid"
        assert any(
            e.startswith("State 'a' has edges with no 'when' gate to b, c")
            for e in errors
        )

    def test_one_fallback_beside_gated_edges_and_a_repeated_target_are_fine(self):
        gate = {"key": "n", "op": "exists", "value": ""}
        for names, edges in (
            ("abc", [_edge("a", "b", gate), _edge("a", "c")]),
            ("ab", [_edge("a", "b"), _edge("a", "b")]),
            ("abc", [_edge("a", "b", gate), _edge("a", "b", gate), _edge("a", "c")]),
        ):
            outcome, errors, _ = _assemble(
                _spec([_state("a", "n"), *(_state(n) for n in names[1:])], edges)
            )
            assert (outcome, errors) == ("valid", []), edges

    def test_a_workflow_step_the_builder_refuses_is_an_error(self):
        reply = workflow_reply(
            ("s1", "reasoning.analytical", "input"),
            ("", "reasoning.critical", "s1"),
            ("s3", "reasoning.creative", "nowhere"),
        )
        outcome, errors, _ = assemble_reply(ArtifactType.WORKFLOW, reply)
        assert outcome == "invalid"
        assert any(
            e.startswith("Step #1 '':") and "cannot be empty" in e for e in errors
        )
        assert any(e.startswith("Step #2 's3':") and "nowhere" in e for e in errors)

    def test_an_agent_option_the_base_lacks_is_an_error(self):
        reply = agent_reply("plan_execute", options={"temperature": 0.2})
        outcome, errors, _ = assemble_reply(ArtifactType.AGENT, reply)
        assert outcome == "invalid"
        assert any("undeclared options" in e and "temperature" in e for e in errors)

    def test_an_agent_base_the_builder_refuses_is_an_error(self):
        reply = agent_reply("react")
        outcome, errors, _ = assemble_reply(ArtifactType.AGENT, reply)
        assert outcome == "invalid"
        assert any(e.startswith("Unknown pattern 'react'") for e in errors)
