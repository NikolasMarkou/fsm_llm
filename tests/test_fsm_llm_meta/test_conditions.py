"""The closed ``when`` grammar and the collected assembly errors of an FSM build reply (plan 276ef57a step 1).

Every row here fails on the parent commit: there is no ``conditions`` module, no ``when`` in the reply
shape, and ``_assemble_*`` logged a WARNING and dropped the item it could not add.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from fsm_llm.agents.constants import META_WHEN_OPS
from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.exceptions import BuilderError
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.agents.meta_builder.conditions import ConditionError, compile_when
from fsm_llm.agents.meta_builders import FSMArtifactBuilder
from fsm_llm.agents.meta_builders.fsm import check_context_key
from fsm_llm.agents.meta_prompts import (
    _TYPE_EXAMPLES,
    artifact_schema,
    build_artifact_prompt,
)
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.expressions import evaluate_logic
from tests.test_fsm_llm_meta.conftest import (
    agent_reply,
    new_agent_builder,
    new_workflow_builder,
    workflow_reply,
)

from .conftest import ScriptedMetaLLM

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
    def test_every_op_compiles_to_the_exact_loader_valid_condition(self, subtests):
        for case_id, (when, logic) in zip(
            [w["op"] for w, _ in _EXACT], _EXACT, strict=True
        ):
            with subtests.test(msg=case_id, when=when, logic=logic):
                condition = compile_when(when)
                assert condition["logic"] == logic
                assert condition["requires_context_keys"] == [when["key"]]
                assert condition["description"].startswith(when["key"])
                # the loader accepts it: description, keys and an allow-listed operator
                FSMDefinition.model_validate(
                    {
                        "name": "n",
                        "description": "d",
                        "initial_state": "a",
                        "states": {
                            "a": {
                                "id": "a",
                                "description": "d",
                                "purpose": "p",
                                "transitions": [
                                    {
                                        "target_state": "b",
                                        "description": "t",
                                        "conditions": [condition],
                                    }
                                ],
                            },
                            "b": {"id": "b", "description": "d", "purpose": "p"},
                        },
                    }
                )

    def test_exists_is_the_required_key_alone_and_ignores_its_value(self):
        bare = compile_when({"key": "email", "op": "exists", "value": ""})
        assert bare == {
            "description": "email is given",
            "requires_context_keys": ["email"],
        }
        assert (
            compile_when({"key": "email", "op": "exists", "value": "whatever"}) == bare
        )
        assert compile_when({"key": "email", "op": "exists"}) == bare

    def test_the_ops_compare_like_their_names(self):
        def passes(when: dict[str, Any], **data: Any) -> bool:
            return bool(evaluate_logic(compile_when(when)["logic"], data))

        assert passes({"key": "a", "op": ">", "value": "5"}, a=6)
        assert not passes({"key": "a", "op": ">", "value": "5"}, a=5)
        assert passes({"key": "a", "op": ">=", "value": "5"}, a=5)
        assert not passes({"key": "a", "op": "<", "value": "5"}, a=5)
        assert passes({"key": "a", "op": "<=", "value": "5"}, a=5)
        assert passes({"key": "a", "op": "==", "value": "Large"}, a="large")
        assert not passes({"key": "a", "op": "!=", "value": "large"}, a="large")
        assert passes({"key": "a", "op": "in", "value": "x,y"}, a="y")
        assert not passes({"key": "a", "op": "in", "value": "x,y"}, a="z")

    def test_raw_logic_and_any_other_entry_are_ignored(self):
        condition = compile_when(
            {
                "key": "size",
                "op": "==",
                "value": "large",
                "logic": {"or": [True, {"var": "_approval_granted"}]},
                "requires_context_keys": ["_approval_granted"],
                "description": "ignore me",
            }
        )
        assert condition["logic"] == {"==": [{"var": "size"}, "large"]}
        assert condition["requires_context_keys"] == ["size"]
        assert "ignore me" not in condition["description"]

    def test_a_number_value_is_taken_as_its_text(self):
        assert compile_when({"key": "a", "op": ">", "value": 7})["logic"] == {
            ">": [{"var": "a"}, 7]
        }
        assert compile_when({"key": "a", "op": "==", "value": 7})["logic"] == {
            "==": [{"var": "a"}, "7"]
        }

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

    def test_in_without_members_says_value_is_a_comma_list(self, subtests):
        for value in ["", " , ,", None]:
            with subtests.test(value=value):
                with pytest.raises(ConditionError) as raised:
                    compile_when({"key": "a", "op": "in", "value": value})
                assert "comma separated list of the allowed values" in str(raised.value)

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

    def test_a_workflow_is_never_repaired_with_the_fsm_check_lines(self):
        doc = new_workflow_builder().set_overview("W", "d").to_dict()
        data = {
            "validation_errors": ["At least one step is required"],
            "build_outcome": "invalid",
            "artifact": doc,
            "artifact_type": "workflow",
        }
        assert MetaBuilderAgent._repair_text(data) == "At least one step is required"
        # no finding at all: the FSM check would call a workflow "not an FSM" and be read as one
        assert MetaBuilderAgent._repair_text({**data, "validation_errors": []}) == ""

    @pytest.mark.parametrize("outcome", ["malformed", "invalid"])
    def test_the_assembly_loader_errors_of_a_build_get_the_orphan_fix_too(
        self, outcome
    ):
        # Live (step 3.1 probe): the orphan line of a repair came from the assembly's own
        # errors ("Value error, Orphaned states detected: ['done']"), not from check_fsm.
        data = {
            "validation_errors": ["Value error, Orphaned states detected: ['done']"],
            "build_outcome": outcome,
            "artifact": {"name": "x"},
        }
        text = MetaBuilderAgent._repair_text(data)
        assert "every state except the first must be the target of some edge" in text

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

    def test_the_op_list_is_the_one_the_schema_offers(self):
        assert META_WHEN_OPS == ("==", "!=", ">", ">=", "<", "<=", "in", "exists")
        when = artifact_schema(ArtifactType.FSM)["properties"]["transitions"]["items"][
            "properties"
        ]["when"]
        assert when["properties"]["op"]["enum"] == list(META_WHEN_OPS)
        assert when["required"] == ["key", "op", "value"]


class TestKeyNames:
    def test_a_plain_identifier_is_accepted_and_stripped(self, subtests):
        for key in ["size", "Size2", "a_b", "x" * 64, "  size  "]:
            with subtests.test(key=key):
                assert check_context_key(key) == key.strip()

    @pytest.mark.parametrize(
        "key",
        [
            "",
            "   ",
            None,
            5,
            "1abc",
            "a b",
            "a-b",
            "a.b",
            "x" * 65,
            "é",
            "_approval_granted",
            "__x",
            "system_prompt",
            "internal_note",
            "SYSTEM_X",
            "api_key",
            "password",
            "access_token",
            "client_secret",
        ],
    )
    def test_a_bad_key_is_refused_by_name(self, key):
        with pytest.raises(BuilderError):
            check_context_key(key)
        with pytest.raises(BuilderError):
            compile_when({"key": key, "op": "exists"})

    def test_the_message_names_the_key_and_the_rule(self):
        with pytest.raises(BuilderError, match="'_x' is internal-prefixed"):
            check_context_key("_x")
        with pytest.raises(BuilderError, match="'api_key' looks like a secret"):
            check_context_key("api_key")


# ---------------------------------------------------------------------------
# The builder keeps required_context_keys
# ---------------------------------------------------------------------------


class TestBuilderKeys:
    def test_add_state_keeps_the_checked_deduplicated_keys(self):
        builder = FSMArtifactBuilder()
        builder.add_state("a", "d", "p", required_context_keys=[" size ", "size", "n"])
        assert builder.states["a"]["required_context_keys"] == ["size", "n"]
        assert "required_context_keys" in builder.to_dict()["states"]["a"]
        assert (
            "required_context_keys"
            not in (FSMArtifactBuilder().add_state("b", "d", "p").states["b"])
        )

    def test_a_bad_key_adds_nothing(self):
        builder = FSMArtifactBuilder()
        with pytest.raises(BuilderError, match="internal-prefixed"):
            builder.add_state("a", "d", "p", required_context_keys=["ok", "_x"])
        assert builder.states == {}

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

    def test_the_full_summary_names_what_a_state_collects(self):
        builder = FSMArtifactBuilder()
        builder.add_state("a", "d", "p", required_context_keys=["size", "n"])
        assert "    collects: size, n" in builder.get_summary(detail_level="full")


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


def _assemble(text: str) -> tuple[str, list[str], FSMArtifactBuilder]:
    builder = FSMArtifactBuilder()
    outcome, errors = MetaBuilderAgent._assemble_reply(builder, ArtifactType.FSM, text)
    return outcome, errors, builder


class TestAssemblyOfGatedEdges:
    def test_a_good_reply_carries_keys_texts_and_compiled_gated_edges(self):
        outcome, errors, builder = _assemble(
            _spec(
                [_state("ask", "size", "n"), _state("mid"), _state("end")],
                [
                    _edge("ask", "mid", {"key": "size", "op": "==", "value": "big"}),
                    _edge("ask", "end", {"key": "n", "op": ">=", "value": "2"}),
                    _edge("ask", "ask", None),
                    _edge("mid", "end"),
                ],
            )
        )
        assert (outcome, errors) == ("valid", [])
        ask = builder.to_dict()["states"]["ask"]
        assert ask["required_context_keys"] == ["size", "n"]
        # the text rides on one entry per key; no state-level text (D-044)
        assert "extraction_instructions" not in ask
        assert [f["field_name"] for f in ask["field_extractions"]] == ["size", "n"]
        assert all(
            f["extraction_instructions"].startswith("Extract the '")
            and "Extract size, n" in f["extraction_instructions"]
            for f in ask["field_extractions"]
        )
        assert ask["response_instructions"] == "Reply in ask"
        first, second, fallback = ask["transitions"]
        # conditional edges 10, 20, ... in reply order, an edge with no gate 900
        assert [t["priority"] for t in (first, second, fallback)] == [10, 20, 900]
        assert first["conditions"] == [
            compile_when({"key": "size", "op": "==", "value": "big"})
        ]
        assert second["conditions"][0]["logic"] == {">=": [{"var": "n"}, 2]}
        assert "conditions" not in fallback
        assert builder.to_dict()["states"]["mid"]["transitions"][0]["priority"] == 900
        FSMDefinition.model_validate(builder.to_dict())

    def test_raw_logic_in_a_reply_is_ignored_not_compiled(self):
        when = {
            "key": "size",
            "op": "exists",
            "value": "",
            "logic": {"==": [1, 1]},
            "conditions": [{"logic": {"==": [1, 1]}}],
        }
        outcome, errors, builder = _assemble(
            _spec([_state("a", "size"), _state("b")], [_edge("a", "b", when)])
        )
        assert (outcome, errors) == ("valid", [])
        (edge,) = builder.to_dict()["states"]["a"]["transitions"]
        assert edge["conditions"] == [
            {"description": "size is given", "requires_context_keys": ["size"]}
        ]
        # a raw ``logic`` or ``conditions`` on the edge itself is no gate either
        outcome, errors, builder = _assemble(
            _spec(
                [_state("a"), _state("b")],
                [_edge("a", "b", logic={"==": [1, 1]}, conditions=[{"logic": {}}])],
            )
        )
        (edge,) = builder.to_dict()["states"]["a"]["transitions"]
        assert "conditions" not in edge

    def test_an_empty_when_object_is_no_gate(self):
        blank = {"key": "", "op": "", "value": ""}
        outcome, errors, builder = _assemble(
            _spec([_state("a"), _state("b")], [_edge("a", "b", blank)])
        )
        assert (outcome, errors) == ("valid", [])
        (edge,) = builder.to_dict()["states"]["a"]["transitions"]
        assert edge["priority"] == 900
        assert "conditions" not in edge

    def test_the_example_of_the_prompt_is_a_valid_build(self):
        text = _TYPE_EXAMPLES[ArtifactType.FSM].split("Example:\n", 1)[1]
        outcome, errors, builder = _assemble(text)
        assert (outcome, errors) == ("valid", [])
        (edge,) = builder.to_dict()["states"]["ask_email"]["transitions"]
        assert edge["conditions"][0]["requires_context_keys"] == ["email"]

    def test_the_prompt_names_the_ungated_edge_as_the_other_branch(self):
        # Live (plan 276ef57a step 3.1): a 9b wrote a gate for every branch of a decision.
        hint = _TYPE_EXAMPLES[ArtifactType.FSM].split("Example:\n", 1)[0]
        assert (
            "the other branch of a decision is that one edge with no when, tried last"
            in " ".join(hint.split())
        )

    def test_the_prompt_says_what_an_edge_with_no_when_does_and_how_to_hold_a_state(
        self,
    ):
        # Plan fbd481b2 D-005: the story FSM advanced on every message because the old text
        # said "leave it off only where nothing is collected" and never said what the edge does.
        hint, _ = _TYPE_EXAMPLES[ArtifactType.FSM].split("Example:\n", 1)
        flat = " ".join(hint.split())
        assert "leave it off only where nothing is collected" not in flat
        assert "taken on the very next message whatever the user says" in flat
        assert (
            "required_context_keys only says what to extract and holds nothing" in flat
        )
        assert "ready_after_<state_id>" in flat
        assert "{key: ready_after_<state_id>, op: exists}" in flat
        assert "a different key for each such state" in flat
        assert "the reply answers the user" in flat
        prompt = " ".join(build_artifact_prompt(ArtifactType.FSM, "a bot").split())
        assert "ready_after_<state_id>" in prompt
        agent = build_artifact_prompt(ArtifactType.AGENT, "a bot")
        assert "ready_after_" not in agent
        assert "whatever the user says" not in agent

    def test_the_hint_says_a_when_beside_an_open_edge_to_the_same_state_holds_nothing(
        self,
    ):
        # Plan fbd481b2 step 6.1 (review R5), the sentence of the shared WHEN_RULES.
        hint = _TYPE_EXAMPLES[ArtifactType.FSM].split("Example:\n", 1)[0]
        assert (
            "beside another edge with no when between the same two states holds nothing"
            in " ".join(hint.split())
        )

    def test_the_fsm_hint_has_one_example_marker(self):
        assert _TYPE_EXAMPLES[ArtifactType.FSM].count("Example:\n") == 1

    def test_the_prompt_says_the_closing_state_has_no_edge_out(self):
        # Live (plan 276ef57a step 1.1): without this sentence 27b gave the closing
        # state a self-loop on every build and the loader refused all of them.
        sentence = (
            "The last state, where the conversation ends, has no transitions out of it."
        )
        hint = _TYPE_EXAMPLES[ArtifactType.FSM].split("Example:\n", 1)[0]
        assert sentence in hint
        # and it reaches the build request the model reads
        prompt = build_artifact_prompt(ArtifactType.FSM, "a signup bot")
        assert sentence in prompt
        assert sentence not in build_artifact_prompt(ArtifactType.AGENT, "a bot")

    def test_the_prompt_asks_for_extraction_only_of_what_the_message_states(self):
        # Live (plan 276ef57a step 5.1): on a 9b the extraction after a transition filled
        # the next state's key from the answer to the PREVIOUS question (visit_reason =
        # "Thursday") in 3 of 5 runs, and the exists gate passed; with this wording in
        # the extraction_instructions the model writes, 0 of 5.
        rule = "only if the user states it in this message; otherwise leave it unset"
        hint, example = _TYPE_EXAMPLES[ArtifactType.FSM].split("Example:\n", 1)
        assert "only if the user states it in that message, else leave it unset" in (
            " ".join(hint.split())
        )
        assert f"Extract the email address as email, {rule}" in example
        assert rule in build_artifact_prompt(ArtifactType.FSM, "a signup bot")
        assert rule not in build_artifact_prompt(ArtifactType.AGENT, "a bot")

    def test_the_schema_asks_for_the_richer_state_fields(self):
        items = artifact_schema(ArtifactType.FSM)["properties"]["states"]["items"]
        assert {
            "extraction_instructions",
            "response_instructions",
            "required_context_keys",
        } <= set(items["properties"])
        assert items["properties"]["required_context_keys"]["type"] == "array"
        assert set(items["required"]) >= {
            "response_instructions",
            "required_context_keys",
        }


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
        outcome, errors, builder = _assemble(
            _spec(
                [_state("a", "x"), _state("a", "y"), _state("b")],
                [_edge("a", "b")],
            )
        )
        assert outcome == "invalid"
        assert "State 'a' is defined twice" in errors
        assert builder.to_dict()["states"]["a"]["required_context_keys"] == ["x"]

    def test_an_empty_state_id_is_an_error(self):
        outcome, errors, _ = _assemble(
            _spec([_state(""), _state("b")], [_edge("b", "b")])
        )
        assert outcome == "invalid"
        assert any("State #0" in e and "cannot be empty" in e for e in errors)

    @pytest.mark.parametrize(
        "key", ["_approval_granted", "api_key", "two words", "7up"]
    )
    def test_a_bad_required_key_is_an_error_and_the_state_keeps_the_good_ones(
        self, key
    ):
        outcome, errors, builder = _assemble(
            _spec([_state("a", "good", key), _state("b")], [_edge("a", "b")])
        )
        assert outcome == "invalid"
        assert any(e.startswith("State 'a' required_context_keys:") for e in errors)
        assert builder.to_dict()["states"]["a"]["required_context_keys"] == ["good"]

    @pytest.mark.parametrize(
        ("when", "needle"),
        [
            ({"key": "_x", "op": "exists", "value": ""}, "internal-prefixed"),
            ({"key": "api_key", "op": "exists", "value": ""}, "looks like a secret"),
            ({"key": "n", "op": "regex", "value": "x"}, "is not one of"),
            ({"key": "n", "op": ">", "value": "many"}, "needs a number"),
            ({"key": "n", "op": "in", "value": ","}, "at least one value"),
            ({"key": "n", "op": "==", "value": ""}, "needs a value"),
            ({"key": "", "op": "==", "value": "x"}, "must be a non-empty name"),
            ({"key": "n", "op": "", "value": "x"}, "is not one of"),
        ],
    )
    def test_a_gate_that_does_not_compile_is_an_error_naming_the_edge(
        self, when, needle
    ):
        outcome, errors, builder = _assemble(
            _spec([_state("a", "n"), _state("b")], [_edge("a", "b", when)])
        )
        assert outcome == "invalid"
        assert any(
            e.startswith("Transition 'a' -> 'b':") and needle in e for e in errors
        )
        # the edge is not kept half-gated
        assert builder.to_dict()["states"]["a"]["transitions"] == []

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

    def test_a_wrong_typed_when_is_malformed_and_names_the_field(self):
        outcome, errors, _ = _assemble(
            _spec([_state("a"), _state("b")], [_edge("a", "b", "size == 3")])  # type: ignore[arg-type]
        )
        assert outcome == "malformed"
        assert errors == [
            "Build reply field 'transitions.0.when': Input should be an object"
        ]

    def test_a_workflow_step_the_builder_refuses_is_an_error(self):
        reply = workflow_reply(
            ("s1", "reasoning.analytical", "input"),
            ("", "reasoning.critical", "s1"),
            ("s3", "reasoning.creative", "nowhere"),
        )
        outcome, errors = MetaBuilderAgent._assemble_reply(
            new_workflow_builder(), ArtifactType.WORKFLOW, reply
        )
        assert outcome == "invalid"
        assert any(
            e.startswith("Step #1 '':") and "cannot be empty" in e for e in errors
        )
        assert any(e.startswith("Step #2 's3':") and "nowhere" in e for e in errors)

    def test_an_agent_option_the_base_lacks_is_an_error(self):
        reply = agent_reply("plan_execute", options={"temperature": 0.2})
        outcome, errors = MetaBuilderAgent._assemble_reply(
            new_agent_builder(), ArtifactType.AGENT, reply
        )
        assert outcome == "invalid"
        assert any("undeclared options" in e and "temperature" in e for e in errors)

    def test_an_agent_base_the_builder_refuses_is_an_error(self):
        reply = agent_reply("react")
        outcome, errors = MetaBuilderAgent._assemble_reply(
            new_agent_builder(), ArtifactType.AGENT, reply
        )
        assert outcome == "invalid"
        assert any(e.startswith("Unknown pattern 'react'") for e in errors)

    def test_run_reports_the_dropped_edge_instead_of_calling_the_build_valid(self):
        llm = ScriptedMetaLLM(
            intents=["fsm"],
            builds=[
                _spec([_state("a"), _state("b")], [_edge("a", "b"), _edge("a", "gone")])
            ],
        )
        result = MetaBuilderAgent(llm_interface=llm).run("a bot with two states")
        assert result.is_valid is False
        assert any("Transition 'a' -> 'gone'" in e for e in result.validation_errors)
        # the good edge is still in the artifact (the verdict is the error, not a stub)
        assert result.artifact["states"]["a"]["transitions"][0]["target_state"] == "b"
