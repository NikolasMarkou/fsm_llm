"""A built FSM carries its extraction text as one ``field_extractions`` entry per key (plan 276ef57a step 12, D-044).

Every behaviour row here fails on the parent commit: there ``add_state`` wrote the model's text as the
state-level ``extraction_instructions``, which starts the engine's additive bulk pass, and that pass mints
keys no state declares (15 of 15 live builds) and a second copy of each value (12 of 15).
"""

from __future__ import annotations

import json
from typing import Any

from fsm_llm import API
from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.agents.meta_builder.specs import _FSMSpec
from fsm_llm.agents.meta_builders import FSMArtifactBuilder
from fsm_llm.agents.meta_builders.fsm import (
    FIELD_EXTRACTION_CLAUSE,
    FIELD_NULL_SENTENCE,
)
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.testing import ScriptedLLM

from .conftest import assemble_reply

CLAUSE = "Only if the user states it in this message; otherwise leave it unset."
NULL = "If the message answers a different question, the value is null."
TAIL = f"{CLAUSE} {NULL}"  # what code ends every entry with


def _state(sid: str, text: str | None, *keys: str) -> dict[str, Any]:
    return {
        "state_id": sid,
        "description": f"{sid} state",
        "purpose": f"{sid} purpose",
        "extraction_instructions": text,
        "response_instructions": f"Reply in {sid}",
        "required_context_keys": list(keys),
    }


def _two_states(text: str | None = "Extract the email") -> str:
    return json.dumps(
        {
            "name": "Bot",
            "description": "A bot",
            "states": [_state("ask", text, "email", "name"), _state("done", "")],
            "transitions": [
                {
                    "from_state": "ask",
                    "target_state": "done",
                    "description": "go",
                    "when": {"key": "email", "op": "exists", "value": ""},
                }
            ],
        }
    )


def _build(text: str) -> tuple[str, list[str], FSMArtifactBuilder]:
    """The outcome and errors of the real assembly, and the builder the same reply fills."""
    outcome, errors, _ = assemble_reply(ArtifactType.FSM, text)
    builder = FSMArtifactBuilder()
    if outcome != "malformed":
        MetaBuilderAgent._assemble_fsm(
            _FSMSpec.model_validate(json.loads(text)), builder, None
        )
    return outcome, errors, builder


class TestTheEmittedShape:
    def test_one_entry_per_key_and_no_state_level_text(self):
        outcome, errors, builder = _build(_two_states())
        assert (outcome, errors) == ("valid", [])
        ask = builder.to_dict()["states"]["ask"]
        assert "extraction_instructions" not in ask
        entries = ask["field_extractions"]
        assert [e["field_name"] for e in entries] == ["email", "name"]
        assert {e["field_type"] for e in entries} == {"str"}
        FSMDefinition.model_validate(builder.to_dict())

    def test_each_entry_holds_the_model_text_and_the_clause(self):
        _, _, builder = _build(_two_states("Extract the email address"))
        for entry in builder.to_dict()["states"]["ask"]["field_extractions"]:
            key = entry["field_name"]
            assert entry["extraction_instructions"] == (
                f"Extract the '{key}' field. Extract the email address. {TAIL}"
            )

    def test_the_clause_is_added_by_code_and_never_twice(self):
        # a model that omitted it still gets it; one that wrote it is not repeated
        assert FIELD_EXTRACTION_CLAUSE == CLAUSE and FIELD_NULL_SENTENCE == NULL
        _, _, bare = _build(_two_states("Extract the email"))
        assert all(
            e["extraction_instructions"].endswith(TAIL)
            for e in bare.states["ask"]["field_extractions"]
        )
        written = f"Extract the email, {CLAUSE[0].lower()}{CLAUSE[1:-1]}"
        _, _, kept = _build(_two_states(written))
        for e in kept.states["ask"]["field_extractions"]:
            assert e["extraction_instructions"].lower().count("only if the user") == 1

    def test_the_null_sentence_is_added_after_the_models_own_clause_and_never_twice(
        self,
    ):
        """D-069: a model copies the clause into its own text (so the code skips it), and the
        sentence still has to reach the entry, with a full stop before it."""
        own = (
            "Extract the reason as reason, only if the user states it in this message; "
            "otherwise leave it unset"
        )
        _, _, copied = _build(_two_states(own))
        for e in copied.states["ask"]["field_extractions"]:
            text = e["extraction_instructions"]
            assert text.endswith(f"leave it unset. {NULL}"), text
            assert text.count("only if the user states it") == 1
        for written in (NULL, NULL.replace("a different", "A Different")):
            _, _, said = _build(_two_states(f"Extract the day. {written}"))
            for e in said.states["ask"]["field_extractions"]:
                assert (
                    e["extraction_instructions"].lower().count("different question")
                    == 1
                )

    def test_a_plural_wording_of_the_clause_is_not_doubled(self):
        text = "Extract the toppings as toppings, only if the user states them in this message; otherwise leave them unset"
        _, _, builder = _build(_two_states(text))
        for e in builder.states["ask"]["field_extractions"]:
            assert e["extraction_instructions"].lower().count("leave them unset") == 1
            assert "leave it unset" not in e["extraction_instructions"].lower()

    def test_no_text_still_gets_the_clause_and_a_long_text_still_validates(self):
        _, _, none = _build(_two_states(None))
        assert none.states["ask"]["field_extractions"][0][
            "extraction_instructions"
        ] == (f"Extract the 'email' field. {TAIL}")
        outcome, errors, long = _build(_two_states("x" * 6000))
        assert (outcome, errors) == ("valid", [])
        assert all(
            len(e["extraction_instructions"]) <= 5000
            for e in long.states["ask"]["field_extractions"]
        )

    def test_a_state_with_no_key_keeps_its_text_at_state_level(self):
        builder = FSMArtifactBuilder()
        builder.add_state("a", "d", "p", extraction_instructions="Note the mood")
        assert builder.states["a"]["extraction_instructions"] == "Note the mood"
        assert "field_extractions" not in builder.states["a"]


class TestAStateWithNoKeyTakesItsGateKeys:
    """D-046: a state with text and no required key extracts the keys its edges are gated on."""

    @staticmethod
    def _start_builder() -> FSMArtifactBuilder:
        builder = FSMArtifactBuilder()
        builder.add_state(
            "start",
            "d",
            "p",
            extraction_instructions="Extract the pizza size as size",
        )
        builder.add_state("next", "d", "p", required_context_keys=["size"])
        builder.add_transition(
            "start",
            "next",
            "go",
            conditions=[{"description": "d", "requires_context_keys": ["size"]}],
        )
        return builder

    def test_the_gate_key_gets_the_entry_and_the_state_level_text_goes(self):
        start = self._start_builder().states["start"]
        assert "extraction_instructions" not in start
        assert [f["field_name"] for f in start["field_extractions"]] == ["size"]
        assert start["field_extractions"][0]["extraction_instructions"] == (
            f"Extract the 'size' field. Extract the pizza size as size. {TAIL}"
        )
        assert "required_context_keys" not in start  # nothing is declared by it

    def test_no_gate_keeps_the_text_at_state_level_and_removing_the_edge_restores_it(
        self,
    ):
        builder = FSMArtifactBuilder()
        builder.add_state("a", "d", "p", extraction_instructions="Note the mood")
        builder.add_state("b", "d", "p")
        builder.add_transition("a", "b", "go")  # no gate
        assert builder.states["a"]["extraction_instructions"] == "Note the mood"
        gated = self._start_builder()
        gated.remove_transition("start", "next")
        assert "field_extractions" not in gated.states["start"]
        assert gated.states["start"]["extraction_instructions"].startswith(
            "Extract the pizza"
        )

    def test_gate_keys_are_in_edge_order_without_repeats_and_only_valid_names(self):
        builder = FSMArtifactBuilder()
        builder.add_state("a", "d", "p", extraction_instructions="t")
        builder.add_state("b", "d", "p")
        for key in ("size", "_hidden", "size", "toppings"):
            builder.add_transition(
                "a",
                "b",
                "go",
                conditions=[{"description": "d", "requires_context_keys": [key]}],
            )
        names = [f["field_name"] for f in builder.states["a"]["field_extractions"]]
        # an internal-prefixed name is left out, a repeat is one entry, edge order is kept
        assert names == ["size", "toppings"]

    def test_removing_a_target_state_drops_the_gate_key_of_its_edge(self):
        builder = FSMArtifactBuilder()
        builder.add_state("a", "d", "p", extraction_instructions="t")
        builder.add_state("b", "d", "p")
        builder.add_state("c", "d", "p")
        for target, key in (("b", "size"), ("c", "toppings")):
            builder.add_transition(
                "a",
                target,
                "go",
                conditions=[{"description": "d", "requires_context_keys": [key]}],
            )
        builder.remove_state("c")
        names = [f["field_name"] for f in builder.states["a"]["field_extractions"]]
        assert names == ["size"]

    def test_required_keys_win_over_the_gate(self):
        builder = FSMArtifactBuilder()
        builder.add_state(
            "a", "d", "p", extraction_instructions="t", required_context_keys=["k"]
        )
        builder.add_state("b", "d", "p")
        builder.add_transition(
            "a",
            "b",
            "go",
            conditions=[{"description": "d", "requires_context_keys": ["other"]}],
        )
        assert [f["field_name"] for f in builder.states["a"]["field_extractions"]] == [
            "k"
        ]

    def test_a_state_written_by_hand_is_left_alone(self):
        builder = FSMArtifactBuilder()
        builder.states["a"] = {
            "id": "a",
            "description": "d",
            "purpose": "p",
            "extraction_instructions": "by hand",
            "transitions": [],
        }
        builder.add_state("b", "d", "p")
        builder.add_transition("b", "a", "go")
        builder.remove_state("b")
        assert builder.states["a"]["extraction_instructions"] == "by hand"

    def test_the_run_makes_no_bulk_call_and_mints_no_second_key(self):
        builder = self._start_builder()
        builder.add_state("end", "d", "p", response_instructions="bye")
        builder.add_transition(
            "next",
            "end",
            "go",
            conditions=[{"description": "d", "requires_context_keys": ["size"]}],
        )
        llm = ScriptedLLM(
            extraction_data={"size": "large", "pizza_size": "large"},
            default_response="ok",
        )
        api = API.from_definition(builder.to_dict(), llm_interface=llm)
        cid, _ = api.start_conversation()
        api.converse("a large one", cid)
        assert "extract_bulk_data" not in [name for name, _ in llm.call_history]
        data = {
            k: v for k, v in api.get_data(cid).items() if not str(k).startswith("_")
        }
        assert data == {"size": "large"}


class TestUpdatesKeepTheShape:
    def test_a_new_text_rewrites_every_entry(self):
        builder = FSMArtifactBuilder()
        builder.add_state(
            "a", "d", "p", extraction_instructions="old", required_context_keys=["k"]
        )
        builder.update_state("a", extraction_instructions="new words")
        state = builder.states["a"]
        assert "extraction_instructions" not in state
        assert state["field_extractions"][0]["extraction_instructions"] == (
            f"Extract the 'k' field. new words. {TAIL}"
        )

    def test_new_keys_get_entries_and_no_keys_move_the_text_back(self):
        builder = FSMArtifactBuilder()
        builder.add_state(
            "a", "d", "p", extraction_instructions="text", required_context_keys=["k"]
        )
        builder.update_state("a", required_context_keys=["k", "m"])
        assert [f["field_name"] for f in builder.states["a"]["field_extractions"]] == [
            "k",
            "m",
        ]
        builder.update_state("a", required_context_keys=[])
        assert "field_extractions" not in builder.states["a"]
        assert builder.states["a"]["extraction_instructions"] == "text"

    def test_a_removed_state_forgets_its_text(self):
        builder = FSMArtifactBuilder()
        builder.add_state(
            "a", "d", "p", extraction_instructions="text", required_context_keys=["k"]
        )
        builder.remove_state("a")
        assert "a" not in builder._extraction_text  # no stale text is kept
        builder.add_state("a", "d", "p", required_context_keys=["k"])
        assert builder.states["a"]["field_extractions"][0][
            "extraction_instructions"
        ] == (f"Extract the 'k' field. {TAIL}")


class TestWhatTheEngineDoes:
    def _run(self, text: str) -> tuple[ScriptedLLM, dict[str, Any]]:
        _, _, builder = _build(_two_states(text))
        # the scripted model answers every extraction call with this dict, and the bulk
        # call with the whole dict: the second key is one no state declares
        llm = ScriptedLLM(
            extraction_data={"email": "a@b.co", "name": "Ann", "pizza_size": "large"},
            default_response="ok",
        )
        api = API.from_definition(builder.to_dict(), llm_interface=llm)
        cid, _ = api.start_conversation()
        api.converse("a@b.co, I am Ann", cid)
        data = {
            k: v for k, v in api.get_data(cid).items() if not str(k).startswith("_")
        }
        return llm, data

    def test_no_bulk_call_and_no_undeclared_key_is_minted(self):
        llm, data = self._run("Extract the email")
        assert "extract_bulk_data" not in [name for name, _ in llm.call_history]
        assert data == {"email": "a@b.co", "name": "Ann"}

    def test_built_fsm_has_no_new_finding_kind(self):
        _, _, builder = _build(_two_states())
        report = check_fsm(builder.to_dict())
        assert not report.errors
        assert not any(
            "bulk" in w or "extraction_instructions" in w for w in report.warnings
        )


def _confirm(gate_value: str = "true", *, op: str = "==", extra_key: str = "") -> str:
    """A reply with an ask state and a confirm state gated on the key ``confirmed``."""
    keys = ["confirmed", *([extra_key] if extra_key else [])]
    return json.dumps(
        {
            "name": "Bot",
            "description": "A bot",
            "states": [
                _state("ask", "Extract the item", "item"),
                _state("confirm", "Whether the user agrees", *keys),
                _state("done", ""),
            ],
            "transitions": [
                {
                    "from_state": "ask",
                    "target_state": "confirm",
                    "description": "item known",
                    "when": {"key": "item", "op": "exists", "value": ""},
                },
                {
                    "from_state": "confirm",
                    "target_state": "done",
                    "description": "agreed",
                    "when": {"key": "confirmed", "op": op, "value": gate_value},
                },
            ],
        }
    )


def _types(builder: FSMArtifactBuilder, state: str) -> dict[str, str]:
    entries = builder.to_dict()["states"][state]["field_extractions"]
    return {e["field_name"]: e["field_type"] for e in entries}


class TestAYesNoKeyIsABool:
    """A key an edge compares with true or false is a ``bool`` extraction (D-067).

    The parent typed every key ``str``: the model then wrote "yes" or "yes please" for
    ``confirmed`` and the gate ``== "true"`` never passed (live, a 9b build: 0 of 12).
    """

    def test_a_key_gated_on_true_is_a_bool(self):
        outcome, errors, builder = _build(_confirm())
        assert (outcome, errors) == ("valid", [])
        assert _types(builder, "confirm") == {"confirmed": "bool"}
        FSMDefinition.model_validate(builder.to_dict())

    def test_false_and_a_not_equal_gate_count_too(self):
        for value, op in (("false", "=="), ("true", "!="), ("False", "==")):
            _, _, builder = _build(_confirm(value, op=op))
            assert _types(builder, "confirm") == {"confirmed": "bool"}, (value, op)

    def test_other_keys_and_other_words_stay_str(self):
        _, _, builder = _build(_confirm(extra_key="note"))
        assert _types(builder, "confirm") == {"confirmed": "bool", "note": "str"}
        assert _types(builder, "ask") == {"item": "str"}
        for value, op in (("yes", "=="), ("true,false", "in"), ("1", ">=")):
            _, _, builder = _build(_confirm(value, op=op))
            assert _types(builder, "confirm") == {"confirmed": "str"}, (value, op)

    def test_the_type_follows_the_edge_when_it_is_added_or_removed(self):
        _, _, builder = _build(_confirm())
        builder.remove_transition("confirm", "done")
        assert _types(builder, "confirm") == {"confirmed": "str"}

    def test_a_yes_reaches_done_and_the_stored_value_is_a_boolean(self):
        _, _, builder = _build(_confirm())
        llm = ScriptedLLM(
            extraction_data={"item": "pizza", "confirmed": True}, default_response="ok"
        )
        api = API.from_definition(builder.to_dict(), llm_interface=llm)
        cid, _ = api.start_conversation()
        api.converse("a pizza", cid)
        api.converse("yes", cid)
        assert api.get_current_state(cid) == "done"
        assert api.get_data(cid)["confirmed"] is True


class TestThePromptTeachesTheConfirmKey:
    def test_the_fsm_prompt_names_the_key_and_the_gate_and_bans_yes_no_keys(self):
        from fsm_llm.agents.meta_prompts import _TYPE_EXAMPLES

        text = _TYPE_EXAMPLES[ArtifactType.FSM]
        assert "such as confirmed" in text
        assert "{key: confirmed, op: ==, value: true}" in text
        assert "never name a key yes or no" in text
        # D-070: a confirm state is for a task that asks for approval, a result is a reply
        assert "only when the task asks the user to approve or confirm" in text.replace(
            "  ", " "
        )
        assert "not a confirmation state" in text
