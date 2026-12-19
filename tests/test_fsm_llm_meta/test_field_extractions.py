"""A built FSM carries its extraction text as one ``field_extractions`` entry per key (plan 276ef57a step 12, D-044).

Every behaviour row here fails on the parent commit: there ``add_state`` wrote the model's text as the
state-level ``extraction_instructions``, which starts the engine's additive bulk pass, and that pass mints
keys no state declares (15 of 15 live builds) and a second copy of each value (12 of 15).
"""

from __future__ import annotations

import json
from typing import Any

from fsm_llm import API
from fsm_llm.meta.builder import assembly
from fsm_llm.meta.builder.specs import _FSMSpec
from fsm_llm.meta.builders import FSMArtifactBuilder
from fsm_llm.meta.definitions import ArtifactType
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
        assembly._assemble_fsm(_FSMSpec.model_validate(json.loads(text)), builder, None)
    return outcome, errors, builder


class TestTheEmittedShape:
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
