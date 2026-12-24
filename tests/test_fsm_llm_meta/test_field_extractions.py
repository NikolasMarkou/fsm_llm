"""A built FSM carries its extraction text as one ``field_extractions`` entry per key."""

from __future__ import annotations

import json
from typing import Any

from fsm_llm.meta.builder import assembly
from fsm_llm.meta.builder.specs import _FSMSpec
from fsm_llm.meta.builders.fsm import _FsmDocument
from fsm_llm.meta.definitions import ArtifactType

from .conftest import assemble_reply

NULL = "If the message answers a different question, the value is null."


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


def _build(text: str) -> tuple[str, list[str], _FsmDocument]:
    """The outcome and errors of the real assembly, and the builder the same reply fills."""
    outcome, errors, _ = assemble_reply(ArtifactType.FSM, text)
    builder = _FsmDocument()
    if outcome != "malformed":
        assembly._assemble_fsm(_FSMSpec.model_validate(json.loads(text)), builder, None)
    return outcome, errors, builder


class TestTheEmittedShape:
    def test_the_null_sentence_is_added_after_the_models_own_clause_and_never_twice(
        self,
    ):
        """A model copies the clause into its own text (so the code skips it), and the
        sentence still has to reach the entry, with a full stop before it.
        """
        own = (
            "Extract the reason as reason, only if the user states it in this message; "
            "otherwise leave it unset"
        )
        _, _, copied = _build(_two_states(own))
        for e in copied.states["ask"]["conversation"]["field_extractions"]:
            text = e["extraction_instructions"]
            assert text.endswith(f"leave it unset. {NULL}"), text
            assert text.count("only if the user states it") == 1
        for written in (NULL, NULL.replace("a different", "A Different")):
            _, _, said = _build(_two_states(f"Extract the day. {written}"))
            for e in said.states["ask"]["conversation"]["field_extractions"]:
                assert (
                    e["extraction_instructions"].lower().count("different question")
                    == 1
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


def _types(builder: _FsmDocument, state: str) -> dict[str, str]:
    entries = builder.to_dict()["states"][state]["conversation"]["field_extractions"]
    return {e["field_name"]: e["field_type"] for e in entries}


def test_a_key_an_edge_compares_with_true_or_false_is_a_bool():
    """Typed ``str`` the model wrote "yes" and the gate ``== true`` never passed."""
    for value, op in (("true", "=="), ("false", "=="), ("true", "!="), ("False", "==")):
        outcome, errors, builder = _build(_confirm(value, op=op, extra_key="note"))
        assert (outcome, errors) == ("valid", [])
        assert _types(builder, "confirm") == {"confirmed": "bool", "note": "str"}
    for value, op in (("yes", "=="), ("true,false", "in"), ("1", ">=")):
        _, _, builder = _build(_confirm(value, op=op))
        assert _types(builder, "confirm") == {"confirmed": "str"}, (value, op)
