"""A yes/no field of a state reached by a transition is not settled by the message
that caused the transition (plan 276ef57a, step 24).

Live (27b, a hand FSM and a synthesised one): entering ``confirm`` the pipeline
asks the new state's fields what the SAME message holds for them; the model read
"a large pizza" as "the order is not confirmed" and wrote ``confirmed = False`` at
0.95, and the next turn's skip-if-set rule then never asked the question again,
so the user's "yes" changed nothing. The cause is the per-field prompt: a bool
field told the model to "only set null if the information is completely absent",
and a silent message looked like a "no". The fix is one sentence for a bool field
in a message prompt.

The model is not run here: ``_ObedientModel`` answers a message that does not
answer the question with ``False`` unless the prompt says that is null, which is
what the 27b did before and after the sentence (live records in the plan).
"""

from __future__ import annotations

from fsm_llm import API
from fsm_llm.context.layout import FieldExtractionPromptBuilder
from fsm_llm.core.definitions import (
    FieldExtractionConfig,
    FieldExtractionRequest,
    FieldExtractionResponse,
)
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm.test_prompts_unit import _make_instance

_HINT = "A message that does not answer the question at all is null, never false."

_CONFIRM_FSM = {
    "name": "HandConfirm",
    "description": "Collect an item, then ask the user to confirm it.",
    "initial_state": "ask_item",
    "states": {
        "ask_item": {
            "id": "ask_item",
            "description": "Ask the item",
            "conversation": {
                "purpose": "Learn the item",
                "response_instructions": "Ask which item.",
                "field_extractions": [
                    {"field_name": "item", "extraction_instructions": "The item"}
                ],
            },
            "transitions": [
                {
                    "target_state": "confirm",
                    "description": "Item known",
                    "priority": 1,
                    "conditions": [
                        {"description": "item", "requires_context_keys": ["item"]}
                    ],
                }
            ],
        },
        "confirm": {
            "id": "confirm",
            "description": "Confirm the order",
            "conversation": {
                "purpose": "Get a yes or no",
                "response_instructions": "Read {item} back and ask for a yes or no.",
                "field_extractions": [
                    {
                        "field_name": "confirmed",
                        "field_type": "bool",
                        "extraction_instructions": "Whether the user confirmed the order",
                    }
                ],
            },
            "transitions": [
                {
                    "target_state": "done",
                    "description": "Confirmed",
                    "priority": 1,
                    "conditions": [
                        {
                            "description": "yes",
                            "requires_context_keys": ["confirmed"],
                            "logic": {"==": [{"var": "confirmed"}, True]},
                        }
                    ],
                },
                {
                    "target_state": "ask_item",
                    "description": "Declined",
                    "priority": 2,
                    "conditions": [
                        {
                            "description": "no",
                            "requires_context_keys": ["confirmed"],
                            "logic": {"==": [{"var": "confirmed"}, False]},
                        }
                    ],
                },
            ],
        },
        "done": {
            "id": "done",
            "description": "Placed",
            "conversation": {
                "purpose": "Close",
                "response_instructions": "Say goodbye.",
            },
        },
    },
}


def _prompt(field_type: str, user_message: str | None = "a large pizza") -> str:
    return FieldExtractionPromptBuilder().build_field_extraction_prompt(
        instance=_make_instance(current_state="confirm"),
        field_config=FieldExtractionConfig(
            field_name="confirmed",
            field_type=field_type,
            extraction_instructions="Whether the user confirmed the order",
        ),
        user_message=user_message,
    )


class TestBoolFieldPrompt:
    def test_a_bool_message_prompt_says_silence_is_null(self):
        assert _prompt("bool").endswith(_HINT)


class _ObedientModel(ScriptedLLM):
    """A model that reads a silent message as ``False`` unless the prompt says null."""

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        self.call_history.append(("extract_field", request))
        message = request.user_message.lower()
        value: object = None
        if request.field_name == "item":
            value = message
        elif "yes" in message:
            value = True
        elif message.startswith("no") or "not yet" in message:
            value = False
        elif _HINT not in request.system_prompt:
            value = False  # silence read as a refusal: the 27b before the sentence
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=0.95 if value is not None else 0.0,
            reasoning="obedient model",
            is_valid=value is not None,
        )


def _run(answer: str) -> tuple[API, str, str]:
    llm = _ObedientModel(extraction_data={}, default_response="ok")
    api = API.from_definition(_CONFIRM_FSM, llm_interface=llm)
    cid, _ = api.start_conversation()
    api.converse("a large pizza", cid)
    assert api.get_current_state(cid) == "confirm"
    arrival = api.get_data(cid).get("confirmed")
    api.converse(answer, cid)
    return api, cid, arrival
