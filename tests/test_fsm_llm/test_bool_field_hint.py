"""A yes/no field of a state reached by a transition is not settled by the message
that caused the transition.

Live (27b, a hand FSM and a synthesised one): entering ``confirm`` the pipeline
asks the new state's fields what the SAME message holds for them; the model read
"a large pizza" as "the order is not confirmed" and wrote ``confirmed = False`` at
0.95, and the next turn's skip-if-set rule then never asked the question again,
so the user's "yes" changed nothing. The cause is the per-field prompt: a bool
field told the model to "only set null if the information is completely absent",
and a silent message looked like a "no". The fix is one sentence for a bool field
in a message prompt.
"""

from __future__ import annotations

from fsm_llm.context.layout import FieldExtractionPromptBuilder
from fsm_llm.core.definitions import (
    FieldExtractionConfig,
)
from tests.test_fsm_llm.test_prompts_unit import _make_instance

_HINT = "A message that does not answer the question at all is null, never false."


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
