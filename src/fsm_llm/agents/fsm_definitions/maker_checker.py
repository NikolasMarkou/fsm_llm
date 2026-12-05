"""The text variables of the shipped file ``patterns/maker_checker.json`` (read by ``MakerCheckerAgent``)."""

from __future__ import annotations

from fsm_llm.agents.constants import ContextKeys, MakerCheckerStates
from fsm_llm.agents.prompts import build_maker_checker_field_instructions

#: The text variable of the file for each prompt ``build_maker_checker_field_instructions`` returns.
_TEXTS = {
    "make_instructions": MakerCheckerStates.MAKE,
    "revise_instructions": MakerCheckerStates.REVISE,
    "feedback_instructions": ContextKeys.CHECKER_FEEDBACK,
    "score_instructions": ContextKeys.QUALITY_SCORE,
    "verdict_instructions": ContextKeys.CHECKER_PASSED,
}


def maker_checker_texts(
    maker_instructions: str, checker_instructions: str
) -> dict[str, str]:
    """The five text variables of the file: the field prompts built around the caller's two texts."""
    fields = build_maker_checker_field_instructions(
        maker_instructions, checker_instructions
    )
    return {name: fields[key] for name, key in _TEXTS.items()}
