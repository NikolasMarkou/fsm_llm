"""The text variables of the shipped file ``patterns/maker_checker.json`` (read by ``Agent``)."""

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


# Moved here with the class that carried it (plan f2de25c6 step 7.1, D-038): the rule binds the file, not a class.
# The rules of `patterns/maker_checker.json` (a JSON file holds no comment, so they live here):
# No early budget: the flag the `check` edge reads counts the turns before this check, so forcing one turn early skips a real check round.
# Checks are counted on state entry (`visits.check`), never by an extraction: a checker that returns null still counts and the cap edge reads that count.
# Re-judge every round; never clear the draft without the `previous_draft` stash (the revise prompt reads it) or anything the forced pass wrote on entry to `check`.
# The judged draft ships: a forced `revise` arrival keeps `draft_output`, so nothing unjudged replaces the reviewed draft.
# The budget's forced pass lands only after a check turn, on the arrival of the following `revise`; no budget edge that skips it and no forcing on entry to `check`.
# `iteration_count` is the length of the mark list `check_turns` taken twice, never `2 * visits.check`: JsonLogic arithmetic gives a float and the prompt shows it.
