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
#
# DECISION plan-2026-09-24T045559-3e4eb3e5/D-014: no early budget. The flag the `check` edge reads
# counts the turns BEFORE this check; forcing one turn early skips a real check round (at
# max_iterations=2 the checker never judges at all).
#
# DECISION plan-2026-11-05T134105-5ed71cf2/D-009: the checks are counted on state ENTRY
# (`visits.check`), never by an extraction: a checker that returns null for the score and the
# verdict still counts, and the cap edge reads that count.
#
# DECISION plan-2026-09-24T045559-3e4eb3e5/D-013: re-judge every round. Entering `revise` moves the
# draft to `previous_draft` and clears the verdict and the score; entering `check` clears the consumed
# feedback and restores a draft the revision did not write. Do NOT clear the draft without the stash
# (the revise prompt reads it) and do NOT clear anything the forced pass wrote on entry to `check`.
#
# DECISION plan-2026-09-24T045559-3e4eb3e5/D-017: the judged draft ships. A forced `revise` arrival
# keeps `draft_output`, so no redraft is asked for and nothing unjudged replaces the reviewed draft.
#
# DECISION plan-2026-09-24T091842-c1d5bfbc/D-007: the budget's forced pass lands only after a check
# turn: it is applied on the arrival of the `revise` that follows the check. Do NOT add a budget edge
# that skips that arrival and do NOT force on entry to `check`.
#
# DECISION plan-2026-12-07T050529-791517ca/D-008: `iteration_count` is the length of the mark list
# `check_turns` taken twice. Do NOT write it as `2 * visits.check`: JsonLogic arithmetic gives a float,
# and the closing prompt shows the number (the request bytes and `trace.total_iterations` move).
