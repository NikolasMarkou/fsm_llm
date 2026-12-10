"""The text variables of the shipped file ``patterns/debate.json`` (read by ``Agent``)."""

from __future__ import annotations

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.prompts import build_debate_field_instructions

#: The text variable of the file for each prompt ``build_debate_field_instructions`` returns.
_TEXTS = {
    "proposition_instructions": ContextKeys.PROPOSITION,
    "critique_instructions": ContextKeys.CRITIQUE,
    "counter_instructions": ContextKeys.COUNTER_ARGUMENT,
    "verdict_instructions": ContextKeys.JUDGE_VERDICT,
    "consensus_instructions": ContextKeys.CONSENSUS_REACHED,
}

#: The personas a debate runs with when the caller names none.
DEFAULT_PROPOSER_PERSONA = (
    "You are a constructive advocate who builds strong, well-reasoned arguments. "
    "Present your position clearly with supporting evidence."
)
DEFAULT_CRITIC_PERSONA = (
    "You are a rigorous critic who identifies weaknesses and gaps in arguments. "
    "Be fair but thorough in your analysis."
)
DEFAULT_JUDGE_PERSONA = (
    "You are an impartial judge who evaluates the quality of arguments. "
    "Determine whether a consensus has been reached or another round is needed."
)

#: The persona of the FSM when the proposer has none (the proposer persona starts the debate).
_DEFAULT_FSM_PERSONA = (
    "You are a thoughtful AI that explores questions through structured debate. "
    "Multiple perspectives are considered to arrive at the best answer."
)


def debate_texts(
    proposer_persona: str, critic_persona: str, judge_persona: str, max_rounds: int
) -> dict[str, str]:
    """The six text variables of the file: the FSM persona and the field prompts around the personas."""
    fields = build_debate_field_instructions(
        proposer_persona, critic_persona, judge_persona, max_rounds
    )
    return {
        "debate_persona": proposer_persona or _DEFAULT_FSM_PERSONA,
        **{name: fields[key] for name, key in _TEXTS.items()},
    }


# Moved here with the class that carried it (plan f2de25c6 step 7.1, D-038): the rule binds the file, not a class.
# The rules of `patterns/debate.json` (a JSON file holds no comment, so they live here):
#
# DECISION plan-2026-09-24T091842-c1d5bfbc/D-009: `consensus_reached` and the round fields are cleared
# on the arrival of `propose`, entered again only from `record`: never seed them (core extracts a field
# only while it is unset) and never clear them on entry to `judge` (that erases a forced verdict,
# plan-2026-09-24T045559-3e4eb3e5/D-013).
#
# DECISION plan-2026-12-08T020008-45124f77/D-004: they are the `clear` of `propose`. Do NOT clear them
# with `set` to null in `record`: a `set` key counts as produced, so the event log wrote a false
# `extraction/miss` each round. Do NOT move the `clear` to `record` either: it runs before `set` and
# would empty the round record.
#
# The round number is `visits.propose`, so a judge that
# extracts null still counts the round, and the cap edge of `judge` reads it.
#
# DECISION plan-2026-11-05T134105-5ed71cf2/D-009: a round is recorded in `debate_rounds` where it ends
# (the arrival of `record`, or of `conclude`), whatever the judge extracted. Do not record it from a
# state that runs only when an extraction succeeded.
#
# DECISION plan-2026-09-29T103145-06a5ec0a/D-051: `proposition` is the success key and `propose` clears
# it every round, so `conclude` restores the last recorded one that is not empty after `strip()` (the
# entry of the last round keeps its own blank one); a `conclude` the judge did not reach by its own
# `consensus_reached` is a forced pass, not a success. The document has no trim: do NOT test for a
# blank in JsonLogic, the `position` state asks `debate_position`, before `judge` (between `judge` and
# `conclude` it would split the closing turn and drop the judge's fields from the reply).
#
# DECISION plan-2026-12-07T050529-791517ca/D-009: `record` is a state of its own. Do NOT fold its
# `set` into `propose` to save the step: the first arrival of `propose` has no round keys, so the
# data-flow check of the shipped file reports an error for each one. `iteration_count` is four turns a
# round, taken as a list length (D-008): arithmetic gives a float and the closing prompt shows it.
#
# DECISION plan-2026-09-29T103145-06a5ec0a/D-036
# The answer is the terminal conclude reply, NOT a context key: do
# NOT pass the round keys (or judge_verdict, PAT-03) as
# extra_answer_keys, which the base lookup prefers to the reply.
# ``proposition`` is the success key only, so a debate that
# produced no proposition reports success=False (a reply argued
# from nothing is no result). Both live in the run block of
# patterns/debate.json (no ``answer_keys``, ``success_keys`` proposition).
