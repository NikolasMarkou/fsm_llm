"""The text variables of the shipped file ``patterns/debate.json`` (read by ``DebateAgent``)."""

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
