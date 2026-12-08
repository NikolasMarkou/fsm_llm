"""
DebateAgent -- Multi-perspective quality improvement through structured debate.

Implements a propose -> critique -> counter -> judge loop with
configurable personas and round limits.

The machine is the graph template ``patterns/debate.json`` run by the graph mode of ``PatternAgent``:
no handler. The round record, the restored position, the round number and the forced pass are ``set``
fields of its states and the round cap is the edge of ``judge``. Which earlier round holds the position
is told by the private primitive ``debate_position`` (``pattern_callables``). The rules of the document
are the notes above ``DebateAgent``; it must keep them.
"""

from __future__ import annotations

from typing import Any, ClassVar

from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.fsm_definitions.debate import debate_texts
from fsm_llm.tools import require_int_limit

from .definitions import AgentConfig
from .pattern_agent import PatternAgent

_DEFAULT_PROPOSER_PERSONA = (
    "You are a constructive advocate who builds strong, well-reasoned arguments. "
    "Present your position clearly with supporting evidence."
)

_DEFAULT_CRITIC_PERSONA = (
    "You are a rigorous critic who identifies weaknesses and gaps in arguments. "
    "Be fair but thorough in your analysis."
)

_DEFAULT_JUDGE_PERSONA = (
    "You are an impartial judge who evaluates the quality of arguments. "
    "Determine whether a consensus has been reached or another round is needed."
)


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
class DebateAgent(PatternAgent):
    """
    Debate agent that improves answer quality through structured argumentation.

    Three personas (proposer, critic, judge) engage in multi-round debate
    to refine the answer. The judge decides when consensus is reached or
    the maximum number of rounds has been exhausted.

    Trust: ``proposer_persona``, ``critic_persona`` and ``judge_persona`` are
    developer-authored text interpolated unsanitized into the generated FSM's
    prompts, like an FSM's own ``persona``. Do not pass raw end-user input;
    put user-supplied content in the ``task`` instead.

    Usage::

        from fsm_llm.agents import DebateAgent

        agent = DebateAgent(num_rounds=3)
        result = agent.run("Should cities ban cars from their centers?")
        print(result.answer)
    """

    # No `tools` argument: `create_agent` raises for tools given to this pattern (`accepts_tools`).
    takes_tools: ClassVar[bool] = False

    # Run outputs caller context may not seed (D-052 of plan 06a5ec0a).
    _run_output_keys = frozenset(
        {
            ContextKeys.PROPOSITION,
            ContextKeys.CRITIQUE,
            ContextKeys.COUNTER_ARGUMENT,
            ContextKeys.JUDGE_VERDICT,
            ContextKeys.CONSENSUS_REACHED,
            ContextKeys.DEBATE_ROUNDS,
            ContextKeys.CURRENT_ROUND,
        }
    )

    def __init__(
        self,
        config: AgentConfig | None = None,
        num_rounds: int = Defaults.MAX_DEBATE_ROUNDS,
        proposer_persona: str = "",
        critic_persona: str = "",
        judge_persona: str = "",
        **api_kwargs: Any,
    ) -> None:
        """
        Initialize a debate agent.

        :param config: Agent configuration (defaults to AgentConfig())
        :param num_rounds: Maximum number of debate rounds
        :param proposer_persona: Persona for the proposer/counter role
        :param critic_persona: Persona for the critic role
        :param judge_persona: Persona for the judge role
        :param api_kwargs: Additional kwargs passed to fsm_llm.API
        """
        # DECISION plan-2026-11-06T093029-0068b055/D-008 (12.8): refuse, never
        # clamp. ``max(1, num_rounds)`` made 0, -3 and every typo a silent 1.
        num_rounds = require_int_limit("num_rounds", num_rounds, minimum=1)
        from .pattern_files import load_envelope  # lazy: reads the file

        super().__init__(
            load_envelope("debate"),
            config=config,
            options={"max_rounds": num_rounds},
            **api_kwargs,
        )
        self.num_rounds = num_rounds
        self.proposer_persona = proposer_persona or _DEFAULT_PROPOSER_PERSONA
        self.critic_persona = critic_persona or _DEFAULT_CRITIC_PERSONA
        self.judge_persona = judge_persona or _DEFAULT_JUDGE_PERSONA

    def _text_variables(self) -> dict[str, str]:
        """The persona and the field prompts around the three personas (read at run time)."""
        return debate_texts(
            self.proposer_persona,
            self.critic_persona,
            self.judge_persona,
            self.num_rounds,
        )

    # DECISION plan-2026-09-29T103145-06a5ec0a/D-036
    # The answer is the terminal conclude reply, NOT a context key: do
    # NOT pass the round keys (or judge_verdict, PAT-03) as
    # extra_answer_keys, which the base lookup prefers to the reply.
    # ``proposition`` is the success key only, so a debate that
    # produced no proposition reports success=False (a reply argued
    # from nothing is no result). Both live in the run block of
    # patterns/debate.json (no ``answer_keys``, ``success_keys`` proposition).
    def _budget_kwargs(self) -> dict[str, Any]:
        """The turns of a run are rounds: the step ceiling is ``step_budget * num_rounds`` plus the
        graph margin, whatever ``config.max_iterations`` says."""
        return {"max_iterations": self.num_rounds}
