"""
MakerCheckerAgent: two-persona quality loop agent implementation.

The maker creates content and the checker critiques it. The loop
continues until the checker approves or maximum revisions are reached.

The machine is the graph template ``patterns/maker_checker.json`` run by the graph mode of
``PatternAgent`` (plan 791517ca step 4): no handler. The counters, the redraft stash and the trace are
``set`` fields of its states, the cap and the budget are edges of ``check``, and a check that spent the
budget makes the following ``revise`` arrival keep the judged draft and record the forced pass. The
rules the removed handlers held are the notes above ``MakerCheckerAgent``; the document must keep them.
"""

from __future__ import annotations

from typing import Any, ClassVar

from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.fsm_definitions.maker_checker import maker_checker_texts
from fsm_llm.tools import require_int_limit

from .definitions import AgentConfig
from .pattern_agent import PatternAgent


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
class MakerCheckerAgent(PatternAgent):
    """
    Agent that uses a maker-checker pattern for quality assurance.

    The maker persona generates or revises content, and the checker
    persona evaluates it against quality criteria. The loop continues
    until the checker approves or max revisions are reached.

    Trust: ``maker_instructions`` and ``checker_instructions`` are
    developer-authored text interpolated unsanitized into the generated FSM's
    prompts, like an FSM's own ``persona``. Do not pass raw end-user input;
    put user-supplied content in the ``task`` instead.

    Usage::

        agent = MakerCheckerAgent(
            maker_instructions="Write a professional email apologizing for a delay",
            checker_instructions=(
                "Check for: professional tone, clear apology, "
                "concrete next steps, appropriate length"
            ),
            max_revisions=3,
            quality_threshold=0.7,
        )
        result = agent.run("Write an apology email to a client about a project delay")
        print(result.answer)
    """

    # No `tools` argument: `create_agent` raises for tools given to this pattern (`accepts_tools`).
    takes_tools: ClassVar[bool] = False

    # Run outputs caller context may not seed (D-052 of plan 06a5ec0a).
    _run_output_keys = frozenset(
        {
            ContextKeys.DRAFT_OUTPUT,
            ContextKeys.CHECKER_FEEDBACK,
            ContextKeys.CHECKER_PASSED,
            ContextKeys.QUALITY_SCORE,
            ContextKeys.REVISION_COUNT,
            ContextKeys.PREVIOUS_DRAFT,
        }
    )

    def __init__(
        self,
        maker_instructions: str,
        checker_instructions: str,
        config: AgentConfig | None = None,
        max_revisions: int = Defaults.MAX_REVISIONS,
        quality_threshold: float = Defaults.QUALITY_THRESHOLD,
        **api_kwargs: Any,
    ) -> None:
        """
        Initialize a Maker-Checker agent.

        :param maker_instructions: What the maker should produce
        :param checker_instructions: What the checker should evaluate
        :param config: Agent configuration (defaults to AgentConfig())
        :param max_revisions: Bound on the number of CHECKS, not of revisions: the count is bumped on
            every entry to ``check``, the first check of the initial draft included, and the loop
            ends at ``count >= max_revisions``, so at most ``max_revisions - 1`` revisions run and
            0 and 1 behave the same (the first check ends the loop)
        :param quality_threshold: Minimum quality score to pass (0.0-1.0)
        :param api_kwargs: Additional kwargs passed to fsm_llm.API
        """
        max_revisions = require_int_limit("max_revisions", max_revisions, minimum=0)
        from .pattern_files import load_envelope  # lazy: reads the file

        super().__init__(
            load_envelope("maker_checker"),
            config=config,
            options={
                "cap": True,
                "max_revisions": max_revisions,
                "quality_threshold": quality_threshold,
            },
            **api_kwargs,
        )
        self.maker_instructions = maker_instructions
        self.checker_instructions = checker_instructions
        self.max_revisions = max_revisions
        self.quality_threshold = quality_threshold

    def _text_variables(self) -> dict[str, str]:
        """The field prompts built around the two instruction texts (read at run time)."""
        return maker_checker_texts(self.maker_instructions, self.checker_instructions)
