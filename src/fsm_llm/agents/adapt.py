"""
ADaPTAgent: Adaptive Decomposition and Planning for Tasks.

Attempts the task directly first and decomposes it only when the attempt falls short; the recursion is
bounded by ``max_depth``.

The machine is the graph template ``patterns/adapt.json`` run by ``PatternAgent``: attempt -> assess ->
combine | decompose -> run_subtasks -> combine. The ``run_subtasks`` state applies the private tool
``adapt_subtasks`` (``adapt_subtasks``), which runs each subtask through a copy of this agent one level
down; the error a subtask ends the run with is re-raised by the ``after_run`` hook
``agents.raise_run_ending_error``. No handler is bound. What this class adds to the file is the answer and
the verdict of a decomposed run.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.agents.constants import (
    Defaults,
)
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.logging import logger
from fsm_llm.tools import ToolRegistry, require_int_limit

from .pattern_agent import PatternAgent
from .pattern_inputs import PATTERN_RUN_OUTPUTS
from .pattern_judges import (
    adapt_answer,
    adapt_cut_off_applies,
    adapt_outcome,
    adapt_source_keys,
    is_extraction_envelope,
    last_reply,
    subtask_entries,
)


# The rules of `patterns/adapt.json`, which carries no comment (`test_adapt.py` and `test_pattern_shapes.py`
# hold them). Do NOT edit the file so that one stops holding:
# DECISION plan-2026-09-29T103145-06a5ec0a/D-053
# `subtasks` is a `list` field and `operator` an optional `str` one, each with a narrowed `context_keys`;
# core's auto-minted `any` configs (the whole context) are not used. Do NOT type `subtasks` `any`: the
# subtask round needs a list, and `list` also parses a JSON-string list.
# DECISION plan-2026-09-29T103145-06a5ec0a/D-057
# `attempt_result` is `str`, not the artifact type `any`: an attempt is a short direct answer that the
# answer path reads only as a str (`_extract_answer`). Do NOT widen it to `any` for symmetry: a native
# object would then never reach the answer.
# DECISION plan-2026-09-30T062855-07ad3f8c/D-036
# `attempt`, `assess` and `decompose` make no state-level bulk call. The typed fields are every key the
# run reads; a bulk call was the one channel through which a model reply could write any unset key
# (`final_answer` included, which the answer prefers). Do NOT add bulk instructions back as a second
# chance for a null field: a null takes the state's unconditional edge (3e4eb3e5/D-002 below).
# DECISION plan-2026-11-06T093029-0068b055/D-013
# `attempt`, `assess`, `decompose` and `run_subtasks` are silent (no `response_instructions`); only
# `combine` speaks. Do NOT re-add narration to an intermediate state: a silent state makes no model
# call, the `attempt_result` the judges read is in `<current_context>`, and narration written BEFORE
# `attempt_succeeded` is judged could only bias the verdict.
# DECISION plan-2026-09-24T045559-3e4eb3e5/D-002
# `assess` and `decompose` each end in an unconditional lowest-priority edge to `combine`. Do NOT remove
# or gate them: a missing `attempt_succeeded` or `subtasks` would BLOCK the state, and no limiter runs on
# a BLOCKED turn, so the run would burn the step ceiling. An unjudged attempt takes the best-effort path.
class ADaPTAgent(PatternAgent):
    """
    ADaPT agent: attempt first, decompose recursively only on failure.

    ADaPT executes no tool. ``tools`` is accepted and stored (frozen examples
    pass it) but is reserved, as ``OrchestratorAgent(tools=)`` is: no prompt
    names a tool, none is run, ``AgentResult.tools_used`` stays empty and the
    agent always logs as LLM-only.

    Usage::

        agent = ADaPTAgent(max_depth=3)
        result = agent.run("Explain how neural networks learn")
        print(result.answer)
    """

    # Host objects an executable of this pattern reads when the run supplies them (D-018).
    optional_callables = ("tools",)

    # Run outputs caller context may not seed (D-052 of plan 06a5ec0a).
    _run_output_keys = PATTERN_RUN_OUTPUTS["adapt"]

    def __init__(
        self,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        max_depth: int = Defaults.MAX_DECOMPOSITION_DEPTH,
        **api_kwargs: Any,
    ) -> None:
        max_depth = require_int_limit("max_depth", max_depth, minimum=0)
        from .pattern_files import load_envelope  # lazy: reads the file

        super().__init__(
            load_envelope("adapt"),
            config=config,
            options={"max_depth": max_depth},
            **api_kwargs,
        )
        # DECISION plan-2026-11-06T093029-0068b055/D-007
        # ADaPT has no tool executor, so `tools` is stored but never advertised
        # to the model, never given to the file and never run. Do NOT
        # re-advertise tools the agent cannot run (the prompt used to say
        # "Available tools" next to "from your own knowledge"), and do NOT add
        # an executor without a live-model check (carried as F-AP-16b). The file has no
        # tools option or parameter either (plan-2026-11-06T093029-0068b055/D-017).
        self.tools = tools
        self.max_depth = max_depth

        logger.info(
            f"ADaPTAgent started in LLM-only mode (executes no tool), "
            f"max_depth={max_depth}, model={self.config.model}"
        )

    def _try_parse_structured_output(
        self, answer: str, context: dict[str, Any] | None = None
    ) -> Any:
        """The schema is for the run's answer; a subtask's goes to its parent."""
        if self._options.get("depth"):
            return None
        return super()._try_parse_structured_output(answer, context)

    # The answer and verdict rules are the table of ``pattern_judges`` (``Agent`` reads it too).
    _run_outcome = staticmethod(adapt_outcome)
    _subtask_entries = staticmethod(subtask_entries)
    _is_extraction_envelope = staticmethod(is_extraction_envelope)

    def _extract_answer(
        self,
        final_context: dict[str, Any],
        responses: list[str],
        extra_keys: list[str] | None = None,
    ) -> str:
        """The answer of the run (``pattern_judges.adapt_answer``)."""
        return adapt_answer(final_context, responses)

    def _answer_was_cut_off(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> bool:
        """A cut of the last reply counts for a decomposed run only when that COMBINE reply shipped
        (``_extract_answer`` marks it): the joined subtask answers are whole."""
        if not adapt_cut_off_applies(final_context):
            return False
        return super()._answer_was_cut_off(final_context, extra_answer_keys)

    def _answer_source_keys(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> list[str] | None:
        """Where ``_extract_answer`` reads this run's answer (see the base)."""
        return adapt_source_keys(final_context)

    @classmethod
    def _last_reply(cls, responses: list[str]) -> str | None:
        """The last non-empty reply that is not the bulk-extraction envelope."""
        return last_reply(responses)
