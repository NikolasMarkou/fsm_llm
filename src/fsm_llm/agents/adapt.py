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

import json
from typing import Any

from fsm_llm.agents.adapt_subtasks import normalize_operator
from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    ErrorMessages,
    StopReason,
)
from fsm_llm.agents.definitions import AgentConfig, AgentTrace
from fsm_llm.logging import logger
from fsm_llm.tools import ToolRegistry, require_int_limit

from .base import BaseAgent
from .pattern_agent import PatternAgent

#: Set in the final context by `_extract_answer` when the COMBINE reply is the answer; an internal
#: key, so the result's context never shows it.
_COMBINE_SHIPPED = "_adapt_combine_shipped"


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
    _run_output_keys = frozenset(
        {
            ContextKeys.ATTEMPT_RESULT,
            ContextKeys.ATTEMPT_SUCCEEDED,
            ContextKeys.SUBTASKS,
            ContextKeys.SUBTASK_RESULTS,
            ContextKeys.CURRENT_DEPTH,
            # Decides how subtasks run and whether the run succeeds (AND/OR).
            ContextKeys.OPERATOR,
        }
    )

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

    @staticmethod
    def _run_outcome(
        final_context: dict[str, Any],
        trace: AgentTrace,
        extra_answer_keys: list[str] | None,
        execution_evidence_keys: list[str] | None = None,
        judged: bool = False,
        answer_cut_off: bool = False,
        answered: bool = True,
    ) -> tuple[bool, StopReason]:
        """A decomposed run succeeds on its subtasks, never on the combine text: AND needs every
        executed subtask, OR needs one (``StopReason.EVIDENCE``). A forced stop and a run with no executed
        subtask take the base rule, which counts the attempt as the answer only when it was judged a
        success (a failed attempt's text is partial)."""
        entries = ADaPTAgent._subtask_entries(final_context)
        if entries and BaseAgent._forced_stop_reason(final_context) is None:
            oks = [bool(entry.get("success")) for entry in entries]
            operator = normalize_operator(final_context.get(ContextKeys.OPERATOR))
            success = any(oks) if operator == "OR" else all(oks)
            if not success:
                logger.warning(
                    f"ADaPT decomposition failed ({operator}: {sum(oks)}/{len(oks)} "
                    "subtasks succeeded); marking success=False."
                )
                return False, StopReason.NO_RESULT
            # the shipped COMBINE reply was cut at max_tokens (D-004 of plan 0068b055)
            if answer_cut_off:
                return False, StopReason.TRUNCATED
            return True, StopReason.EVIDENCE
        # DECISION plan_2026-05-31_03830272/D-001 [STALE]: do NOT hard-code
        # success=True. A run that looped to the iteration limit without
        # an answer key and without executing a tool is degenerate: apply the
        # _completion_is_real guard so leaked filler is success=False. ADaPT also
        # legitimately completes via a SUCCEEDED attempt (attempt_result, no
        # separate answer key): count attempt_result as an answer key ONLY when
        # attempt_succeeded is true (a FAILED attempt's attempt_result is
        # partial/garbage, not a real completion).
        attempt_keys = (
            [ContextKeys.ATTEMPT_RESULT]
            if final_context.get(ContextKeys.ATTEMPT_SUCCEEDED)
            else None
        )
        return BaseAgent._run_outcome(
            final_context, trace, attempt_keys, answer_cut_off=answer_cut_off
        )

    def _extract_answer(
        self,
        final_context: dict[str, Any],
        responses: list[str],
        extra_keys: list[str] | None = None,
    ) -> str:
        """The answer of the run: the COMBINE reply of a decomposed run, else the attempt, else the
        last reply."""
        entries = self._subtask_entries(final_context)
        if entries:
            # DECISION plan-2026-12-01T144430-bae35b90/D-004
            # A decomposed run ships the COMBINE reply (COMBINE is the one
            # terminal state and speaks in the turn that enters it), at the
            # cost of trusting a model-written synthesis over the verbatim
            # subtask answers. Do NOT drop it for the joined parts when it is
            # non-empty: that made the COMBINE model call dead work. Do NOT ship
            # an extraction envelope or an earlier reply when COMBINE never ran
            # (a run closed from outside): the joined parts ship. See decisions.md D-004.
            if self._forced_stop_reason(final_context) is not StopReason.ENDED:
                if reply := self._last_reply(responses):
                    final_context[_COMBINE_SHIPPED] = True
                    return reply
            parts = [
                str(entry.get("answer")).strip()
                for entry in entries
                if entry.get("success") and str(entry.get("answer") or "").strip()
            ]
            if parts:
                return "\n\n".join(parts)

        # DECISION plan-2026-11-05T134105-5ed71cf2/D-010: any non-empty
        # attempt_result or reply is an answer; no minimum length ("Paris",
        # "42" shipped the failure sentence). The envelope skip below stays.
        attempt_result = final_context.get(ContextKeys.ATTEMPT_RESULT)
        if not entries and isinstance(attempt_result, str) and attempt_result.strip():
            return attempt_result
        return self._last_reply(responses) or ErrorMessages.NO_ANSWER

    def _answer_was_cut_off(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> bool:
        """A cut of the last reply counts for a decomposed run only when that COMBINE reply shipped
        (``_extract_answer`` marks it): the joined subtask answers are whole."""
        if self._subtask_entries(final_context) and not final_context.get(
            _COMBINE_SHIPPED
        ):
            return False
        return super()._answer_was_cut_off(final_context, extra_answer_keys)

    def _answer_source_keys(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> list[str] | None:
        """Where ``_extract_answer`` reads this run's answer (see the base)."""
        if self._subtask_entries(final_context):
            # A decomposed run's answer is the COMBINE reply; the sub-runs flag their own cut-offs.
            return None
        attempt_result = final_context.get(ContextKeys.ATTEMPT_RESULT)
        if isinstance(attempt_result, str) and attempt_result.strip():
            return [ContextKeys.ATTEMPT_RESULT]
        return None

    @staticmethod
    def _subtask_entries(final_context: dict[str, Any]) -> list[dict[str, Any]]:
        """The executed subtask entries of a decomposed run ([] if none ran)."""
        entries = final_context.get(ContextKeys.SUBTASK_RESULTS)
        if not isinstance(entries, list):
            return []
        return [entry for entry in entries if isinstance(entry, dict)]

    @classmethod
    def _last_reply(cls, responses: list[str]) -> str | None:
        """The last non-empty reply that is not the bulk-extraction envelope."""
        for response in reversed(responses):
            if (
                response
                and response.strip()
                and not cls._is_extraction_envelope(response)
            ):
                return response.strip()
        return None

    @staticmethod
    def _is_extraction_envelope(text: str) -> bool:
        """True if *text* is the raw bulk-extraction envelope (internal plumbing).

        Matches only a JSON object carrying the internal ``extracted_data`` key:
        prose that merely mentions the word is unaffected. Tolerates a single
        ```` ```json ```` code fence.
        """
        # DECISION plan_2026-05-31_03830272/D-001 [STALE]: skip responses that are the
        # raw bulk-extraction envelope ({"extracted_data": ...}). On weak models
        # that internal Pass-2 JSON can be the last response; returning it leaks
        # plumbing as the user-facing answer (the adapt JSON-leak bug).
        s = text.strip()
        if s.startswith("```"):
            s = s[3:]
            if s[:4].lower() == "json":
                s = s[4:]
            if s.endswith("```"):
                s = s[:-3]
            s = s.strip()
        if not (s.startswith("{") and s.endswith("}")):
            return False
        try:
            obj = json.loads(s)
        except (ValueError, TypeError):
            return False
        return isinstance(obj, dict) and "extracted_data" in obj
