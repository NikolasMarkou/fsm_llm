"""The answer and verdict rules two patterns add to the standard outcome (``prompt_chain`` and ``adapt``).

The standard outcome rule is ``agents.outcome.OutcomeMixin`` (its ``_run_outcome`` is the one success rule). A pattern
whose answer is not "the first answer key with text, else the last reply" says so here, once, and both the
class of the pattern (``PromptChainAgent``, ``ADaPTAgent``) and ``agents.agent.Agent`` read it (plan f2de25c6
steps 3.3 and 3.4: the table is shared, never copied).

Interface contract:

- ``chain_answer(base, final_context, responses)``: the last chain step result with text, else *base* (the
  standard rule). ``chain_source_keys(final_context)``: where that answer is read from (``[chain_step_result]``
  or ``None`` for a reply).
- ``subtask_entries(final_context)``, ``adapt_answer(final_context, responses)``,
  ``adapt_source_keys(final_context)``, ``adapt_cut_off_applies(final_context)`` and ``adapt_outcome(...)``:
  the answer, the answer source, whether a cut reply counts and the success rule of a decomposed run
  (``ADaPTAgent`` and its sub-runs). ``COMBINE_SHIPPED`` is the internal key ``adapt_answer`` sets in the
  final context when the COMBINE reply is the answer.
- ``native_clean(final_context)`` and ``native_answer(final_context)``: the one pass over the final context of a
  ``native_fc`` run before it is judged (the forced reply and a model reply that holds calls are removed, the carried
  trace becomes ``agent_trace``, the carried cut-off record of the answering turn becomes the run's, and the graph's
  own keys leave the result) and the answer it carries (``""`` if none: every state is silent).
- ``JudgedOutcome``: the ``OutcomeMixin`` of ``Agent``, whose answer methods read the pattern id of
  ``self.envelope`` and apply the rules above; every other pattern keeps the standard rule. Never raises.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from fsm_llm.agents.adapt_subtasks import normalize_operator
from fsm_llm.agents.constants import (
    ContextKeys,
    ErrorMessages,
    NativeFCContextKeys,
    StopReason,
)
from fsm_llm.agents.definitions import AgentTrace
from fsm_llm.agents.outcome import OutcomeMixin
from fsm_llm.agents.recording import artifact_text
from fsm_llm.core.definitions import CONTEXT_KEY_CUT_OFF, DEFAULT_CALL_RESULT_KEY
from fsm_llm.logging import logger

__all__ = [
    "COMBINE_SHIPPED",
    "JudgedOutcome",
    "adapt_answer",
    "adapt_cut_off_applies",
    "adapt_outcome",
    "adapt_source_keys",
    "chain_answer",
    "chain_source_keys",
    "is_extraction_envelope",
    "last_reply",
    "native_answer",
    "native_clean",
    "subtask_entries",
]

#: Set in the final context by ``adapt_answer`` when the COMBINE reply is the answer; an internal key, so the
#: result's context never shows it.
COMBINE_SHIPPED = "_adapt_combine_shipped"

_Base = Callable[..., str]


def chain_answer(
    base: _Base, final_context: dict[str, Any], responses: list[str]
) -> str:
    """The last chain step result, else the last non-empty reply (*base* is the standard rule)."""
    # DECISION plan-2026-11-05T134105-5ed71cf2/D-010: any non-empty last
    # result or reply is the answer. Do NOT re-add a minimum length: it
    # dropped "Paris"/"42" and shipped the failure sentence as success.
    chain_results = final_context.get(ContextKeys.CHAIN_RESULTS, [])
    last = artifact_text(chain_results[-1]).strip() if chain_results else ""
    return last or base(final_context, responses)


def chain_source_keys(final_context: dict[str, Any]) -> list[str] | None:
    """Where ``chain_answer`` reads the answer: the step result key, or ``None`` for a reply."""
    chain_results = final_context.get(ContextKeys.CHAIN_RESULTS, [])
    if chain_results and artifact_text(chain_results[-1]).strip():
        return [ContextKeys.CHAIN_STEP_RESULT]
    return None


def subtask_entries(final_context: dict[str, Any]) -> list[dict[str, Any]]:
    """The executed subtask entries of a decomposed run ([] if none ran)."""
    entries = final_context.get(ContextKeys.SUBTASK_RESULTS)
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def is_extraction_envelope(text: str) -> bool:
    """True if *text* is the raw bulk-extraction envelope (internal plumbing).

    Matches only a JSON object carrying the internal ``extracted_data`` key: prose that merely mentions the
    word is unaffected. Tolerates a single ```` ```json ```` code fence.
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


def last_reply(responses: list[str]) -> str | None:
    """The last non-empty reply that is not the bulk-extraction envelope."""
    for response in reversed(responses):
        if response and response.strip() and not is_extraction_envelope(response):
            return response.strip()
    return None


def adapt_answer(final_context: dict[str, Any], responses: list[str]) -> str:
    """The answer of an ADaPT run: the COMBINE reply of a decomposed run, else the attempt, else the last
    reply."""
    entries = subtask_entries(final_context)
    if entries:
        # DECISION plan-2026-12-01T144430-bae35b90/D-004
        # A decomposed run ships the COMBINE reply (COMBINE is the one
        # terminal state and speaks in the turn that enters it), at the
        # cost of trusting a model-written synthesis over the verbatim
        # subtask answers. Do NOT drop it for the joined parts when it is
        # non-empty: that made the COMBINE model call dead work. Do NOT ship
        # an extraction envelope or an earlier reply when COMBINE never ran
        # (a run closed from outside): the joined parts ship. See decisions.md D-004.
        if OutcomeMixin._forced_stop_reason(final_context) is not StopReason.ENDED:
            if reply := last_reply(responses):
                final_context[COMBINE_SHIPPED] = True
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
    # "42" shipped the failure sentence). The envelope skip stays.
    attempt_result = final_context.get(ContextKeys.ATTEMPT_RESULT)
    if not entries and isinstance(attempt_result, str) and attempt_result.strip():
        return attempt_result
    return last_reply(responses) or ErrorMessages.NO_ANSWER


def adapt_cut_off_applies(final_context: dict[str, Any]) -> bool:
    """False when a cut of the last reply does not count: a decomposed run whose COMBINE reply did not ship
    (the joined subtask answers are whole)."""
    return not (
        subtask_entries(final_context) and not final_context.get(COMBINE_SHIPPED)
    )


def adapt_source_keys(final_context: dict[str, Any]) -> list[str] | None:
    """Where ``adapt_answer`` reads the run's answer (see ``OutcomeMixin._answer_source_keys``)."""
    if subtask_entries(final_context):
        # A decomposed run's answer is the COMBINE reply; the sub-runs flag their own cut-offs.
        return None
    attempt_result = final_context.get(ContextKeys.ATTEMPT_RESULT)
    if isinstance(attempt_result, str) and attempt_result.strip():
        return [ContextKeys.ATTEMPT_RESULT]
    return None


def adapt_outcome(
    final_context: dict[str, Any],
    trace: AgentTrace,
    extra_answer_keys: list[str] | None,
    execution_evidence_keys: list[str] | None = None,
    judged: bool = False,
    answer_cut_off: bool = False,
    answered: bool = True,
) -> tuple[bool, StopReason]:
    """A decomposed run succeeds on its subtasks, never on the combine text: AND needs every executed
    subtask, OR needs one (``StopReason.EVIDENCE``). A forced stop and a run with no executed subtask take
    the base rule, which counts the attempt as the answer only when it was judged a success (a failed
    attempt's text is partial)."""
    entries = subtask_entries(final_context)
    if entries and OutcomeMixin._forced_stop_reason(final_context) is None:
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
    return OutcomeMixin._run_outcome(
        final_context, trace, attempt_keys, answer_cut_off=answer_cut_off
    )


_N = NativeFCContextKeys


def native_clean(final_context: dict[str, Any]) -> None:
    """Clean the final context of a ``native_fc`` run in place before it is judged (see the module text)."""
    reply = final_context.get(_N.MODEL_REPLY)
    if isinstance(reply, dict) and reply.get("calls"):
        del final_context[_N.MODEL_REPLY]
    final_context.setdefault(ContextKeys.AGENT_TRACE, final_context.get(_N.TRACE, []))
    if cut := final_context.get(_N.CUT):
        final_context[CONTEXT_KEY_CUT_OFF] = cut
    for key in (
        _N.FORCED_REPLY,
        _N.TRACE,
        _N.STOP,
        _N.CUT,
        DEFAULT_CALL_RESULT_KEY,
    ):
        final_context.pop(key, None)


def native_answer(final_context: dict[str, Any]) -> str:
    """The answer of a ``native_fc`` run exactly as its turns recorded it (``""`` if none)."""
    answer = final_context.get(_N.ANSWER)
    return answer if isinstance(answer, str) else ""


class JudgedOutcome(OutcomeMixin):
    """The ``OutcomeMixin`` of ``Agent``: the answer rules of ``prompt_chain`` and ``adapt`` by pattern id."""

    envelope: Any

    def _extract_answer(
        self,
        final_context: dict[str, Any],
        responses: list[str],
        extra_keys: list[str] | None = None,
    ) -> str:
        pattern = self.envelope.id
        if pattern == "prompt_chain":
            return chain_answer(super()._extract_answer, final_context, responses)
        if pattern == "adapt":
            return adapt_answer(final_context, responses)
        if pattern == "native_fc":
            return native_answer(final_context)
        return super()._extract_answer(final_context, responses, extra_keys)

    def _build_trace(self, final_context: dict[str, Any], iteration: int) -> AgentTrace:
        """The base trace, taken after a ``native_fc`` run's final context is cleaned (``native_clean``)."""
        if self.envelope.id == "native_fc":
            native_clean(final_context)
        return super()._build_trace(final_context, iteration)

    def _answer_source_keys(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> list[str] | None:
        pattern = self.envelope.id
        if pattern == "prompt_chain":
            return chain_source_keys(final_context)
        if pattern == "adapt":
            return adapt_source_keys(final_context)
        return super()._answer_source_keys(final_context, extra_answer_keys)

    def _answer_was_cut_off(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> bool:
        if self.envelope.id == "adapt" and not adapt_cut_off_applies(final_context):
            return False
        return super()._answer_was_cut_off(final_context, extra_answer_keys)

    def _try_parse_structured_output(
        self, answer: str, context: dict[str, Any] | None = None
    ) -> Any:
        """The schema is for the run's answer; a subtask of ADaPT (``depth`` above 0) gives its to its parent.
        A ``native_fc`` run takes the answer alone: a context key named like a schema field (a caller's
        ``initial_context`` entry) must never stand in for what the model answered."""
        if self.envelope.id == "adapt" and getattr(self, "_options", {}).get("depth"):
            return None
        if self.envelope.id == "native_fc":
            return super()._try_parse_structured_output(answer)
        return super()._try_parse_structured_output(answer, context)

    def _run_outcome_of(
        self,
        final_context: dict[str, Any],
        trace: AgentTrace,
        extra_answer_keys: list[str] | None,
        execution_evidence_keys: list[str] | None,
        *,
        judged: bool,
        answer_cut_off: bool,
        answered: bool,
    ) -> tuple[bool, StopReason]:
        """``(success, stop_reason)``: the rule of ``adapt`` for it, else the one rule of ``OutcomeMixin``."""
        rule = (
            adapt_outcome if self.envelope.id == "adapt" else OutcomeMixin._run_outcome
        )
        return rule(
            final_context,
            trace,
            extra_answer_keys,
            execution_evidence_keys,
            judged=judged,
            answer_cut_off=answer_cut_off,
            answered=answered,
        )
