"""The answer and verdict rules some patterns add to the standard outcome.

The standard rule is ``agents.outcome.OutcomeMixin``. A pattern whose answer is not
"the first answer key with text, else the last reply" says so here, once, in
``RULES``, and ``AgentVerdict`` reads it by the ``judge`` of the pattern's spec.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from fsm_llm.agents.adapt_subtasks import normalize_operator
from fsm_llm.agents.constants import (
    ContextKeys,
    ErrorMessages,
    NativeFCContextKeys,
    StopReason,
)
from fsm_llm.agents.outcome import OutcomeMixin, RunTrace
from fsm_llm.agents.recording import artifact_text
from fsm_llm.core.definitions import CONTEXT_KEY_CUT_OFF, DEFAULT_CALL_RESULT_KEY
from fsm_llm.core.definitions.results import llm_reply
from fsm_llm.logging import logger

__all__ = [
    "COMBINE_SHIPPED",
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
    """The last chain step result, else the standard rule *base*."""
    # Any non-empty last result or reply is the answer: never re-add a minimum length (it dropped "Paris"/"42" and shipped the failure sentence as success).
    chain_results = final_context.get(ContextKeys.CHAIN_RESULTS, [])
    last = artifact_text(chain_results[-1]).strip() if chain_results else ""
    return last or base(final_context, responses)


def chain_source_keys(final_context: dict[str, Any]) -> list[str] | None:
    """Where ``chain_answer`` reads the answer: the step result key, or ``None``."""
    chain_results = final_context.get(ContextKeys.CHAIN_RESULTS, [])
    if chain_results and artifact_text(chain_results[-1]).strip():
        return [ContextKeys.CHAIN_STEP_RESULT]
    return None


def subtask_entries(final_context: dict[str, Any]) -> list[dict[str, Any]]:
    """The executed subtask entries of a decomposed run, ``[]`` if none ran."""
    entries = final_context.get(ContextKeys.SUBTASK_RESULTS)
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def is_extraction_envelope(text: str) -> bool:
    """True if *text* is the raw bulk-extraction envelope (internal plumbing).

    Matches only a JSON object carrying the internal ``extracted_data`` key, also inside
    a single ``json`` code fence. Prose that merely mentions the word is unaffected.
    """
    # Skip a response that is the raw bulk-extraction envelope ({"extracted_data": ...}): on weak models it can be the last response and leaks plumbing as the answer.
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
    """The answer of an ADaPT run.

    For a decomposed run the COMBINE reply, else the joined subtask answers; else the
    attempt, else the last reply. Sets ``COMBINE_SHIPPED`` in *final_context* when the
    COMBINE reply is the answer.
    """
    entries = subtask_entries(final_context)
    if entries:
        # A decomposed run ships the non-empty COMBINE reply, not the joined parts; when COMBINE never ran the joined parts ship, never an envelope or an earlier reply.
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

    # Any non-empty attempt_result or reply is an answer, with no minimum length; the envelope skip stays.
    attempt_result = final_context.get(ContextKeys.ATTEMPT_RESULT)
    if not entries and isinstance(attempt_result, str) and attempt_result.strip():
        return attempt_result
    return last_reply(responses) or ErrorMessages.NO_ANSWER


def adapt_cut_off_applies(final_context: dict[str, Any]) -> bool:
    """False when a cut of the last reply does not count.

    That is a decomposed run whose COMBINE reply did not ship: the joined subtask
    answers are whole.
    """
    return not (
        subtask_entries(final_context) and not final_context.get(COMBINE_SHIPPED)
    )


def adapt_source_keys(final_context: dict[str, Any]) -> list[str] | None:
    """Where ``adapt_answer`` reads the run's answer (``_answer_source_keys``)."""
    if subtask_entries(final_context):
        # A decomposed run's answer is the COMBINE reply; the sub-runs flag their own cut-offs.
        return None
    attempt_result = final_context.get(ContextKeys.ATTEMPT_RESULT)
    if isinstance(attempt_result, str) and attempt_result.strip():
        return [ContextKeys.ATTEMPT_RESULT]
    return None


def adapt_outcome(
    final_context: dict[str, Any], trace: RunTrace, answer_cut_off: bool = False
) -> tuple[bool, StopReason]:
    """The success rule of a decomposed run: its subtasks, never the combine text.

    AND needs every executed subtask, OR needs one (``StopReason.EVIDENCE``). A forced
    stop and a run with no executed subtask take the base rule, which counts the attempt
    as the answer only when it was judged a success.
    """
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
        # the shipped COMBINE reply was cut at max_tokens
        if answer_cut_off:
            return False, StopReason.TRUNCATED
        return True, StopReason.EVIDENCE
    # Never hard-code success=True: apply the `_completion_is_real` guard, and count attempt_result as an answer key ONLY when attempt_succeeded is true.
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
    """Clean the final context of a ``native_fc`` run in place before it is judged.

    The forced reply and a model reply that holds calls are removed, the carried trace
    becomes ``agent_trace``, the carried cut-off record of the answering turn becomes
    the run's, and the graph's own keys leave the result.
    """
    if llm_reply(final_context.get(_N.MODEL_REPLY)).get("calls"):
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
    """The answer of a ``native_fc`` run as its turns recorded it, ``""`` if none."""
    answer = final_context.get(_N.ANSWER)
    return answer if isinstance(answer, str) else ""


_Context = dict[str, Any]


class Rules(NamedTuple):
    """The answer and success rules of one pattern; ``None`` is the rule of ``OutcomeMixin``."""

    answer: Callable[[Callable[..., str], _Context, list[str]], str] | None = None
    clean: Callable[[_Context], None] | None = None
    source_keys: Callable[[_Context], list[str] | None] | None = None
    cut_off_applies: Callable[[_Context], bool] | None = None
    outcome: Callable[[_Context, RunTrace, bool], tuple[bool, StopReason]] | None = None


#: ``PatternSpec.judge`` -> the rules it names.
RULES: Mapping[str, Rules] = {
    "": Rules(),
    "prompt_chain": Rules(answer=chain_answer, source_keys=chain_source_keys),
    "adapt": Rules(
        answer=lambda _, context, replies: adapt_answer(context, replies),
        source_keys=adapt_source_keys,
        cut_off_applies=adapt_cut_off_applies,
        outcome=adapt_outcome,
    ),
    "native_fc": Rules(
        answer=lambda _, context, replies: native_answer(context), clean=native_clean
    ),
}
