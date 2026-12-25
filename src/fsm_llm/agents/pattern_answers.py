"""The answer rules some patterns add to the standard one.

The standard rule is ``outcome.standard_answer``. A pattern whose answer is not
"the first answer key with text, else the last reply" says so here, once, in
``RULES``, and ``AgentVerdict`` reads it by the ``answer_rule`` of the pattern's spec.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from fsm_llm.agents.constants import (
    ContextKeys,
    ErrorMessages,
    NativeFCContextKeys,
    StopReason,
)
from fsm_llm.agents.outcome import standard_answer
from fsm_llm.agents.recording import artifact_text
from fsm_llm.core.definitions import DEFAULT_CALL_RESULT_KEY
from fsm_llm.core.definitions.results import llm_reply

__all__ = [
    "adapt_answer",
    "chain_answer",
    "is_extraction_envelope",
    "last_reply",
    "native_answer",
    "native_clean",
    "subtask_entries",
]


def chain_answer(final_context: dict[str, Any], responses: list[str]) -> str:
    """The last chain step result, else the standard rule."""
    # Any non-empty last result or reply is the answer: never re-add a minimum length (it dropped "Paris"/"42" and shipped the failure sentence as success).
    chain_results = final_context.get(ContextKeys.CHAIN_RESULTS, [])
    last = artifact_text(chain_results[-1]).strip() if chain_results else ""
    return last or standard_answer(final_context, responses)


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
    attempt, else the last reply.
    """
    entries = subtask_entries(final_context)
    if entries:
        # A decomposed run ships the non-empty COMBINE reply, not the joined parts; when COMBINE never ran the joined parts ship, never an envelope or an earlier reply.
        if final_context.get(ContextKeys.FORCED_STOP_REASON) != StopReason.ENDED:
            if reply := last_reply(responses):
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


_N = NativeFCContextKeys


def native_clean(final_context: dict[str, Any]) -> None:
    """Clean the final context of a ``native_fc`` run in place before it is read.

    The forced reply and a model reply that holds calls are removed, the carried trace
    becomes ``agent_trace`` and the graph's own keys leave the result.
    """
    if llm_reply(final_context.get(_N.MODEL_REPLY)).get("calls"):
        del final_context[_N.MODEL_REPLY]
    final_context.setdefault(ContextKeys.AGENT_TRACE, final_context.get(_N.TRACE, []))
    for key in (
        _N.FORCED_REPLY,
        _N.CALLS,
        _N.RESULTS,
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
    """The answer rules of one pattern; ``None`` is the standard rule."""

    answer: Callable[[_Context, list[str]], str] | None = None
    #: called on the final context before the trace is read from it
    clean: Callable[[_Context], None] | None = None


#: ``PatternSpec.answer_rule`` -> the rules it names.
RULES: Mapping[str, Rules] = {
    "": Rules(),
    "prompt_chain": Rules(answer=chain_answer),
    "adapt": Rules(answer=adapt_answer),
    "native_fc": Rules(
        answer=lambda context, replies: native_answer(context), clean=native_clean
    ),
}
