"""Reading what litellm gives back for a ``complete`` request: the reply normaliser and the
garbled-tool-call test of a provider error.

Imports no litellm (``providers/litellm.py`` owns that import): a reply is read by attribute,
in the OpenAI shape litellm returns (``choices[0].message``, ``tool_calls``, JSON-text
arguments), and an error by the text litellm surfaces. ``is_malformed_tool_call_error`` and
``decode_tool_arguments`` are re-exported by ``fsm_llm.llm``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from fsm_llm.constants import MALFORMED_TOOL_CALL_MARKERS
from fsm_llm.core.definitions import (
    CompletionResponse,
    LLMResponseError,
    ModelToolCall,
)
from fsm_llm.llm.parsing import _finish_reason
from fsm_llm.llm.text import resolve_reasoning_trace
from fsm_llm.logging import logger


def is_malformed_tool_call_error(exc: BaseException, *, tools_sent: bool) -> bool:
    """Whether a provider error is a garbled TOOL CALL rather than an outage.

    Interface contract (caller: ``LiteLLMInterface.complete``):
        - ``tools_sent``: whether the failed request carried tools. A request
          without tools cannot garble a tool call, so it is never one.
        - Returns ``True`` only when the error text contains one of
          ``MALFORMED_TOOL_CALL_MARKERS`` (case-insensitive); everything not
          positively identified is ``False`` (fail closed: an unrecognised
          failure stays a failure).
        - Never raises.
    """
    if not tools_sent:
        return False
    text = str(exc).lower()
    return any(marker in text for marker in MALFORMED_TOOL_CALL_MARKERS)


def decode_tool_arguments(raw: Any) -> dict[str, Any] | None:
    """The arguments of one tool call as a dict, or ``None`` when malformed.

    Interface contract (caller: the ``complete`` reply normaliser):
        - A dict is returned as-is. A JSON string is decoded and must decode
          to an object. ``None`` or blank text means "no arguments": ``{}``.
        - Anything else (undecodable text; a JSON array, number, string or
          ``null``; any other type) returns ``None``: the call must not run.
        - Never raises.
    """
    if raw is None:
        return {}
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            return None
    return raw if isinstance(raw, dict) else None


def _completion_response(response: Any) -> CompletionResponse:
    """Normalise one provider reply into a ``CompletionResponse``.

    Contract:
        - No reply or no ``choices``: ``LLMResponseError("Empty response from
          LLM")``. A choice without ``message`` or a message without
          ``content`` (or another unreadable shape): ``LLMResponseError``
          ("Malformed LLM response shape: ...") chained from the error.
        - ``content`` is the text when it is a non-empty ``str``; a ``dict``
          content is sent back as its JSON text; empty content is ``None``.
          With no tool call, an empty content is recovered from the reasoning
          trace (``resolve_reasoning_trace``); with tool calls it is not
          (``content: None`` is their normal shape).
        - ``tool_calls`` is absent, ``None``, empty, or an iterable of calls
          (a list in every litellm reply), read once into a list; a ``str``,
          ``bytes``, mapping or non-iterable is ``LLMResponseError``
          ("Malformed LLM response shape: ...").
        - Tool calls: every call needs a non-empty ``str`` id, unique within
          the turn, a function name and arguments that decode to a JSON object
          (``decode_tool_arguments``); if ANY call fails that, the turn is
          ``malformed`` with no calls, the valid ones included, and its text
          kept.
        - Total: returns a ``CompletionResponse`` or raises
          ``LLMResponseError``, never another exception, whatever the reply's
          shape (``complete`` also wraps anything unforeseen raised here).
    """
    choices = getattr(response, "choices", None) if response else None
    if not choices:
        raise LLMResponseError("Empty response from LLM")
    try:
        message = choices[0].message
        content = message.content
        raw_calls = getattr(message, "tool_calls", None) or []
    except (AttributeError, IndexError, KeyError, TypeError) as e:
        raise LLMResponseError(f"Malformed LLM response shape: {e}") from e
    # DECISION plan-2026-10-01T093600-944e2692/D-039: `complete` is total. A
    # reply shape that cannot be read raises LLMResponseError here, never a
    # raw TypeError from iterating it: the classifier turns only
    # LLMResponseError into its soft ClassificationError, so any other
    # exception now fails the turn. Do NOT iterate `tool_calls` unchecked:
    # a str, bytes or mapping, or anything that is not iterable, is a shape
    # error; any other iterable is materialised once into a list.
    try:
        if isinstance(raw_calls, (str, bytes, Mapping)):
            raise TypeError("a str, bytes or mapping is not a list of calls")
        raw_calls = list(raw_calls)
    except TypeError as e:
        raise LLMResponseError(
            "Malformed LLM response shape: tool_calls is "
            f"{type(raw_calls).__name__}, not a list ({e})"
        ) from e

    if isinstance(content, dict):
        text: str | None = json.dumps(content)
    elif isinstance(content, str):
        text = content or None
    elif content is None:
        text = None
    else:
        raise LLMResponseError(
            f"Malformed LLM response shape: content is {type(content).__name__}"
        )

    # DECISION plan-2026-10-01T093600-944e2692/D-027: a tool turn with ANY
    # call that has no name or non-object arguments is `malformed` with no
    # calls, the valid ones included, so a consumer runs none of them
    # (06a5ec0a/D-025, bf7ffe24/D-016). Do NOT coerce bad arguments to `{}`
    # (a tool ran with parameters the model never sent) or drop only the bad
    # call. The reasoning trace is recovered only without tool calls
    # (bf7ffe24/D-003: `content: None` is their normal shape). See D-027.
    # An id-less call makes the turn malformed too (D-039), and so does an id
    # repeated within the turn: its result could not be paired in the next
    # turn (check_tool_transcript refuses both), so it is refused here,
    # before any tool runs, not after.
    finish_reason = _finish_reason(response)
    calls: list[ModelToolCall] = []
    seen_ids: set[str] = set()
    for raw_call in raw_calls:
        function = getattr(raw_call, "function", None)
        name = getattr(function, "name", None)
        arguments = decode_tool_arguments(getattr(function, "arguments", None))
        call_id = getattr(raw_call, "id", None)
        if (
            not isinstance(name, str)
            or not name
            or arguments is None
            or not isinstance(call_id, str)
            or not call_id
            or call_id in seen_ids
        ):
            logger.warning(
                "Model tool-call turn is malformed (a call with no id or a "
                "repeated id, no tool name or arguments that are not a JSON "
                "object); none of its calls is returned"
            )
            return CompletionResponse(
                kind="malformed", text=text, finish_reason=finish_reason
            )
        seen_ids.add(call_id)
        calls.append(ModelToolCall(id=call_id, name=name, arguments=arguments))
    if calls:
        return CompletionResponse(
            kind="calls",
            text=text,
            calls=tuple(calls),
            finish_reason=finish_reason,
        )
    if text is None:
        text = resolve_reasoning_trace(message) or None
    return CompletionResponse(kind="final", text=text, finish_reason=finish_reason)
