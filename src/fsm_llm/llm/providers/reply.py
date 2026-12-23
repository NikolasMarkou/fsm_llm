"""Reading what litellm gives back for a ``complete`` request: the reply normaliser and the
garbled-tool-call test of a provider error.

Imports no litellm: a reply is read by attribute, in the OpenAI shape litellm returns, and
an error by the text litellm surfaces.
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

    A request without tools (``tools_sent`` false) cannot garble a tool call.
    True only when the error text contains one of
    ``MALFORMED_TOOL_CALL_MARKERS`` (case-insensitive); fail closed: an
    unrecognised failure stays a failure. Never raises.
    """
    if not tools_sent:
        return False
    text = str(exc).lower()
    return any(marker in text for marker in MALFORMED_TOOL_CALL_MARKERS)


def decode_tool_arguments(raw: Any) -> dict[str, Any] | None:
    """The arguments of one tool call as a dict, or ``None`` when malformed.

    A dict is returned as-is. A JSON string must decode to an object. ``None``
    or blank text means "no arguments": ``{}``. Anything else returns ``None``:
    the call must not run. Never raises.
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

    - No reply or no ``choices`` is ``LLMResponseError("Empty response from LLM")``;
      any other unreadable shape is ``LLMResponseError`` ("Malformed LLM response
      shape: ...").
    - ``content`` is the text when it is a non-empty ``str``; a ``dict`` content
      becomes its JSON text. With no tool call, an empty content is recovered from
      the reasoning trace; with tool calls it stays ``None`` (their normal shape).
    - Every tool call needs a non-empty ``str`` id, unique within the turn, a
      function name and arguments that decode to a JSON object; if ANY call fails
      that, the turn is ``malformed`` with no calls and its text kept.
    - Total: never raises anything but ``LLMResponseError``.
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
    # `complete` is total: an unreadable reply shape raises LLMResponseError, never a raw TypeError, so never iterate `tool_calls` unchecked.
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

    # A call with no name, no id, a repeated id or non-object arguments makes the whole turn `malformed` with no calls; never coerce or drop only the bad call.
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
