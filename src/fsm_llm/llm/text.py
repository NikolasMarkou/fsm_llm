"""Text helpers for model replies: the reasoning-trace field, think blocks and code fences."""

from __future__ import annotations

import re
from typing import Any

# --------------------------------------------------------------
# Reasoning-trace field resolution
# --------------------------------------------------------------


def resolve_reasoning_trace(message: Any) -> str | None:
    """Return the model's reasoning/thinking trace, whatever field carries it.

    Some models (e.g. Qwen 3.5 via Ollama) leave ``content`` empty/``None`` and
    put the actual answer in a reasoning field. litellm's field name for that
    trace is version-dependent, so callers MUST NOT read a single hard-coded
    attribute; resolve it here, in one place, for every content reader.

    Contract:
        - Parameter: any litellm ``Message``/``Delta`` (or duck-typed stand-in).
        - Returns the first non-empty of ``reasoning_content``, legacy
          ``thinking``, then a newline-joined string of any ``thinking_blocks``
          (each block's ``thinking`` or ``text``); ``None`` when no trace exists.
        - Never raises for any input (uses ``getattr(..., None)``, never
          ``hasattr``/attribute access that could fail on a stripped object).
    """
    # Read `reasoning_content` first, never `.thinking` alone (litellm renames the field); this is the single resolver every reply reader shares.
    trace = getattr(message, "reasoning_content", None) or getattr(
        message, "thinking", None
    )
    if not trace:
        blocks = getattr(message, "thinking_blocks", None)
        if blocks:
            trace = "\n".join(
                (b.get("thinking") or b.get("text") or "")
                for b in blocks
                if isinstance(b, dict)
            )
    if not trace:
        return None
    return trace


# --------------------------------------------------------------
# Reasoning-tag / code-fence stripping
# --------------------------------------------------------------


def remove_think_blocks(content: str) -> str:
    """Remove every ``<think>...</think>`` span in one linear pass.

    Contract: takes any ``str``; returns it with each lazily-matched,
    non-overlapping ``<think>...</think>`` span (newlines included) removed.
    An opening tag with no closing tag after it is left in place, as are all
    later opening tags (none of them can have a closer either). Never raises.

    Do not restore the lazy ``<think>.*?</think>`` regex: with unclosed opening tags
    it is O(n^2) on provider text, so the scan stops at the first opener with no closer.
    """
    open_tag, close_tag = "<think>", "</think>"
    parts: list[str] = []
    pos = 0
    while True:
        start = content.find(open_tag, pos)
        if start == -1:
            break
        end = content.find(close_tag, start + len(open_tag))
        if end == -1:
            break
        parts.append(content[pos:start])
        pos = end + len(close_tag)
    parts.append(content[pos:])
    return "".join(parts)


class LeadingThinkStripper:
    """Drop the ``<think>...</think>`` blocks in front of a STREAMED reply.

    Interface contract (caller: ``LiteLLMInterface.agenerate_response_stream``;
    one instance per stream):
        - ``feed(chunk)`` returns the chunks to show now. Text is held back only
          while it may still be leading reasoning: whitespace, the start of an
          opening tag, or an unclosed think block. Tags may be split across
          chunks anywhere. After the first character of the reply itself every
          chunk is returned as it came, a later think tag included.
        - ``close()`` returns what is still held when the stream ended normally:
          nothing once the reply has started, else what the non-stream parser
          shows for the same text (``remove_think_blocks(text).strip()``, and the
          text itself when that is empty, so an unclosed ``<think>`` is kept).
        - Linear in the length of the stream. Never raises for ``str`` chunks.
    """

    _OPEN, _CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._replying = False
        self._in_block = False
        self._removed = False
        self._held: list[str] = []  # everything received, until the reply starts
        self._lead = ""  # text since the last closed block, outside a block
        self._tail = ""  # end of a block's text, where a split closing tag begins

    def feed(self, chunk: str) -> list[str]:
        if self._replying:
            return [chunk]
        self._held.append(chunk)
        text = chunk
        while True:
            if self._in_block:
                window = self._tail + text
                end = window.find(self._CLOSE)
                if end == -1:
                    self._tail = window[1 - len(self._CLOSE) :]
                    return []
                text = window[end + len(self._CLOSE) :]
                self._in_block, self._removed, self._lead = False, True, ""
            self._lead += text
            head = self._lead.lstrip()
            if head.startswith(self._OPEN):
                self._in_block, self._tail = True, ""
                text = head[len(self._OPEN) :]
            elif not head or self._OPEN.startswith(head):
                return []
            else:
                out = head if self._removed else self._lead
                self._replying, self._held, self._lead = True, [], ""
                return [out]

    def close(self) -> str:
        raw = "".join(self._held)
        self._replying, self._held = True, []
        return remove_think_blocks(raw).strip() or raw


def strip_think_and_fences(content: str) -> str:
    """Strip a ``<think>...</think>`` block, then any surrounding code fence.

    Some models (e.g. Qwen via Ollama) wrap a JSON reply in a ``<think>``
    trace and/or a markdown code fence; callers that then ``json.loads`` the
    result need both stripped first. This is the one place that does it, for
    every content reader.

    Contract:
        - Parameter: ``content`` — the raw message content string (already
          confirmed to be a ``str`` by the caller; this function does not
          itself branch on type).
        - Returns the content with any ``<think>...</think>`` span removed
          (across newlines) and then a leading ` ```json `/``` ``` `` fence
          marker stripped, in that order; the closing fence only when a leading
          one was.
        - Never raises for any ``str`` input.
    """
    content = remove_think_blocks(content).strip()
    # No re.MULTILINE: only a fence that starts the reply is a wrapper; with it an inline code fence in prose lost its markers.
    # Strip the closing fence only after a leading fence was stripped; never unconditionally and never by counting fences.
    stripped = re.sub(r"^```(?:json)?\s*\n?", "", content)
    if stripped != content:
        stripped = re.sub(r"\n?```\s*$", "", stripped)
    return stripped.strip()
