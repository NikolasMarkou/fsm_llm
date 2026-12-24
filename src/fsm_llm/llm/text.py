"""Text helpers for model replies: the reasoning-trace field, think blocks and code fences."""

from __future__ import annotations

import re
from typing import Any

# --------------------------------------------------------------
# Reasoning-trace field resolution
# --------------------------------------------------------------


def resolve_reasoning_trace(message: Any) -> str | None:
    """Return the model's reasoning/thinking trace, whatever field carries it.

    litellm's name for the field is version-dependent, so callers MUST NOT read a
    single hard-coded attribute; this is the one resolver for every content reader.

    Returns the first non-empty of ``reasoning_content``, legacy ``thinking``, then
    the newline-joined ``thinking_blocks``; ``None`` when no trace exists. Never
    raises for any object.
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

    An opening tag with no closing tag after it is left in place, as are all later
    opening tags. Do not restore the lazy ``<think>.*?</think>`` regex: with unclosed
    opening tags it is O(n^2) on provider text.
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


def strip_think_and_fences(content: str) -> str:
    """Strip a ``<think>...</think>`` block, then any surrounding code fence.

    The one place that does it, for every content reader that then parses JSON.
    Returns the content with every think span removed and then a leading
    ```` ```json ```` or ```` ``` ```` fence marker stripped; the closing fence
    only when a leading one was. Never raises for a ``str``.
    """
    content = remove_think_blocks(content).strip()
    # No re.MULTILINE: only a fence that starts the reply is a wrapper; with it an inline code fence in prose lost its markers.
    # Strip the closing fence only after a leading fence was stripped; never unconditionally and never by counting fences.
    stripped = re.sub(r"^```(?:json)?\s*\n?", "", content)
    if stripped != content:
        stripped = re.sub(r"\n?```\s*$", "", stripped)
    return stripped.strip()
