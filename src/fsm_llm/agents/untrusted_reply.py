"""The reply scaffolding of the read-only tools over untrusted text (``agents.okf``, ``agents.agent_skills``).

What a tool says, its label and its tool descriptions stay in the tool's own module; this module only
sizes, closes and registers.

Interface contract (nothing here raises for a value a model can give):

- ``clamp_int(value, default, low, high) -> int``: *value* as an int clamped to ``low..high``; *default* for a
  bool or a non-int.
- ``fit(lines, budget) -> (shown, hidden)``: the leading *lines* that fit in *budget* characters, and how many
  are left.
- ``reply_budget(tool, **params) -> int``: characters a reply of *tool* may use.
- ``finish(text, budget) -> str``: the last gate of a reply.
- ``labelled(label, note) -> str``: *label*, with the fixed incomplete *note* on the next line when there is one.
- ``page_or_marker(page, total, kind) -> str``: *page*, or the marker of the end of a *kind* (of an empty one
  when *total* is 0).
- ``with_next_offset(text, following) -> str``: *text*, with the ``next offset`` line when *following* is not
  ``None``.
- ``register_read_only(tools, functions, descriptions, parameters)``: each function registered into *tools*
  under its name, read-only, with its entry of the two mappings.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from fsm_llm.agents.constants import OBSERVATION_ENTRY, Defaults
from fsm_llm.text import strip_unsafe_text
from fsm_llm.tools import READ_ONLY_ANNOTATIONS, ToolRegistry

__all__ = [
    "clamp_int",
    "finish",
    "fit",
    "labelled",
    "page_or_marker",
    "register_read_only",
    "reply_budget",
    "with_next_offset",
]

# DECISION plan-2026-10-21T140931-095ea5f8/D-016
# The agent loop stores a reply as "[Step n] Tool: <name> | Input: <input> |
# Result: <reply>" and cuts that whole entry at MAX_OBSERVATION_LENGTH
# (recording.py). Do NOT size a reply from a flat number (1,900 cut `okf_read`
# pages mid-text and kept the `next offset` line): size it from `reply_budget`,
# which counts the echoed arguments. See decisions.md D-016.
# DECISION plan-2026-10-21T140931-095ea5f8/D-017
# `<input>` is the model's WHOLE tool input (the loop echoes it before the
# tool drops keys its schema does not name), so a model-added key such as
# `reason` costs room the tool cannot see: `_ECHO_MARGIN` reserves it. Do NOT
# drop the margin (an 80-character `reason` cut ten pages of one concept) and
# do NOT change the shared executor to cap the echo. See decisions.md D-017.
_WRAPPER_MARGIN = 24  # a step number past 3 digits, a redacted input
_ECHO_MARGIN = 300  # model-added keys: a `reason` or `thought` of a sentence
_MIN_BUDGET = 1_000  # when the echoed input alone nearly fills the cap


def clamp_int(value: Any, default: int, low: int, high: int) -> int:
    """*value* as an int clamped to ``low..high``; *default* for a bool or non-int."""
    if isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(number, low), high)


def fit(lines: Sequence[str], budget: int) -> tuple[list[str], int]:
    """The leading *lines* that fit in *budget* characters, and how many are left."""
    shown: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) + 1 > budget:
            break
        shown.append(line)
        used += len(line) + 1
    return shown, len(lines) - len(shown)


def reply_budget(tool: str, **params: Any) -> int:
    """Characters a *tool* reply may use so its observation entry is not cut.

    The entry is ``[Step n] Tool: <tool> | Input: <input> | Result: <reply>``.
    ``params`` (the arguments this tool received) stand in for ``<input>``, and
    ``_ECHO_MARGIN`` characters are kept for keys the model added that the tool
    never sees. Floor ``_MIN_BUDGET``.

    Residual: a model that echoes more than the margin in unknown keys (or a
    total input of about 600+ characters, where the floor applies) still gets
    its entry cut by the loop. The cut is visible (``...[truncated N chars]...``
    in the middle) and ``next offset`` never points past the page this tool
    produced, so the model can re-read from the offset it was given. Text cut
    from the middle of an over-long entry is not recovered.
    """
    wrapper = len(
        OBSERVATION_ENTRY.format(step=999, tool=tool, input=params, result="")
    )
    room = Defaults.MAX_OBSERVATION_LENGTH - wrapper - _WRAPPER_MARGIN - _ECHO_MARGIN
    return max(room, _MIN_BUDGET)


def finish(text: str, budget: int) -> str:
    """Last gate of every tool reply: control-stripped, never over *budget*."""
    return strip_unsafe_text(text, multiline=True)[:budget]


def labelled(label: str, note: str | None) -> str:
    """*label*, then the fixed incomplete *note* on a line of its own, if any."""
    return f"{label}\n{note}" if note else label


def page_or_marker(page: str, total: int, kind: str) -> str:
    """*page*, or ``(end of <kind>)``, or ``(empty <kind>)`` when there is no text at all."""
    return page or (f"(end of {kind})" if total else f"(empty {kind})")


def with_next_offset(text: str, following: int | None) -> str:
    """*text*, then the ``next offset: N`` line when more follows from *following*."""
    return text if following is None else f"{text}\nnext offset: {following}"


def register_read_only(
    tools: ToolRegistry,
    functions: Iterable[Callable[..., str]],
    descriptions: Mapping[str, str],
    parameters: Mapping[str, dict[str, Any]],
) -> None:
    """Register each of *functions* under its name, read-only, with its description and schema."""
    for fn in functions:
        tools.register_function(
            fn,
            name=fn.__name__,
            description=descriptions[fn.__name__],
            parameter_schema=parameters[fn.__name__],
            annotations=READ_ONLY_ANNOTATIONS,
        )
