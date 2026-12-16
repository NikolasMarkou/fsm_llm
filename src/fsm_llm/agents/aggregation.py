"""Aggregation primitives for the branches of a ``parallel`` state: ``agents_vote``, ``agents_rank``.

Both are pure tools of one parameter, ``entries``: the list a ``parallel`` state hands its
``aggregate`` tool, one ``{status, reason, value}`` entry per branch in branch order. Only entries
that ended ``ok`` count, and two values are the same when their canonical JSON is the same. They
call no model and read nothing but their argument. This equality is for structured branch
values; the ``self_consistency`` pattern votes on free-text replies and keeps its own rule
(``self_consistency_steps.majority_vote``: the ``Answer:`` line, casefolded), which would merge
different JSON values here, so the two tallies are not one.

Interface contract: ``create_aggregation_tools() -> list[ToolDefinition]``, ready to register on
the ``ToolRegistry`` a host gives ``API(tools=)`` or a ``RunContext``:

- ``agents_vote`` returns ``{"winner", "votes", "total"}``: the value most ``ok`` branches gave
  (a tie goes to the value of the earliest branch), how many gave it and how many were ``ok``;
  ``winner`` is ``None`` and ``votes`` 0 when no branch was ``ok``.
- ``agents_rank`` returns ``{"ranking", "total"}``: every distinct value as ``{"value", "votes",
  "branches"}`` (the branch indexes that gave it), most votes first, ties in branch order.
"""

from __future__ import annotations

import json
from typing import Annotated, Any

from fsm_llm.tools import READ_ONLY_ANNOTATIONS, ToolDefinition, tool

__all__ = ["create_aggregation_tools"]


def _ranked(entries: list[Any]) -> tuple[list[dict[str, Any]], int]:
    """The distinct values of the ``ok`` entries, most votes first, and how many were ``ok``."""
    groups: dict[str, dict[str, Any]] = {}
    total = 0
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or entry.get("status") != "ok":
            continue
        total += 1
        value = entry.get("value")
        key = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        group = groups.setdefault(key, {"value": value, "votes": 0, "branches": []})
        group["votes"] += 1
        group["branches"].append(index)
    ordered = sorted(groups.values(), key=lambda g: (-g["votes"], g["branches"][0]))
    return ordered, total


@tool(annotations=READ_ONLY_ANNOTATIONS)
def agents_vote(
    entries: Annotated[list, "One {status, reason, value} entry per branch"],
) -> dict:
    """Pick the value most branches that succeeded agree on."""
    ordered, total = _ranked(entries)
    if not ordered:
        return {"winner": None, "votes": 0, "total": 0}
    return {"winner": ordered[0]["value"], "votes": ordered[0]["votes"], "total": total}


@tool(annotations=READ_ONLY_ANNOTATIONS)
def agents_rank(
    entries: Annotated[list, "One {status, reason, value} entry per branch"],
) -> dict:
    """Rank the values of the branches that succeeded by how many branches gave each."""
    ordered, total = _ranked(entries)
    return {"ranking": ordered, "total": total}


def create_aggregation_tools() -> list[ToolDefinition]:
    """The two aggregation primitives (see the module docstring)."""
    return [fn._tool_definition for fn in (agents_vote, agents_rank)]
