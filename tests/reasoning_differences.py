"""The named differences between a reasoning solve on the handler path and on the graph
(plan e2f26d0e, step 6.4, D-017).

The orchestrator's handlers became arrival fields and ``call`` states, so a solve asks the model
the same questions with a context that differs in a closed list of ways. ``explain(parent,
graph)`` takes ONE pair of request dicts and returns the kinds that account for every difference;
what is left over is ``unexplained``. Pure: it never mutates its arguments.

- ``classification_later``: the classifier runs after ``strategy_selection``, so a prompt of that
  state no longer shows the classification and the choice.
- ``verdict_later``: the validator is a state after ``synthesize_solution``, so a prompt of that
  state no longer shows the verdict.
- ``call_result_visible``: the record of the validator's ``call`` state is in the context.
- ``trace_names``: ``reasoning_trace`` is the list of state names entered, not a list of
  ``{from, to, context_snapshot}``. The names must be the ``to`` of the parent's entries.
- ``context_key_order``: the same keys and values in another order.

The order of the requests also moved (the classifier's come after those of
``strategy_selection``); a caller pairs requests by state and field, not by position.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

__all__ = ["KINDS", "explain"]

KINDS = frozenset(
    {
        "classification_later",
        "verdict_later",
        "call_result_visible",
        "trace_names",
        "context_key_order",
    }
)

_LATER = {
    "classification_later": (
        "classification_justification",
        "problem_domain",
        "alternative_approaches",
        "classified_problem_type",
    ),
    "verdict_later": (
        "validation_checks",
        "validation_result",
        "solution_confidence",
        "max_retries_reached",
    ),
}
# the two places a prompt shows the context as JSON
_BLOCKS = (
    re.compile(
        r"(?<=<current_context><!\[CDATA\[\n).*?(?=\n\]\]></current_context>)", re.S
    ),
    re.compile(r"(?<=\nAlready extracted: )\{.*\}(?=\n)"),
)


def _undo(old: dict[str, Any], new: dict[str, Any], kinds: set[str]) -> dict[str, Any]:
    """*new* with the named differences from *old* removed from both; *old* is edited."""
    new = dict(new)
    trace = old.get("reasoning_trace")
    if (
        isinstance(trace, list)
        and trace
        and all(isinstance(entry, dict) for entry in trace)
        and new.get("reasoning_trace") == [entry.get("to") for entry in trace]
    ):
        old["reasoning_trace"] = new["reasoning_trace"]
        kinds.add("trace_names")
    for kind, keys in _LATER.items():
        for key in keys:
            if key in old and key not in new:
                del old[key]
                kinds.add(kind)
    if "validation_record" in new and "validation_record" not in old:
        del new["validation_record"]
        kinds.add("call_result_visible")
    if old == new and list(old) != list(new):
        kinds.add("context_key_order")
        new = {key: new[key] for key in old}
    return new


def explain(parent: dict[str, Any], graph: dict[str, Any]) -> frozenset[str]:
    """The named differences between one parent request and one graph request."""
    if json.dumps(parent) == json.dumps(graph):
        return frozenset()
    kinds: set[str] = set()
    old, new = copy.deepcopy(parent), copy.deepcopy(graph)
    if isinstance(old.get("context"), dict) and isinstance(new.get("context"), dict):
        new["context"] = _undo(old["context"], new["context"], kinds)
    for block in _BLOCKS:
        found = [block.search(str(side.get("system_prompt"))) for side in (old, new)]
        if None in found:
            continue
        try:
            before, after = (json.loads(match.group()) for match in found)
        except ValueError:
            continue
        after = _undo(before, after, kinds)
        for side, match, data in zip((old, new), found, (before, after), strict=True):
            prompt = side["system_prompt"]
            side["system_prompt"] = (
                prompt[: match.start()] + json.dumps(data) + prompt[match.end() :]
            )
    if json.dumps(old) != json.dumps(new):
        kinds.add("unexplained")
    return frozenset(kinds)
