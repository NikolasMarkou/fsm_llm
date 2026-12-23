"""A chain of ``call`` states: the graph of steps that run one executable each, in order.

``ChainStep(id, target, inputs, returns)`` is one step. ``inputs`` maps a parameter of the
target to the context key it reads, to ``(label, key)`` pairs joined into one text (each as
``<label>:`` and the value, a blank line between), or to a ready JsonLogic expression (a
mapping, passed through unchanged: the caller owns it and the loader judges it); ``returns``
maps a context key to an output of the target.

Nothing here raises or validates: the result is a raw dict for the loader to judge.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

__all__ = [
    "DONE",
    "FAILED",
    "ChainStep",
    "call_chain",
    "edge",
    "silent_state",
    "status_in",
]

DONE = "done"
FAILED = "failed"


class ChainStep(NamedTuple):
    """One step of a chain (see the module docstring)."""

    id: str
    target: str
    inputs: Mapping[str, str | Sequence[tuple[str, str]] | Mapping[str, Any]]
    returns: Mapping[str, str]


def _expression(
    source: str | Sequence[tuple[str, str]] | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(source, str):
        return {"var": source}
    if isinstance(source, Mapping):
        return dict(source)
    text: list[Any] = []
    for position, (label, key) in enumerate(source):
        text += ["\n\n" if position else "", f"{label}:\n", {"var": key}]
    return {"cat": text}


def status_in(result_key: str, *statuses: str) -> dict[str, Any]:
    """The gate "the call record under ``result_key`` has one of *statuses*"."""
    return {"in": [{"var": f"{result_key}.status"}, list(statuses)]}


def edge(
    target: str,
    priority: int,
    logic: Any = None,
    *,
    requires: Sequence[str] = (),
    text: str | None = None,
) -> dict[str, Any]:
    """One transition to *target*, described by *text*: ``logic`` is a JsonLogic gate,
    ``requires`` the context keys the data-flow check may take as written past it."""
    if text is None:
        text = f"to {target}"
    transition: dict[str, Any] = {
        "target_state": target,
        "description": text,
        "priority": priority,
    }
    if logic is not None:
        condition: dict[str, Any] = {"description": text, "logic": logic}
        if requires:  # tells the data-flow check that the keys exist past this edge
            condition["requires_context_keys"] = list(requires)
        transition["conditions"] = [condition]
    return transition


def silent_state(state_id: str, **more: Any) -> dict[str, Any]:
    """A state that asks no model and says nothing, plus the fields of *more*."""
    return {
        "id": state_id,
        "description": state_id,
        "purpose": state_id,
        "response_instructions": "",
        **more,
    }


def call_chain(steps: Sequence[ChainStep]) -> dict[str, Any]:
    """The FSM body (``initial_state``, ``states``) of *steps*.

    A step that succeeds goes to the next one and the last to ``DONE``, a step that does
    not goes to ``FAILED``; both are terminal and no state speaks or asks a model. Step ids
    are the state ids; the caller keeps them off ``DONE`` and ``FAILED``.
    """
    states: dict[str, Any] = {}
    for position, step in enumerate(steps):
        onward = steps[position + 1].id if position + 1 < len(steps) else DONE
        result = f"step_{position}_result"
        call: dict[str, Any] = {
            "target": step.target,
            "inputs": {name: _expression(src) for name, src in step.inputs.items()},
            "on_failure": FAILED,
            "result_key": result,
        }
        if step.returns:
            call["returns"] = dict(step.returns)
        states[step.id] = silent_state(
            step.id,
            call=call,
            transitions=[
                edge(
                    onward, 100, status_in(result, "ok"), requires=sorted(step.returns)
                ),
                edge(FAILED, 200, status_in(result, "failed", "aborted")),
            ],
        )
    states[DONE] = silent_state(DONE, result={"status": "ok"})
    if steps:
        states[FAILED] = silent_state(FAILED, result={"status": "failed"})
    return {"initial_state": steps[0].id if steps else DONE, "states": states}
