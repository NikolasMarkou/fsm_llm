"""The op lane of a workflow or agent edit: ``set_*`` ops over the compact spec.

``ops.py`` edits an FSM by six ops over its spec. A workflow or an agent has a flat spec
(``specs.py``: ``name``, ``description`` and the ``steps`` of a workflow or ``extends``,
``task_template`` and ``options`` of an agent), so its ops set whole fields: ``set_info`` (both
kinds), ``set_steps`` (workflow: the whole new list of steps) and ``set_agent`` (agent: the fields
to change). Every field no op names stays as it was. This module holds what differs by kind (the
argument table, the argument checks, the apply, the rules and example text of the prompt and the
response format) and ``DocumentDialect``, the ``ops_fsm.OpDialect`` made of them; the loop, the
voiding rule and the caps are those of ``ops.py``.

Interface contract
------------------
``DocumentDialect(kind)``
  the dialect of an edit of a ``workflow`` or an ``agent``.
``op_args(kind) -> dict``
  the ``{op: (required, optional)}`` table of ``kind`` (``workflow`` or ``agent``).
``bad_arg(arg, value) -> str | None``
  why the argument ``arg`` is refused (the ending of 'argument X ...'), or None.
``apply_op(work, op, label) -> str | None``
  set the fields of the checked ``op`` on ``work`` (a copy) in place; the refusal line, or None.
``response_format(kind, targets) -> dict``
  the structured response of the edit call, the field schemas those of the build schema (``run``
  and ``extends`` an enum of the ids of ``targets``).
``rules(kind, targets) -> str``
  the op list, the closing rule and an example of the prompt of ``kind``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Sequence
from typing import Any

from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.meta.builders.executables import (
    REQUEST_PLACEHOLDER,
    Target,
    agent_bases,
    workflow_targets,
)
from fsm_llm.meta.definitions import ArtifactType
from fsm_llm.meta.prompts import build_response_format

from .ops_fsm import MAX_KEYS, OpDialect, _Added, _ArgTable, _response_format

__all__ = [
    "DocumentDialect",
    "apply_op",
    "bad_arg",
    "op_args",
    "response_format",
    "rules",
]

# DECISION plan-2026-12-15T161217-156336e1/D-019
# A workflow or agent edit is the op lane over three ops that set whole fields of the compact spec,
# not a second lane and not an op per step. Do NOT bring back a whole-spec rewrite
# (`MetaBuilderAgent.refine`) or an `adopt` that re-seeds an agent, do NOT add `add_step`,
# `remove_step` or an op per option (the steps of a workflow are one short list the model repeats
# whole and the check judges, as refine did), and do NOT let an FSM op or a role op into these tables.
_INFO = ((), ("name", "description"))
_ARGS: dict[str, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]] = {
    "workflow": {"set_info": _INFO, "set_steps": (("steps",), ())},
    "agent": {
        "set_info": _INFO,
        "set_agent": ((), ("extends", "task_template", "options")),
    },
}
MAX_STEPS = 40
_SCALARS = (str, bool, int, float)


def op_args(kind: str) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """The argument table of ``kind``; see the module contract."""
    return _ARGS[kind]


def bad_arg(arg: str, value: Any) -> str | None:
    """Why ``arg`` is refused, or None. Texts: ``name`` and ``extends`` are ids (64 characters),
    the others text (2000); what a step or an option may hold is judged by the spec model."""
    if arg == "steps":
        if not isinstance(value, list) or not all(isinstance(s, dict) for s in value):
            return "has the wrong type"
        return None if len(value) <= MAX_STEPS else f"has more than {MAX_STEPS} steps"
    if arg == "options":
        if not isinstance(value, dict) or not all(
            isinstance(k, str) and isinstance(v, _SCALARS) for k, v in value.items()
        ):
            return "has the wrong type"
        return None if len(value) <= MAX_KEYS else f"has more than {MAX_KEYS} options"
    if not isinstance(value, str):
        return "has the wrong type"
    cap = 64 if arg in ("name", "extends") else 2000
    return None if len(value) <= cap else f"is {len(value)} characters; at most {cap}"


def apply_op(work: dict[str, Any], op: dict[str, Any], label: str) -> str | None:
    """Set the fields of ``op`` on ``work``; see the module contract."""
    fields = {k: v for k, v in op.items() if k != "op"}
    if not fields:
        return f"{label}: no field to change"
    work.update(copy.deepcopy(fields))
    return None


def response_format(kind: str, targets: Sequence[Target]) -> dict[str, Any]:
    """The structured response of the edit call of ``kind``; see the module contract."""
    schema = build_response_format(ArtifactType(kind), targets)["json_schema"]["schema"]
    return _response_format(op_args(kind), schema["properties"])


def rules(kind: str, targets: Sequence[Target]) -> str:
    """The op list of ``kind`` for the edit prompt, ending with an example of a reply."""
    first = targets[0].id if targets else "<an allowed id>"
    last = targets[-1].id if targets else "<an allowed id>"
    if kind == "workflow":
        body = (
            "- set_steps: steps, the WHOLE new list of steps in the order they run (it "
            "replaces the old list: repeat every step the change does not touch exactly as it "
            "is above). Each step has id (a short lower_snake_case word), run (ONE id from the "
            "allowed run list, exactly) and reads (everything the step needs: input for the "
            "workflow's own input, and the ids of EARLIER steps whose answers it takes).\n"
        )
        example = {
            "note": "adds a second step",
            "ops": [
                {
                    "op": "set_steps",
                    "steps": [
                        {"id": "first", "run": first, "reads": ["input"]},
                        {"id": "second", "run": last, "reads": ["input", "first"]},
                    ],
                }
            ],
        }
    else:
        body = (
            "- set_agent: only the fields to change of extends (ONE id from the allowed extends "
            "list, exactly), task_template (the instructions the agent follows, with "
            f"{{{{{REQUEST_PLACEHOLDER}}}}} where the user's text goes) and options (the WHOLE "
            "options object: only options the chosen pattern lists, each with a value of the "
            "same kind as its default).\n"
        )
        example = {
            "note": "makes the answers shorter",
            "ops": [
                {
                    "op": "set_agent",
                    "task_template": f"Answer in one sentence: {{{{{REQUEST_PLACEHOLDER}}}}}",
                }
            ],
        }
    return (
        "- set_info: name and/or description (only the ones to change).\n"
        + body
        + "Use only these ops and only these arguments.\nExample:\n"
        + json.dumps(example)
    )


class DocumentDialect(OpDialect):
    """The ``set_*`` ops of a workflow or agent edit."""

    reads_registry = True

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.noun = kind

    @property
    def args(self) -> _ArgTable:
        return op_args(self.kind)

    def check_spec(self, spec: Any) -> None:
        if not isinstance(spec, dict):
            raise ValueError(f"spec must be a compact {self.kind} spec")

    def bad_arg(self, arg: str, value: Any) -> str | None:
        return bad_arg(arg, value)

    def apply(
        self, work: dict[str, Any], op: dict[str, Any], i: int, added: _Added
    ) -> str | None:
        return apply_op(work, op, self.label(i, op))

    def rules(self, targets: Sequence[Target]) -> str:
        return rules(self.kind, targets)

    def response_format(self, targets: Sequence[Target]) -> dict[str, Any]:
        return response_format(self.kind, targets)

    def scope_targets(
        self, registry: ExecutableRegistry, only: Iterable[str]
    ) -> tuple[Target, ...]:
        if self.kind == "workflow":
            return workflow_targets(registry, only)
        return agent_bases(registry)
