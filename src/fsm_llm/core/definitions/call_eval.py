"""``CallEval``: the third alternative of a call state, a graph that is a value.

Interface contract:

- ``CallEval(graph=<JsonLogic expression>, allow=(<names>,))``: ``graph`` is evaluated over the
  context of the frame (plus the ``visits`` overlay) when the call is pushed, and must yield an
  FSM definition as a JSON object; ``{"var": "procedure"}`` reads it from a key. ``allow`` is the
  closed list of tool and executable names the evaluated graph may use (empty: none). Frozen;
  unknown fields are refused. ``reads`` is the parent context keys the expression reads
  (``visits`` excluded).
- ``eval_problem(config) -> str | None``: why a ``CallStateConfig`` that sets ``eval`` cannot take
  what else it sets, else ``None``.

Core only loads it: the value is judged by ``core.verify.executable_model.judge_eval_graph`` and
run by ``engine/api/eval_run.py``.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from fsm_llm.constants import RESERVED_PUBLIC_CONTEXT_KEYS

from .extraction import checked_key_names
from .limits import (
    EXECUTABLE_ID_MAX_LENGTH,
    EXECUTABLE_ID_PATTERN,
    EXECUTABLE_MAX_ITEMS,
)
from .transition import (
    check_logic_operators,
    logic_has_unresolvable_reads,
    logic_referenced_keys,
)

__all__ = ["CallEval", "eval_problem"]


class CallEval(BaseModel):
    """The graph value a call state evaluates and the closed list of names it may use."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    graph: dict[str, Any]
    allow: tuple[str, ...] = Field(default=(), max_length=EXECUTABLE_MAX_ITEMS)

    @field_validator("graph", mode="before")
    @classmethod
    def _validate_graph(cls, value: object) -> object:
        if not isinstance(value, dict) or not value:
            raise ValueError(
                "call eval graph must be a JsonLogic expression, for example "
                '{"var": "procedure"}'
            )
        try:
            check_logic_operators(value)
            computed = logic_has_unresolvable_reads(value)
        except ValueError as error:
            raise ValueError(
                f"call eval graph is not valid JsonLogic: {error}"
            ) from error
        if computed:
            raise ValueError(
                "call eval graph reads a key by a computed or empty name (the key that holds "
                "the graph must be named in the expression)"
            )
        return value

    @field_validator("allow", mode="before")
    @classmethod
    def _validate_allow(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"call eval allow must be a list, not {value!r}")
        names = checked_key_names(value, argument="call eval allow")
        rule = re.compile(EXECUTABLE_ID_PATTERN)
        for name in names:
            if len(name) > EXECUTABLE_ID_MAX_LENGTH or not rule.fullmatch(name):
                raise ValueError(
                    f"call eval allow may hold only tool or executable names, not {name[:60]!r}"
                )
        return names

    @property
    def reads(self) -> tuple[str, ...]:
        """The context keys the graph expression reads, ``visits`` excluded."""
        return tuple(
            sorted(logic_referenced_keys(self.graph) - RESERVED_PUBLIC_CONTEXT_KEYS)
        )


def eval_problem(config: Any) -> str | None:
    """Why *config* (a ``CallStateConfig`` with ``eval`` set) is refused, or ``None``."""
    if config.spawn:
        return (
            "a call that evaluates a graph cannot spawn: a run of its own would shed the "
            "allow-list of the graph"
        )
    if config.preserve_history:
        return (
            "a call that evaluates a graph takes no preserve_history: the graph is data and "
            "is handed only the declared inputs"
        )
    if isinstance(config.inputs, str):
        return (
            "a call that evaluates a graph names its inputs (a list or a mapping), not the "
            "key of an argument object"
        )
    return None
