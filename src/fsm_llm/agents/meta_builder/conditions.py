"""The closed ``when`` grammar of an FSM build reply: a model-written gate compiled to a loader-valid condition (plan 276ef57a, D-002).

``compile_when`` is the one place a model-written value becomes transition logic. The model writes
``{key, op, value}`` (strings); code checks the key (``check_context_key``), the op (the closed
``META_WHEN_OPS`` list) and the value, and returns one condition dict for
``FSMArtifactBuilder.add_transition(conditions=[...])``. Nothing else of a reply reaches logic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from fsm_llm.agents.constants import META_WHEN_OPS, MetaDefaults
from fsm_llm.agents.exceptions import BuilderError
from fsm_llm.agents.meta_builders.fsm import check_context_key

# A plain decimal number, the rule the evaluator's own comparisons use for a numeric string:
# no "inf", "nan", "1_000" or non-ASCII digits.
_NUMBER = re.compile(r"[+-]?[0-9]+(\.[0-9]+)?")

_ORDERED = frozenset({">", ">=", "<", "<="})

# The fix each refusal teaches, in the words of the ``when`` grammar (the model reads them in
# the repair turn). A 9b given only "needs a value" kept the same gate two rounds running.
_IN_HINT = "write value as a comma separated list of the allowed values, such as low,medium,high"
_VALUE_HINT = (
    "exists takes no value, and the other branch of a decision is an edge with no when "
    "(the default, tried last)"
)


class ConditionError(BuilderError):
    """A ``when`` gate that cannot be compiled: an op outside the list or a bad value."""


def _needs_value(op: str) -> ConditionError:
    """The refusal of a blank or missing ``value`` for ``op``, with its fix."""
    hint = _IN_HINT if op == "in" else _VALUE_HINT
    return ConditionError(
        f"Condition op '{op}' needs a value: {hint}", action="compile_when"
    )


def _number(value: str, op: str) -> int | float:
    """``value`` as a JSON number for an ordered ``op``; ``ConditionError`` when it is not one."""
    if not _NUMBER.fullmatch(value):
        raise ConditionError(
            f"Condition op '{op}' needs a number, got {value[:40]!r}",
            action="compile_when",
        )
    return float(value) if "." in value else int(value)


def _members(value: str) -> list[str]:
    """The comma list of an ``in`` gate, stripped; ``ConditionError`` when it is empty."""
    members = [part.strip() for part in value.split(",") if part.strip()]
    if not members:
        raise ConditionError(
            f"Condition op 'in' needs at least one value: {_IN_HINT}",
            action="compile_when",
        )
    return members


def compile_when(when: Mapping[str, Any]) -> dict[str, Any]:
    """Compile ``{key, op, value}`` to one condition dict, or raise.

    # DECISION plan-2026-11-28T175224-276ef57a/D-002
    # The model writes three fields and code writes the logic. Do NOT accept raw
    # JsonLogic (or any entry of ``when`` beyond ``key``, ``op``, ``value``) from a
    # reply, do NOT widen the op list or add ``and``/``or``/nesting without a new
    # decision, and do NOT parse a number out of text for ``==``: a small model fails
    # at nested logic, and a model-written operator, variable or key is the
    # model-writes-logic hole this grammar closes.

    Contract: ``when`` is the parsed ``when`` object of a transition (``key`` and ``op``
    strings, ``value`` a string or a number). Returns
    ``{"description", "requires_context_keys": [key], "logic"}`` (no ``logic`` for
    ``exists``): the key is required, so the edge cannot pass before the data is there.
    ``==`` and ``!=`` keep the value as text (the evaluator compares loosely), the ordered
    ops need a number, ``in`` takes a comma list, ``exists`` ignores ``value``. Raises
    ``BuilderError`` for a bad key and ``ConditionError`` for an op outside
    ``META_WHEN_OPS`` or a blank, over-long or non-numeric value. Any other entry of
    ``when`` (a raw ``logic`` included) is ignored.
    """
    key = check_context_key(when.get("key"))
    op = when.get("op")
    if not isinstance(op, str) or op.strip() not in META_WHEN_OPS:
        raise ConditionError(
            f"Condition op {op!r} is not one of {', '.join(META_WHEN_OPS)}",
            action="compile_when",
        )
    op = op.strip()
    if op == "exists":
        return {"description": f"{key} is given", "requires_context_keys": [key]}
    raw = when.get("value")
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        raise _needs_value(op)
    value = str(raw).strip()
    if not value:
        raise _needs_value(op)
    if len(value) > MetaDefaults.MAX_WHEN_VALUE_CHARS:
        raise ConditionError(
            f"Condition value is over {MetaDefaults.MAX_WHEN_VALUE_CHARS} characters",
            action="compile_when",
        )
    operand: Any
    if op in _ORDERED:
        operand = _number(value, op)
    elif op == "in":
        operand = _members(value)
    else:
        operand = value
    return {
        "description": f"{key} {op} {value}"[:200],
        "requires_context_keys": [key],
        "logic": {op: [{"var": key}, operand]},
    }
