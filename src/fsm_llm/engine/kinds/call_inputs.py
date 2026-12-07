"""The inputs of a ``call`` state: read the declared values, or evaluate their expressions.

Layer ``engine`` (plan 31d45e86, step 7, roadmap Phase 1.3). A call state declares ``inputs`` as
a list of parent context key names (each handed over under its own name) or, since definition
version 5.0, as a mapping ``{parameter: JsonLogic expression}``. The three sites that gather the
inputs (``CallExecutor`` at the decision, ``settle`` at the push of a frame, ``settle_primitive``
and the run of a primitive) all call ``call_inputs`` here, so there is one rule.

Interface contract:

- ``call_inputs(config, data, *, copy_values=False) -> dict[str, Any] | None``: the values the
  target receives, keyed by parameter name, in declaration order; ``None`` when ANY value is
  missing. ``config`` is a ``CallStateConfig``; ``data`` the context data of the frame (internal
  keys included: a gate and a ``set`` expression read the same mapping). The list form reads
  ``data[name]`` (a missing or ``None`` value is a missing input, as it always was). The mapping
  form evaluates each expression with the one evaluator ``core.expressions.evaluate_logic`` over
  a COPY of ``data`` plus the ``visits`` overlay (``visits.<state_id>``, the counts as they are
  now); an expression that yields ``None``, or that the evaluator refuses (a bad operand, the work
  bound), is a missing input, and so is the redaction placeholder ``"<redacted>"`` for a parameter
  whose NAME looks like a secret. Nothing is written and nothing is logged: the caller records the
  refusal (``inputs_missing``), and the text of an evaluator error never reaches a record.
  ``copy_values`` deep-copies each value (the push of a frame and the run of a primitive hand the
  target a private copy; the decision records its own JSON-safe copy).
- Never raises for a bad expression; ``copy_values`` raises what ``copy.deepcopy`` raises.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from fsm_llm.constants import CONTEXT_KEY_VISITS, is_forbidden_context_entry
from fsm_llm.core.definitions import CallStateConfig
from fsm_llm.core.definitions.arrival import visit_overlay
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.core.redaction import REDACTED

__all__ = ["call_inputs"]


def call_inputs(
    config: CallStateConfig, data: Mapping[str, Any], *, copy_values: bool = False
) -> dict[str, Any] | None:
    """The input values of a call, or ``None`` when one is missing (see the module docstring)."""
    declared = config.inputs
    values: dict[str, Any] = {}
    if isinstance(declared, dict):
        working = dict(data)
        working[CONTEXT_KEY_VISITS] = visit_overlay(data)
        for name, expression in declared.items():
            try:
                value = evaluate_logic(expression, working)
            except (
                Exception
            ):  # the evaluator's own bound, a bad operand: a missing input
                return None
            # Plan 791517ca D-005 (prose, no anchor token). A state rebuilt from the event log
            # (``fork``, ``resume``) holds the placeholder where the secret was: do NOT hand it
            # to a tool or an approver as if it were the value.
            if value is None or (
                isinstance(value, str)
                and value == REDACTED
                and is_forbidden_context_entry(name, "")
            ):
                return None
            values[name] = value
    else:
        for name in declared:
            value = data.get(name)
            if value is None:
                return None
            values[name] = value
    if not copy_values:
        return values
    return {name: copy.deepcopy(value) for name, value in values.items()}
