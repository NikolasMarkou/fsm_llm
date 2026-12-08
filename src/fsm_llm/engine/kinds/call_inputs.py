"""The inputs of a child: read what a ``call`` state declares, filter what a child graph takes.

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
- ``filter_frame_inputs(inputs, definition, *, outputs=(), declared_inputs=()) -> dict[str, Any]``:
  the entries of ``inputs`` that a child GRAPH is handed, as a new dict (values not copied). Always
  dropped: an internal-prefixed name, a secret-looking NAME (the value is not read), a result key of
  ``definition`` (the callee) and the first dot segment of a dotted one. Also dropped, unless named
  in ``declared_inputs`` (what the callee declares to take): a name in ``outputs`` (the child keys
  that carry what the callee declares to return) and a name in ``definition.handler_only_keys``. One
  WARNING names the dropped keys, never a value. Never raises. Used by the push of a ``call`` and of
  a ``synthesize`` state, by ``FsmInstance.arun`` and by the ``run_procedure`` tool; not by
  ``push_fsm`` or by the inputs of any other tool.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import Any

from fsm_llm.constants import (
    CONTEXT_KEY_VISITS,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.core.definitions import CallStateConfig, FSMDefinition, result_key_names
from fsm_llm.core.definitions.arrival import visit_overlay
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.core.redaction import REDACTED
from fsm_llm.logging import logger

__all__ = ["call_inputs", "filter_frame_inputs"]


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


# DECISION plan-2026-12-07T214800-102f5b4a/D-003
# A child graph skips its own model call or tool when its result key is already set, and a value it
# was handed satisfies its declared output: so a caller's entry under such a name is dropped. Do NOT
# apply this to `push_fsm(context_to_pass=)` (host authority) or to the inputs of a tool (a tool
# takes a secret-named parameter). See decisions.md D-003.
# DECISION plan-2026-12-07T214800-102f5b4a/D-004
# Do NOT drop every declared output: a name the callee declares as input AND output is a
# pass-through that the loader and the synthesis gates accept, and dropping it fails the run. Do NOT
# extend that exemption to a result key, an internal-prefixed or a secret-looking name. See
# decisions.md D-004.
# DECISION plan-2026-12-07T214800-102f5b4a/D-005
# Do NOT judge secrecy by the value (an ordinary `sort_key` holding a hash was dropped), do NOT let a
# caller hand a child a `handler_only_keys` name it does not declare as an input (a parent, also a
# model-written one, would open the child's gate), and do NOT run a child that lost a required input:
# the caller of this filter checks for missing inputs AFTER it. See decisions.md D-005.
def filter_frame_inputs(
    inputs: Mapping[str, Any],
    definition: FSMDefinition,
    *,
    outputs: Iterable[str] = (),
    declared_inputs: Iterable[str] = (),
) -> dict[str, Any]:
    """What a child graph is handed of *inputs* (see the module docstring)."""
    results = result_key_names(definition)
    # `var` splits on dots, so a gate on `a.b` also reads a caller's nested value under `a`
    owned = (
        results
        | {key.split(".", 1)[0] for key in results}
        | (
            frozenset(outputs).union(definition.handler_only_keys)
            - frozenset(declared_inputs)
        )
    )
    kept: dict[str, Any] = {}
    dropped: list[str] = []
    for name, value in inputs.items():
        if (
            name in owned
            or has_internal_prefix(name)
            or is_forbidden_context_entry(name, "")
        ):
            dropped.append(name)
        else:
            kept[name] = value
    if dropped:
        logger.warning(
            f"FSM '{definition.name}' is not handed these inputs (internal, secret-looking, "
            "its own result keys, or output-only or handler-only keys): "
            f"{', '.join(sorted(dropped))}"
        )
    return kept
