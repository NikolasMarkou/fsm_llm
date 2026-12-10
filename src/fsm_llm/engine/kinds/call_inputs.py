"""Inputs: read what a ``call`` state declares, filter what a run or a child graph takes.

A call state declares ``inputs`` as a list of parent context key names (each handed over under
its own name), as a mapping ``{parameter: JsonLogic expression}``, or as a string naming the
key that holds the whole argument object (the last two need definition version 5.0). Every site
that gathers inputs (the decision of ``CallExecutor``, the push of a frame, the run of a
primitive and the derivation after an approval ask) calls ``call_inputs``, so there is one
rule.

Interface contract:

- ``call_inputs(config, data, *, copy_values=False) -> dict[str, Any] | None``: the values the
  target receives, keyed by parameter name, in declaration order; ``None`` when ANY value is
  missing. ``config`` is a ``CallApplication`` (a ``CallStateConfig`` or one branch of a ``parallel`` state); ``data`` the context data of the frame (internal
  keys included: a gate and a ``set`` expression read the same mapping).

  - List form: ``data[name]``; a missing or ``None`` value is a missing input.
  - Mapping form: each expression is evaluated with ``core.expressions.evaluate_logic`` over a
    COPY of ``data`` plus the ``visits`` overlay (``visits.<state_id>``, the counts as they are
    now). A missing input: an expression that yields ``None`` or that the evaluator refuses,
    and the redaction placeholder ``"<redacted>"`` for a parameter whose NAME looks like a
    secret.
  - String form: what ``{"var": <string>}`` reads, the argument object. An absent or ``None``
    object is no arguments (``{}``). The result is ``None`` for anything but a mapping of at
    most ``ARRIVAL_MAX_KEYS`` entries whose keys are parameter names the mapping form could
    declare (public and non-reserved; a secret-looking name is allowed), and for a redaction
    placeholder under a secret-looking name. A ``None`` ENTRY is a value (a tool's schema
    judges it).

  Nothing is written and nothing is logged: the caller records the refusal
  (``inputs_missing``), and the text of an evaluator error never reaches a record.
  ``copy_values`` deep-copies each value (the push of a frame and the run of a primitive hand
  the target a private copy). Never raises for a bad expression; with ``copy_values`` it raises
  what ``copy.deepcopy`` raises.
- ``filter_caller_inputs(inputs, *, side, source, owned=(), definition=None, outputs=(),
  declared_inputs=(), warn=True) -> dict``: the one filter of what a caller hands over, as a new
  dict (``None`` is empty, values not copied, the input never mutated). ``side`` (``InputSide``,
  required) says who hands the entries to whom, and decides the refusals:

  - every side: a name in ``owned``, what the receiver writes for itself (an agent passes its
    run outputs and the approval keys, ``fsm_llm.agents.outcome.run_owned_keys``).
  - ``IN_PROCESS`` (a host seeding its own agent run): nothing else. Internal-prefixed and
    secret-looking names pass, because the host's approval policy and handlers read them (core
    keeps both out of prompts).
  - ``REMOTE`` (a client of ``AgentServer``): also every internal-prefixed name.
  - ``FRAME`` (a child GRAPH: the push of a ``call`` and of a ``synthesize`` state,
    ``FsmInstance.arun`` and the ``run_procedure`` tool; not ``push_fsm`` and not the inputs of
    any other tool): also an internal-prefixed name, a secret-looking NAME (the value is not
    read), a result key of ``definition`` (the callee) and the first dot segment of a dotted one,
    and, unless named in ``declared_inputs`` (what the callee declares to take), a name in
    ``outputs`` (the child keys that carry what the callee declares to return) and a name in
    ``definition.handler_only_keys``.

  ``definition`` is required for ``FRAME``; it, ``outputs`` and ``declared_inputs`` are refused
  on the other sides. ``ValueError`` for those two mistakes and for a ``side`` that is no
  ``InputSide``; nothing else raises for ``str`` names. One line names ``source`` and the dropped
  keys, never a value: a WARNING, or DEBUG with ``warn=False`` (a drop that is expected).
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Any

from fsm_llm.constants import (
    CONTEXT_KEY_VISITS,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.core.definitions import CallApplication, FSMDefinition, result_key_names
from fsm_llm.core.definitions.arrival import visit_overlay
from fsm_llm.core.definitions.kinds import checked_public_names
from fsm_llm.core.definitions.limits import ARRIVAL_MAX_KEYS
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.core.redaction import REDACTED
from fsm_llm.logging import logger

__all__ = ["InputSide", "call_inputs", "filter_caller_inputs"]


def call_inputs(
    config: CallApplication, data: Mapping[str, Any], *, copy_values: bool = False
) -> dict[str, Any] | None:
    """The input values of a call, or ``None`` when one is missing (see the module docstring)."""
    declared = config.inputs
    values: dict[str, Any] = {}
    if isinstance(declared, str):
        found = _argument_object(declared, data)
        if found is None:
            return None
        values = found
    elif isinstance(declared, dict):
        working = dict(data)
        working[CONTEXT_KEY_VISITS] = visit_overlay(data)
        for name, expression in declared.items():
            try:
                value = evaluate_logic(expression, working)
            except (
                Exception
            ):  # the evaluator's own bound, a bad operand: a missing input
                return None
            if value is None or _is_placeholder(name, value):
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


# Plan 791517ca D-005 (prose, no anchor token). A state rebuilt from the event log
# (``fork``, ``resume``) holds the placeholder where the secret was: do NOT hand it
# to a tool or an approver as if it were the value.
def _is_placeholder(name: str, value: Any) -> bool:
    return (
        isinstance(value, str)
        and value == REDACTED
        and is_forbidden_context_entry(name, "")
    )


def _argument_object(key: str, data: Mapping[str, Any]) -> dict[str, Any] | None:
    """The argument object at *key* as a new dict, ``{}`` when there is none, ``None`` when what
    is there cannot be the arguments of a call (see the module docstring)."""
    try:
        found = evaluate_logic({"var": key}, dict(data))
    except Exception:  # the evaluator's own bound: a missing input
        return None
    if found is None:
        return {}
    if not isinstance(found, Mapping) or len(found) > ARRIVAL_MAX_KEYS:
        return None
    # the names are chosen at run time (often by a model): the loader's rule for the mapping
    # form is applied here, so no name a document could not declare reaches a target
    try:
        checked_public_names(list(found), argument="call inputs", secret_ok=True)
    except ValueError:
        return None
    if any(_is_placeholder(name, value) for name, value in found.items()):
        return None
    return dict(found)


class InputSide(str, Enum):
    """Who hands entries to whom; picks the refusals of ``filter_caller_inputs``."""

    FRAME = "frame"
    IN_PROCESS = "in_process"
    REMOTE = "remote"


# DECISION plan-2026-12-08T223831-e2f26d0e/D-012
# One filter, three sides. Do NOT merge the sides into one union of refusals: an in-process host
# hands its approval policy inputs such as `_sensitive` (or a secret-named flag) in the context it
# seeds, and dropping them makes the policy answer "no approval needed" for a tool it gates today.
# Do NOT give `side` a default, and do NOT build a second filter beside this one. See decisions.md
# D-012.
# DECISION plan-2026-09-29T103145-06a5ec0a/D-002
# Caller context may not carry the driver-only approval grant or any run output (`owned`). A forged
# `_approval_granted` plus `tool_name`/`tool_input` ran a gated tool with the callback never asked;
# forged `observation_count`/`should_terminate`/`final_answer` gave success with zero tools. Do NOT
# blanket-drop internal-prefix keys for in-process callers: only `AgentServer` is `REMOTE`. Do NOT
# answer a forged remote key with 400 either: clients that echo context would break; the drop is
# logged instead. See decisions.md D-002.
# DECISION plan-2026-12-07T214800-102f5b4a/D-003
# (FRAME side, as the two anchors below) A child graph skips its own model call or tool when its
# result key is already set, and a value it was handed satisfies its declared output: so a caller's
# entry under such a name is dropped. Do NOT apply this to `push_fsm(context_to_pass=)` (host
# authority) or to the inputs of a tool (a tool takes a secret-named parameter). See decisions.md
# D-003.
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
def filter_caller_inputs(
    inputs: Mapping[str, Any] | None,
    *,
    side: InputSide,
    source: str,
    owned: Iterable[str] = (),
    definition: FSMDefinition | None = None,
    outputs: Iterable[str] = (),
    declared_inputs: Iterable[str] = (),
    warn: bool = True,
) -> dict[str, Any]:
    """What the receiver is handed of *inputs* (see the module docstring)."""
    if not isinstance(side, InputSide):
        raise ValueError(f"side must be an InputSide, got {side!r}")
    taken = frozenset(declared_inputs)
    returned = frozenset(outputs)
    refused = frozenset(owned)
    if side is InputSide.FRAME:
        if definition is None:
            raise ValueError("the FRAME side needs the definition of the callee")
        results = result_key_names(definition)
        # `var` splits on dots, so a gate on `a.b` also reads a caller's nested value under `a`
        refused |= (
            results
            | {key.split(".", 1)[0] for key in results}
            | (returned.union(definition.handler_only_keys) - taken)
        )
    elif definition is not None or returned or taken:
        raise ValueError(
            f"definition, outputs and declared_inputs belong to the FRAME side, not {side.value}"
        )
    kept: dict[str, Any] = {}
    dropped: list[str] = []
    for name, value in (inputs or {}).items():
        if name in refused or _refused_by_name(name, side):
            dropped.append(str(name))
        else:
            kept[name] = value
    if dropped:
        log = logger.warning if warn else logger.debug
        log(
            f"{source}: dropped keys a caller may not set: {', '.join(sorted(dropped))}"
        )
    return kept


def _refused_by_name(name: str, side: InputSide) -> bool:
    """Whether *side* refuses *name* for what the name is, whoever owns it."""
    if side is InputSide.IN_PROCESS:
        return False
    if side is InputSide.REMOTE:
        return isinstance(name, str) and has_internal_prefix(name)
    return has_internal_prefix(name) or is_forbidden_context_entry(name, "")
