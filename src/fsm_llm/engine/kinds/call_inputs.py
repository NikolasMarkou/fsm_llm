"""Inputs: read what a ``call`` state declares, filter what a run or a child graph takes.

A call state declares ``inputs`` as a list of parent context key names, as a mapping
``{parameter: JsonLogic expression}``, or as a string naming the key that holds the whole
argument object. Every site that gathers inputs (the decision, the push of a frame, the run of
a primitive and the derivation after an approval ask) calls ``call_inputs``, so there is one
rule. ``filter_caller_inputs`` is the one filter of what a caller hands a callee.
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

__all__ = ["InputSide", "call_inputs", "filter_caller_inputs", "outcome_names"]


def call_inputs(
    config: CallApplication, data: Mapping[str, Any], *, copy_values: bool = False
) -> dict[str, Any] | None:
    """The values the target receives, by parameter name, or ``None`` when ANY is missing.

    - List form: ``data[name]``; a missing or ``None`` value is a missing input.
    - Mapping form: each expression is evaluated over a COPY of ``data`` plus the ``visits``
      overlay. Missing: an expression that yields ``None`` or that the evaluator refuses,
      and the redaction placeholder under a parameter whose NAME looks like a secret.
    - String form: the argument object ``{"var": <string>}`` reads. Absent or ``None`` is no
      arguments (``{}``); anything but a mapping of names the mapping form could declare is
      missing. A ``None`` ENTRY is a value (a tool's schema judges it).

    Nothing is written or logged: the text of an evaluator error never reaches a record.
    ``copy_values`` deep-copies each value, so the target gets a private copy.
    """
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


# A state rebuilt from the event log (``fork``, ``resume``) holds the placeholder where the secret was: never hand it to a tool or an approver as the value.
def _is_placeholder(name: str, value: Any) -> bool:
    return (
        isinstance(value, str)
        and value == REDACTED
        and is_forbidden_context_entry(name, "")
    )


def _argument_object(key: str, data: Mapping[str, Any]) -> dict[str, Any] | None:
    """The argument object at *key* as a new dict, ``{}`` when there is none, ``None`` when what
    is there cannot be the arguments of a call: not a mapping, over ``ARRIVAL_MAX_KEYS``
    entries, a key the mapping form could not declare, or a redaction placeholder."""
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


def outcome_names(definition: FSMDefinition) -> frozenset[str]:
    """The names no caller may seed: every result key and the first segment of a dotted one
    (``var`` splits on dots, so a gate on ``a.b`` also reads a value nested under ``a``)."""
    results = result_key_names(definition)
    return results | {key.split(".", 1)[0] for key in results}


class InputSide(str, Enum):
    """Who hands entries to whom; picks the refusals of ``filter_caller_inputs``."""

    FRAME = "frame"
    IN_PROCESS = "in_process"
    REMOTE = "remote"


# One filter, three sides, and `side` has no default: one union of refusals would drop the approval-policy inputs an in-process host seeds.
# Caller context never carries the approval grant or a run output; a forged remote key is dropped and logged, never a 400, and in-process internal keys stay.
# FRAME side: a caller entry named like the child's result key or declared output is dropped (it would skip the child's call); never tool inputs.
# A name the callee declares as input AND output is a pass-through and is kept; never extend that to a result key, an internal-prefixed or a secret-looking name.
# Secrecy is judged by the name, never the value; a `handler_only_keys` name the child does not declare as input is dropped; the caller checks missing inputs after.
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
    """What the receiver is handed of *inputs*, as a new dict (values are not copied).

    ``side`` says who hands the entries to whom and decides the refusals:

    - every side: a name in ``owned``, what the receiver writes for itself.
    - ``IN_PROCESS`` (a host seeding its own agent run): nothing else. Internal-prefixed and
      secret-looking names pass, because the host's approval policy reads them.
    - ``REMOTE`` (a client of ``AgentServer``): also every internal-prefixed name.
    - ``FRAME`` (a child graph; not the inputs of a tool): also an
      internal-prefixed name, a secret-looking NAME, a result key of ``definition`` (the
      callee) and the first dot segment of a dotted one, and, unless named in
      ``declared_inputs``, a name in ``outputs`` or in ``definition.handler_only_keys``.

    ``definition`` is required for ``FRAME``; it, ``outputs`` and ``declared_inputs`` are
    refused on the other sides (``ValueError``, as for a ``side`` that is no ``InputSide``).
    One log line names ``source`` and the dropped keys, never a value: a WARNING, or DEBUG
    with ``warn=False``.
    """
    if not isinstance(side, InputSide):
        raise ValueError(f"side must be an InputSide, got {side!r}")
    taken = frozenset(declared_inputs)
    returned = frozenset(outputs)
    refused = frozenset(owned)
    if side is InputSide.FRAME:
        if definition is None:
            raise ValueError("the FRAME side needs the definition of the callee")
        refused |= outcome_names(definition) | (
            returned.union(definition.handler_only_keys) - taken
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
