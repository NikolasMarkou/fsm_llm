"""``StateResult`` and the arrival rules of a state (definition schema 5.0).

Beside its kind a state may carry five optional fields: ``set`` (context key to a JsonLogic
expression, evaluated in insertion order when the state is entered), ``clear`` (keys dropped
on entry, before ``set``), ``say`` (static text shown to the user with no model call),
``result`` (a ``StateResult`` on a terminal state, the outcome the run reports) and
``origin`` (written by the template expander). This module loads and judges them, the
analyses read them and the engine applies them. None of them is a state kind: a kind is
decided by its config field alone (``core.state_kinds``).

Interface contract:

- ``StateResult``: frozen, ``extra="forbid"``; ``status`` is a core ``Status`` (default
  ``ok``), ``reason`` a core ``Reason`` or ``None``. It labels a terminal state and is never
  read as an authorization.
- ``arrival_state_problem(state)``: the first rule one state breaks, as a message without the
  ``State '<id>':`` prefix, else ``None``; reads by ``getattr``. It refuses a ``say`` beside
  ``response_instructions`` (two reply sources); a ``set`` or ``clear`` key that is not a
  public name (``checked_public_names``, the one name rule of the host keys: blank,
  internal-prefixed, reserved, ``visits``, secret-looking and over-long names are refused;
  ``agent_trace`` is allowed in a ``set`` only); a ``clear`` that lists a key twice; a
  ``set`` expression that is not well-formed JsonLogic over the operator allow-list
  (``check_logic_operators``, the one gate rule); and a ``result`` on a state with
  transitions. The loader applies it to EVERY origin: a model-origin gate (G5, V7) adds the
  refusals that depend on who wrote the document and never removes one.
- ``arrival_problem(definition, result_keys)``: the cross-state rule: no ``set`` or
  ``clear`` key may be a result key of the definition (``result_key_names``, handed in
  because ``fsm`` imports this module). The message starts with ``State '<id>':``.
- The visit counter: the engine keeps the counts under the internal key ``_visits`` and a
  gate or expression reads them as ``visits.<state_id>`` through ``visit_overlay(data)`` (a
  ``VisitCounts``; an unvisited state reads 0). The engine counts only when
  ``definition_counts_visits(definition)`` says so, so the context of any other definition
  gains no key; ``definition_reads_visits(definition)`` is the narrower answer (something reads
  the counter), which the dwell rule of the run loops asks. ``checked_visits(value,
  state_ids)`` is the one shape rule for counts read from a file (a session or a log).

Nothing here raises on a loaded state or definition. ``FSMDefinition`` and ``State`` raise
the messages as ``ValueError``, so ``FSMValidator`` reports the same defects and is never
stricter than the loader.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from fsm_llm.constants import (
    CONTEXT_KEY_AGENT_TRACE,
    CONTEXT_KEY_VISITS,
    CONTEXT_KEY_VISITS_INTERNAL,
)
from fsm_llm.core.codes import Reason, Status

from .kinds import checked_public_names
from .limits import SYNTHESIZE_ORIGIN
from .transition import (
    check_logic_operators,
    logic_has_unresolvable_reads,
    logic_referenced_keys,
)

__all__ = [
    "StateResult",
    "VisitCounts",
    "arrival_problem",
    "arrival_state_problem",
    "checked_visits",
    "definition_counts_visits",
    "definition_reads_visits",
    "visit_overlay",
]


class StateResult(BaseModel):
    """The outcome a terminal state reports (``State.result``).

    ``status`` is how the run ended (a core ``Status``), ``reason`` why it is not ``ok`` (a core
    ``Reason``, optional). A claim of the definition: it labels the state and authorizes
    nothing. Valid only on a state with no transitions.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Status = Field(
        default=Status.OK,
        description="How the run ends in this terminal state (a core Status value)",
    )
    reason: Reason | None = Field(
        default=None,
        description="Why the status is not ok (a core Reason value), when it is not",
    )


def arrival_state_problem(state: Any) -> str | None:
    """The first arrival rule *state* breaks, else ``None`` (see the module contract)."""
    if getattr(state, "say", None) is not None and (
        getattr(state, "response_instructions", None) is not None
    ):
        return (
            "say and response_instructions are two reply sources: a state sets one "
            "(say is static text, no model call)"
        )
    assignments = getattr(state, "set", None)
    if assignments:
        # `agent_trace` is the one framework key a `set` may write: the trace an agent document
        # keeps (an agent graph builds each entry with `obj`), plan 984b4c50 D-005. A `clear`
        # and a `result_key` still refuse it, and the model-origin gates (G5, V7) refuse it in
        # both places, so a model-written document never writes the trace.
        try:
            checked_public_names(
                [name for name in assignments if name != CONTEXT_KEY_AGENT_TRACE],
                argument="set",
            )
        except ValueError as error:
            return str(error)
        for key, expression in assignments.items():
            try:
                check_logic_operators(expression)
            except ValueError as error:
                return f"set expression of {key!r} is not valid JsonLogic: {error}"
    cleared = getattr(state, "clear", None)
    if cleared:
        try:
            names = checked_public_names(cleared, argument="clear")
        except ValueError as error:
            return str(error)
        if len(names) != len(cleared):
            return "clear lists a key more than once"
    if getattr(state, "result", None) is not None and getattr(
        state, "transitions", None
    ):
        return "result is valid only on a terminal state (one with no transitions)"
    return None


def arrival_problem(definition: Any, result_keys: Collection[str]) -> str | None:
    """The first cross-state arrival rule *definition* breaks, else ``None``.

    *result_keys* are the ``result_key`` names of the kinds of the definition: a ``set`` or
    ``clear`` may not write or drop one, because only the executor of its kind owns it. A state
    emitted by the ``synthesize`` form is exempt: it writes the result key the author gave the
    form, which another state may share.
    """
    for state in getattr(definition, "states", {}).values():
        if getattr(state, "origin", None) == SYNTHESIZE_ORIGIN:
            continue
        touched = [
            *(getattr(state, "set", None) or ()),
            *(getattr(state, "clear", None) or ()),
        ]
        clash = sorted({key for key in touched if key in result_keys})
        if clash:
            return (
                f"State '{state.id}': set or clear names {clash}, a result key of the "
                "definition (only its kind writes it)"
            )
    return None


class VisitCounts(dict[str, int]):
    """The ``visits`` overlay: state id to the number of arrivals, 0 for a state not yet entered.

    A plain ``dict`` whose ``__missing__`` is 0, so ``{"var": "visits.<state_id>"}`` reads 0 for a
    state never visited (``get_var`` indexes the mapping). Built per evaluation by
    ``visit_overlay``; never stored (the stored form is the plain dict under ``_visits``).
    """

    def __missing__(self, key: str) -> int:
        return 0


def visit_overlay(data: Mapping[str, Any]) -> VisitCounts:
    """The ``visits`` value a gate or ``set`` expression reads, from the context *data*.

    Contract: *data* is a context mapping (``context.data`` or its merge); the counts are the
    mapping under ``_visits``. A missing or malformed entry gives an empty overlay (every state
    reads 0), a count that is not a non-negative ``int`` is left out. Never raises, returns a new
    object each call.
    """
    stored = data.get(CONTEXT_KEY_VISITS_INTERNAL)
    if not isinstance(stored, Mapping):
        return VisitCounts()
    return VisitCounts(
        {
            key: count
            for key, count in stored.items()
            if isinstance(key, str) and type(count) is int and count >= 0
        }
    )


def checked_visits(value: Any, state_ids: Collection[str]) -> dict[str, int]:
    """The counts of *value* that name a state of *state_ids* with a non-negative ``int``.

    Contract: for counts read from a file (a saved session, an event log), where nothing is
    trusted: anything that is not a mapping gives ``{}``; a key that names no state, a ``bool``,
    a float or a negative count is dropped. Returns a new dict. Never raises.
    """
    if not isinstance(value, Mapping):
        return {}
    return {
        key: count
        for key, count in value.items()
        if isinstance(key, str)
        and key in state_ids
        and type(count) is int
        and count >= 0
    }


# Identity-keyed memo of the two visit answers of a definition (it is loaded once and read on every
# transition and every round of a run loop): `(definition, counts, reads)`, the definition held so
# an id is never reused for another. Bounded by clearing; plain dict operations only, no lock.
_VISITS_MEMO: dict[int, tuple[Any, bool, bool]] = {}
_VISITS_MEMO_LIMIT = 256


def definition_counts_visits(definition: Any) -> bool:
    """Whether the engine keeps the visit counter for *definition*.

    Contract: *definition* is a loaded ``FSMDefinition``. True when the definition reads
    ``visits`` (``definition_reads_visits``), or a state has ``set``, ``clear`` or ``say``;
    False otherwise, and then the engine writes no ``_visits`` key, so the context, snapshots
    and log blobs of such a definition hold nothing for it. The answer is memoized per
    definition object. Never raises.
    """
    return _visits_answers(definition)[0]


def definition_reads_visits(definition: Any) -> bool:
    """Whether anything of *definition* can read the visit counter.

    Contract: *definition* is a loaded ``FSMDefinition``. True when a gate, a ``set`` expression
    or a ``call`` or ``parallel`` input expression reads ``visits`` (a computed read name counts:
    it may name it); every other place takes a key NAME, and ``visits`` is no valid one. A
    counter that a definition keeps but never reads (``set``, ``clear`` or ``say`` alone) can
    change no decision, so the dwell rule of the run loops compares it only when this is True
    (plan 9ee64bbc D-019). Memoized with ``definition_counts_visits``. Never raises.
    """
    return _visits_answers(definition)[1]


def _visits_answers(definition: Any) -> tuple[bool, bool]:
    """``(counts, reads)`` of *definition*, from the memo or one scan."""
    entry = _VISITS_MEMO.get(id(definition))
    if entry is not None and entry[0] is definition:
        return entry[1], entry[2]
    reads = _scan_reads_visits(definition)
    counts = reads or _has_arrival_effects(definition)
    if len(_VISITS_MEMO) >= _VISITS_MEMO_LIMIT:
        _VISITS_MEMO.clear()
    _VISITS_MEMO[id(definition)] = (definition, counts, reads)
    return counts, reads


def _reads_visits(logic: Any) -> bool:
    try:
        return CONTEXT_KEY_VISITS in logic_referenced_keys(
            logic
        ) or logic_has_unresolvable_reads(logic)
    except ValueError:  # malformed logic: the loader refuses it, fail closed here
        return True


def _applications(state: Any) -> list[Any]:
    """The calls a state applies: its ``call``, or the branches (or the ``map``) of its
    ``parallel``."""
    parallel = getattr(state, "parallel", None)
    return [
        getattr(state, "call", None),
        *(getattr(parallel, "branches", None) or ()),
        getattr(parallel, "map", None),
    ]


def _has_arrival_effects(definition: Any) -> bool:
    """True when a state has ``set``, ``clear`` or ``say`` (the engine then keeps the counter)."""
    return any(
        getattr(state, "set", None)
        or getattr(state, "clear", None)
        or getattr(state, "say", None) is not None
        for state in getattr(definition, "states", {}).values()
    )


def _scan_reads_visits(definition: Any) -> bool:
    for state in getattr(definition, "states", {}).values():
        assignments = getattr(state, "set", None)
        if isinstance(assignments, Mapping) and any(
            _reads_visits(expression) for expression in assignments.values()
        ):
            return True
        for application in _applications(state):
            inputs = getattr(application, "inputs", None)
            if isinstance(inputs, Mapping) and any(
                _reads_visits(expression) for expression in inputs.values()
            ):
                return True  # a call or branch input expression reads the counter
        for transition in getattr(state, "transitions", None) or ():
            for condition in getattr(transition, "conditions", None) or ():
                if _reads_visits(getattr(condition, "logic", None)):
                    return True
    return False
