"""``StateResult`` and the arrival rules of a state (definition schema 5.0).

Layer ``core`` (plan 31d45e86, step 3). A state may carry five optional fields beside its kind:
``set`` (context key to a JsonLogic expression, evaluated in insertion order when the state is
entered), ``clear`` (keys dropped on entry, before ``set``), ``say`` (static text shown to the
user with no model call), ``result`` (a ``StateResult`` on a terminal state, the outcome the run
reports) and ``origin`` (written by a macro expander only). Core LOADS and JUDGES them here and
the analyses read them (``produced_keys``, G3); the engine applies them in a later step. None of
them is a state kind: a kind stays decided by its config field (``core.state_kinds``).

Interface contract:

- ``StateResult``: a frozen pydantic model, ``extra="forbid"``. ``status`` is a core ``Status``
  (default ``ok``), ``reason`` a core ``Reason`` or ``None``. It labels a terminal state; it is
  never read as an authorization.
- ``arrival_state_problem(state)``: the first rule one state breaks, as a message without the
  ``State '<id>':`` prefix, else ``None``. Read by ``getattr``. It refuses a ``set`` or ``clear``
  key that is not a public name (blank, internal-prefixed, reserved, ``visits``, secret-looking,
  too long: ``checked_public_names``, the one name rule of the host keys), a ``clear`` that lists a
  key twice, a ``set`` expression that is not well-formed JsonLogic over the operator allow-list
  (``check_logic_operators``, the one gate rule) and a ``result`` on a state that has
  transitions. The loader applies it for EVERY origin: a model-origin gate (G5, V7) adds the
  refusals that depend on who wrote the document, never fewer.
- ``arrival_problem(definition, result_keys)``: the cross-state rule: a ``set`` or ``clear`` key
  may not be a result key of the definition (``result_key_names``, handed in because
  ``fsm`` imports this module). The message starts with ``State '<id>':``.

Never raises on a loaded state or definition; ``FSMDefinition`` and ``State`` raise the messages
as ``ValueError``, so ``FSMValidator`` reports the same defects and is never stricter.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from fsm_llm.core.codes import Reason, Status

from .kinds import checked_public_names
from .transition import check_logic_operators

__all__ = ["StateResult", "arrival_problem", "arrival_state_problem"]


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
    assignments = getattr(state, "set", None)
    if assignments:
        try:
            checked_public_names(list(assignments), argument="set")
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

    *result_keys* are the ``result_key`` names of the definition (``result_key_names``): a
    ``set`` or ``clear`` may not write or drop one, because only the executor of its kind owns it.
    """
    for state in getattr(definition, "states", {}).values():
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
