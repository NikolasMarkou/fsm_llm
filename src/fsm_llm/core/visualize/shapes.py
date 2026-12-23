"""Shape checks and small readers shared by the ASCII renderer and the graph exporters.

``_require_definition_shapes``, ``_require_initial_state`` and
``_require_valid_transition_targets`` are the one malformed-input contract of every
renderer; the rest reads the optional state fields.
"""

from __future__ import annotations

from typing import Any

# What an FSM without a name is called in every renderer.
_DEFAULT_NAME = "Unnamed FSM"


def _transitions_of(state: dict[str, Any]) -> list[dict[str, Any]]:
    """A state's transitions, with an explicit ``"transitions": null`` read as none
    (``.get(k, [])`` would return that ``None``).

    Any other value is returned as is, so a falsy non-list (``{}``, ``""``) reaches
    ``_require_definition_shapes`` and is refused, not read as terminal.
    """
    transitions = state.get("transitions")
    return [] if transitions is None else transitions


def _one_line(value: Any, default: str) -> str:
    """``value`` as a single display line: whitespace runs (newlines included) collapse to one
    space, so a multi-line FSM name cannot break the header box; a missing or blank value
    falls back to ``default``.
    """
    return " ".join(str(value).split()) if value else default


def _role_tag(role: Any) -> str:
    """``[role: name]``, the text of the role mark in every rendering, ``""`` for no role.

    The one place the mark is spelled: the Mermaid, DOT and ASCII renderers call it only for
    a state that wears a role, so a state with no role adds no byte to any output. A value
    that is not non-empty text is no role.
    """
    return f"[role: {_one_line(role, '')}]" if role and isinstance(role, str) else ""


def _is_terminal(state: dict[str, Any]) -> bool:
    """The one terminal rule: a state without transitions."""
    return not _transitions_of(state)


def _known_states_hint(states: dict[str, Any]) -> str:
    """``defined states: 'a', 'b', ...`` (the first five ids, sorted)."""
    known = ", ".join(repr(s) for s in sorted(states)[:5]) or "<none>"
    suffix = ", ..." if len(states) > 5 else ""
    return f"defined states: {known}{suffix}"


def _key_list(value: Any, what: str) -> list[str]:
    """``value`` (``None`` is none) as a list of context key names, or ``ValueError``."""
    keys = value or []
    if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
        raise ValueError(f"{what} must be a list of strings, got {value!r}")
    return keys


def _require_definition_shapes(states: Any) -> None:
    """Reject a definition whose ``states`` or their parts are not mappings.

    Args:
        states: the FSM's ``states`` value, as read from the definition.

    Raises:
        ValueError: ``states`` is not a dict, a state is not a dict, a
            state's ``transitions`` is not a list, or a transition is not a
            dict, a transition's ``conditions`` is not a list, or a condition
            is not a dict. The message names the state.
    """
    if not isinstance(states, dict):
        raise ValueError(f"'states' must be a mapping, got {type(states).__name__}")
    for state_id, state in states.items():
        if not isinstance(state, dict):
            raise ValueError(
                f"State {state_id!r} must be a mapping, got {type(state).__name__}"
            )
        transitions = _transitions_of(state)
        if not isinstance(transitions, list):
            raise ValueError(
                f"'transitions' of state {state_id!r} must be a list, "
                f"got {type(transitions).__name__}"
            )
        for transition in transitions:
            if not isinstance(transition, dict):
                raise ValueError(
                    f"A transition of state {state_id!r} must be a mapping, "
                    f"got {type(transition).__name__}"
                )
            conditions = transition.get("conditions")
            if conditions is not None and not isinstance(conditions, list):
                raise ValueError(
                    f"'conditions' of a transition of state {state_id!r} must be "
                    f"a list, got {type(conditions).__name__}"
                )
            for condition in conditions or []:
                if not isinstance(condition, dict):
                    raise ValueError(
                        f"A condition of state {state_id!r} must be a mapping, "
                        f"got {type(condition).__name__}"
                    )


def _require_text_fields(fsm_data: dict[str, Any]) -> None:
    """Reject a definition whose optional text fields hold something but text.

    Every style of ``visualize_fsm_ascii`` reads these fields as text (a ``None`` or an
    absent one is read as empty). Called after ``_require_definition_shapes``, by the ASCII
    renderer only: the graph exporters refuse the same input through pydantic.

    Args:
        fsm_data: the whole FSM definition; ``_require_definition_shapes`` has already
            passed over its ``states``.

    Raises:
        ValueError: ``description``, ``purpose`` or ``persona`` of the definition,
            ``description`` or ``purpose`` of a state, or ``description`` of a transition
            is not text. The message names the field and, for a state or a transition,
            the state.
    """

    def check(owner: dict[str, Any], field: str, where: str) -> None:
        value = owner.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(
                f"{field!r} of {where} must be text, got {type(value).__name__}"
            )

    for field in ("description", "purpose", "persona"):
        check(fsm_data, field, "the definition")
    for state_id, state in fsm_data.get("states", {}).items():
        for field in ("description", "purpose"):
            check(state, field, f"state {state_id!r}")
        for transition in _transitions_of(state):
            check(transition, "description", f"a transition of state {state_id!r}")


def _require_initial_state(states: dict[str, Any], initial_state: str) -> None:
    """Reject an FSM whose ``initial_state`` is not a key of ``states``.

    Args:
        states: the FSM's ``states`` mapping.
        initial_state: the FSM's declared ``initial_state`` id.

    Raises:
        ValueError: naming both fields, if the id is absent or is not text.
    """
    # This guard runs here, before `build_graph_representation`, for every style; never skip unknown ids instead (hides a malformed definition).
    # A non-text id (a list or a dict is unhashable) is the same documented ValueError,
    # never the TypeError of the `in` test below.
    if not isinstance(initial_state, str):
        raise ValueError(
            f"'initial_state' must be text, got {type(initial_state).__name__}"
        )
    if initial_state in states:
        return
    raise ValueError(
        f"initial_state {initial_state!r} is not present in 'states' "
        f"({_known_states_hint(states)})"
    )


def _require_valid_transition_targets(states: dict[str, Any]) -> None:
    """Reject an FSM whose transitions name a ``target_state`` absent from ``states``.

    Args:
        states: the FSM's ``states`` mapping.

    Raises:
        ValueError: naming both the source state and the missing target, or the
            source state when a ``target_state`` is not text.
    """
    # Sweeps every state before any section is built; never delete it or wire in `FSMValidator` instead (nothing forces the validator first).
    for state_id, state in states.items():
        for transition in _transitions_of(state):
            target = transition.get("target_state", "")
            # Same rule as `_require_initial_state`: a list or dict target is the
            # documented ValueError, not the TypeError of an unhashable `in` test.
            if not isinstance(target, str):
                raise ValueError(
                    f"'target_state' of a transition of state {state_id!r} must be "
                    f"text, got {type(target).__name__}"
                )
            if target in states:
                continue
            raise ValueError(
                f"Transition from {state_id!r} to non-existent state {target!r} "
                f"({_known_states_hint(states)})"
            )
