"""The derived forms: macros over raw states, expanded before the definition is validated.

A form is one entry of ``DERIVED_FORMS`` and one function ``expand(state_id, state, data)``
in its own module: the raw states one such state becomes, by id, the author's id first.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, TypeVar

from pydantic import BaseModel

_Expander = Callable[
    [str, Mapping[str, Any], Mapping[str, Any]], dict[str, dict[str, Any]]
]


def _synthesize() -> _Expander:
    from .synthesize_form import expand

    return expand


def _retry() -> _Expander:
    from .retry_form import expand

    return expand


#: The derived forms in expansion order, each with the import of its expander: in a function,
#: so that a form module loads only when a state holds its key.
DERIVED_FORMS = {"synthesize": _synthesize, "retry": _retry}
#: The extraction declarations a derived-form state may not also carry.
_EXTRACTION = (
    "extraction_instructions",
    "required_context_keys",
    "field_extractions",
    "classification_extractions",
)
_Config = TypeVar("_Config", bound=BaseModel)


def expand_derived_forms(data: dict[str, Any]) -> dict[str, Any]:
    """*data* with every derived-form state expanded; *data* itself when it holds none.

    Never mutates *data*. Raises ``ValueError`` naming the state for a form its module
    refuses or an emitted id the definition already uses.
    """
    for form, expander in DERIVED_FORMS.items():
        states = data.get("states")
        if not isinstance(states, dict) or not any(
            isinstance(state, dict) and form in state for state in states.values()
        ):
            continue
        expand = expander()
        expanded: dict[str, Any] = {}
        held = False
        for state_id, state in states.items():
            if isinstance(state, Mapping) and state.get(form) is not None:
                emitted, held = expand(state_id, state, data), True
            else:
                emitted = {state_id: state}
            for new_id in emitted:
                if new_id in expanded or (new_id != state_id and new_id in states):
                    raise ValueError(
                        f"State '{state_id}': the {form} form needs the state id "
                        f"{new_id!r}, which the definition already uses"
                    )
            expanded.update(emitted)
        if held:
            data = {**data, "states": expanded}
    return data


def form_config(
    state_id: str,
    state: Mapping[str, Any],
    form: str,
    model: type[_Config],
    other_forms: Iterable[str],
) -> _Config:
    """The checked config of the *form* field of the raw *state*, or the refusal of the form."""
    try:
        config = model.model_validate(state[form])
    except ValueError as error:
        raise ValueError(f"State '{state_id}': {error}") from error
    if state.get("role") is not None:
        raise ValueError(f"State '{state_id}': a {form} state cannot wear a role")
    declared = [field for field in other_forms if state.get(field) is not None]
    declared += [field for field in _EXTRACTION if state.get(field)]
    if declared:
        raise ValueError(
            f"State '{state_id}': a {form} state cannot also declare {declared[0]}"
        )
    if not state.get("transitions"):
        raise ValueError(f"State '{state_id}': a {form} state cannot be terminal")
    return config


def require_failure_edge(
    state_id: str, state: Mapping[str, Any], what: str, on_failure: str
) -> None:
    """Refuse a form whose *on_failure* no transition of the raw *state* targets."""
    targets = {
        edge.get("target_state")
        for edge in state["transitions"]
        if isinstance(edge, Mapping)
    }
    if on_failure not in targets:
        raise ValueError(
            f"State '{state_id}': {what} on_failure {on_failure!r} is not the "
            "target of any of its transitions"
        )


def silent(state_id: str, text: str, origin: str) -> dict[str, Any]:
    """A generated state of the form *origin* that asks no model and says nothing."""
    return {
        "id": state_id,
        "description": text,
        "purpose": text,
        "origin": origin,
        "response_instructions": "",
    }
