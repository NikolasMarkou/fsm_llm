"""The ``KindSpec`` hooks that read no registry: the defaults, the shared ``on_failure`` rule and a ``synthesize`` hook.

A sibling leaf of ``kind_call`` and ``kind_llm``: it imports only the standard library,
never ``fsm_llm``, never logs and never raises on a loaded state. Only ``state_kinds``
imports it, to build the specs.

Interface contract (all private to ``state_kinds``; a state is read by ``getattr`` only):

- ``_no_*``: the default of a hook a kind does not set; each returns ``None``, ``()`` or
  ``[]``.
- ``_mentioned_keys(state)`` and ``_typed_keys(state)``: the default ``mentioned_keys`` and
  ``typed_keys`` (contract in ``state_kinds``).
- ``_result_key_of(config_field)``: the hook reading ``<config_field>.result_key``.
- ``_synthesize_raw_result_key(state, services)``: a ``synthesize`` hook that needs no
  registry (the others stay in ``state_kinds``).
- ``_on_failure_check(config_field)``: the ``check_state`` of ``synthesize``, ``call``,
  ``parallel`` and ``wait``: ``on_failure`` must be a transition target.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _no_result_key(state: Any) -> str | None:
    return None


def _no_minted_keys(state: Any) -> tuple[str, ...]:
    return ()


def _mentioned_keys(state: Any) -> tuple[str, ...]:
    """The default ``mentioned_keys``: see the module contract."""
    return (
        *(getattr(state, "required_context_keys", None) or []),
        *(getattr(state, "set", None) or {}),
        *(f.field_name for f in getattr(state, "field_extractions", None) or []),
        *(
            c.field_name
            for c in getattr(state, "classification_extractions", None) or []
        ),
        *(
            key
            for t in getattr(state, "transitions", None) or []
            for c in getattr(t, "conditions", None) or []
            for key in getattr(c, "requires_context_keys", None) or []
        ),
    )


# The extraction value types a gate can reason about: a field type to the kind
# of value the pool of gate G6a holds for it. Any other field type is "any".
_TYPED_KINDS = {"bool": "bool", "int": "number", "float": "number"}


def _typed_keys(state: Any) -> dict[str, tuple[str, tuple[str, ...]]]:
    """The default ``typed_keys``: see the module contract."""
    found: dict[str, tuple[str, tuple[str, ...]]] = {
        c.field_name: ("intent", tuple(i.name for i in c.intents))
        for c in getattr(state, "classification_extractions", None) or []
    }
    for f in getattr(state, "field_extractions", None) or []:
        found[f.field_name] = (_TYPED_KINDS.get(f.field_type, "any"), ())
    return found


def _no_lint(
    state_id: str, state: dict[str, Any], fsm_data: dict[str, Any], services: Any
) -> list[str]:
    return []


def _no_raw_result_key(state: dict[str, Any], services: Any) -> str | None:
    return None


def _synthesize_raw_result_key(state: dict[str, Any], services: Any) -> str | None:
    key: str = (
        state["synthesize"].get("result_key") or services.default_synthesis_result_key
    )
    return key


def _no_declared_tools(state: Any) -> tuple[str, ...]:
    return ()


def _no_raw_declared_tools(state: dict[str, Any]) -> tuple[str | None, ...]:
    return ()


def _no_raw_declared_targets(state: dict[str, Any]) -> tuple[str | None, ...]:
    return ()


def _no_read_keys(state: Any) -> tuple[str, ...]:
    return ()


def _no_state_problem(state: Any) -> str | None:
    return None


def _on_failure_check(config_field: str) -> Callable[[Any], str | None]:
    """The ``check_state`` of a result-key kind: its ``on_failure`` is one of the state's
    transition targets (a terminal state has none). The message is wire text, one wording per
    kind (``synthesize``, ``call``, ``parallel``, ``wait``)."""

    def check(state: Any) -> str | None:
        on_failure = getattr(state, config_field).on_failure
        if on_failure not in {t.target_state for t in state.transitions or []}:
            return (
                f"{config_field} on_failure {on_failure!r} must be one of the state's "
                "transition targets (a terminal state has none)"
            )
        return None

    return check


def _no_samples(state: Any) -> tuple[tuple[str, dict[str, Any] | None], ...]:
    return ()


def _no_definition_problem(
    definition: Any, state: Any, evaluator: Any, logic_keys: Callable[[Any], set[str]]
) -> str | None:
    return None


def _result_key_of(config_field: str) -> Callable[[Any], str | None]:
    """The hook reading ``<config_field>.result_key`` (``None`` when unset)."""

    def result_key(state: Any) -> str | None:
        config = getattr(state, config_field, None)
        return None if config is None else config.result_key

    return result_key
