"""The ``KindSpec`` hooks that read no registry: the defaults and the shared ``on_failure`` rule.

A leaf: it imports only the standard library, never ``fsm_llm``, never logs and never
raises on a loaded state. Only ``state_kinds`` imports it, to build the specs. A
``_no_*`` function is the default of a hook a kind does not set.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _no_result_key(state: Any) -> str | None:
    return None


def _no_minted_keys(state: Any) -> tuple[str, ...]:
    return ()


def _no_lint(
    state_id: str, state: dict[str, Any], fsm_data: dict[str, Any], services: Any
) -> list[str]:
    return []


def _no_raw_result_key(state: dict[str, Any], services: Any) -> str | None:
    return None


def _no_declared_tools(state: Any) -> tuple[str, ...]:
    return ()


def _no_raw_declared_tools(state: dict[str, Any]) -> tuple[str | None, ...]:
    return ()


def _no_raw_declared_targets(state: dict[str, Any]) -> tuple[str | None, ...]:
    return ()


def _no_read_keys(state: Any) -> tuple[str, ...]:
    return ()


def _no_say_text(state: Any, data: Any) -> str | None:
    return None


def _no_state_problem(state: Any) -> str | None:
    return None


def _on_failure_check(config_field: str, *edges: str) -> Callable[[Any], str | None]:
    """The ``check_state`` of a result-key kind.

    Each field named in *edges* that is set (``on_failure`` when none is named) must
    be one of the state's transition targets. The message is wire text.
    """
    fields = edges or ("on_failure",)

    def check(state: Any) -> str | None:
        targets = {t.target_state for t in state.transitions or []}
        for field in fields:
            target = getattr(getattr(state, config_field), field)
            if target is not None and target not in targets:
                return (
                    f"{config_field} {field} {target!r} must be one of the state's "
                    "transition targets (a terminal state has none)"
                )
        return None

    return check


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
