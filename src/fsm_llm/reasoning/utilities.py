"""
Utility functions for the reasoning engine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fsm_llm.logging import logger

from .constants import ReasoningType
from .selection import choices_for, find_choice

if TYPE_CHECKING:
    from fsm_llm.engine.executables import ExecutableRegistry


def lookup_reasoning_type(
    type_str: str, *, registry: ExecutableRegistry | None = None
) -> str | None:
    """The strategy a spelling names (a name or an alias, case and padding ignored), or ``None``.

    ``registry`` is the ``ExecutableRegistry`` whose eligible strategies are consulted;
    ``None`` means the built-ins. Never logs a spelling it does not know
    (``map_reasoning_type`` is its warning wrapper); a registry with a skipped strategy logs
    that WARNING per call, so a long-lived caller reads the choices once.
    """
    choice = find_choice(choices_for(registry), type_str)
    return None if choice is None else choice.name


def map_reasoning_type(
    type_str: str, *, registry: ExecutableRegistry | None = None
) -> str:
    """The strategy name a spelling maps to; an unknown one is ``analytical``
    with a WARNING. ``registry`` ``None`` means the built-ins."""
    mapped = lookup_reasoning_type(type_str, registry=registry)
    if mapped is None:
        logger.warning(f"Unknown reasoning type '{type_str}', defaulting to analytical")
        return ReasoningType.ANALYTICAL.value

    return mapped


def get_available_reasoning_types(
    *, registry: ExecutableRegistry | None = None
) -> dict[str, str]:
    """The available reasoning types: name -> one-line description (a new dict).

    ``registry`` is the registry whose eligible strategies are listed (the
    built-ins first); ``None`` is the built-ins.
    """
    return {choice.name: choice.description for choice in choices_for(registry)}
