"""The executable namespaces.

``EXECUTABLE_KINDS`` (entry-point group ``fsm_llm.executable_kinds``) maps an adapter
label to the factory that turns a parsed envelope into an ``Executable``; each kind has
its own function, because a ``NameRegistry`` refuses one object under two names.
``EXECUTABLE_SOURCES`` (group ``fsm_llm.executable_sources``) maps a source name to a
zero-argument factory returning executables or envelope documents: how a package
declares its built-ins without the engine importing it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from fsm_llm.core.names import NameNotFoundError, NameRegistry

from .adapters import fsm_adapter, procedure_adapter, strategy_adapter
from .protocol import ExecutableKindError

__all__ = [
    "EXECUTABLE_KINDS",
    "EXECUTABLE_SOURCES",
    "adapter_for",
]

EXECUTABLE_KINDS: NameRegistry[Callable[..., Any]] = NameRegistry(
    "executable_kinds", entry_point_group="fsm_llm.executable_kinds"
)
EXECUTABLE_KINDS.register("fsm", fsm_adapter)
EXECUTABLE_KINDS.register("strategy", strategy_adapter)
EXECUTABLE_KINDS.register("procedure", procedure_adapter)

EXECUTABLE_SOURCES: NameRegistry[Callable[[], Iterable[Any]]] = NameRegistry(
    "executable_sources", entry_point_group="fsm_llm.executable_sources"
)


def adapter_for(
    kind: str, kinds: NameRegistry[Callable[..., Any]] | None = None
) -> Callable[..., Any]:
    """The adapter factory of *kind* (``kinds`` defaults to ``EXECUTABLE_KINDS``);
    ``ExecutableKindError`` names an unknown kind and the known ones."""
    registry = EXECUTABLE_KINDS if kinds is None else kinds
    try:
        return registry.resolve(kind)
    except NameNotFoundError:
        raise ExecutableKindError(
            f"no adapter for the executable kind {kind!r}; known: {registry.list()}"
        ) from None
