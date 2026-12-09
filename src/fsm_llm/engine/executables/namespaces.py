"""The executable namespaces.

``EXECUTABLE_KINDS`` (entry-point group ``fsm_llm.executable_kinds``) maps a document ``kind`` to
the adapter factory that turns a parsed envelope into an ``Executable``: ``fsm``, ``strategy`` and
``procedure`` are registered here, each by its own function (a ``NameRegistry`` refuses one object
under two names). ``EXECUTABLE_SOURCES`` (group ``fsm_llm.executable_sources``) maps a source name
to a zero-argument factory returning an iterable of ``Executable`` objects or envelope documents:
how a package such as ``fsm_llm.agents`` declares its built-ins without the engine importing it.
``HANDLERS`` (group ``fsm_llm.handlers``) maps a handler name an executable requires to its FACTORY
(called once per run, never a built handler: per-run state is never in a registry);
``fsm_llm.agents.run_hooks`` registers its run hooks at import. ``PATTERN_AGENTS``
(``pattern_agents``) maps a built-in pattern id to what ``create_agent`` calls with the caller's keywords
(``Agent`` with the id bound for a file pattern, the class itself for ``swarm`` and ``meta_builder``):
the one table of the ids, filled by ``fsm_llm.agents`` at import.

Interface contract:

- ``adapter_for(kind)`` returns the factory ``factory(envelope, **options) -> Executable`` of
  the kind, loading the entry-point group on a miss, or raises ``ExecutableKindError`` naming the
  kind and the known ones.
- ``adapter_problems(envelope)`` -> the lines the kind's adapter refuses the loaded envelope with
  (V2 of a kind whose structure only its adapter can build, e.g. a workflow), ``[]`` when it builds
  or when no adapter is registered for the kind (core cannot import the package that registers
  it: a caller that wants the check imports that package first). Never raises for a document.
- ``namespace_resolver(handlers=None)`` is the ``(category, name) -> bool`` that
  ``load_executable(resolver=)`` takes: ``handlers`` are answered by the ``HANDLERS`` namespace,
  any other category (tools, callables, executables) is not judged here and answers True.
- No namespace has an entry in ``pyproject.toml``: a source registers by an explicit
  ``EXECUTABLE_SOURCES.register(name, factory)`` call. The registries are plain module constants,
  listed by the namespace test of ``tests/test_fsm_llm/test_names.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from fsm_llm.core.definitions.executable import ExecutableDocumentError
from fsm_llm.core.names import NameNotFoundError, NameRegistry

from .adapters import fsm_adapter, procedure_adapter, strategy_adapter
from .protocol import ExecutableKindError

__all__ = [
    "EXECUTABLE_KINDS",
    "EXECUTABLE_SOURCES",
    "HANDLERS",
    "PATTERN_AGENTS",
    "adapter_for",
    "adapter_problems",
    "namespace_resolver",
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

# DECISION plan-2026-11-24T043150-a555dcfe/D-013
# The namespace stores FACTORIES. Do NOT register a built hook or handler, and do NOT cache what a
# factory returns on a registry or an agent: per-run state on a shared object is a race between
# concurrent runs.
HANDLERS: NameRegistry[Callable[..., Any]] = NameRegistry(
    "handlers", entry_point_group="fsm_llm.handlers"
)
PATTERN_AGENTS: NameRegistry[Callable[..., Any]] = NameRegistry("pattern_agents")


def namespace_resolver(
    handlers: NameRegistry[Callable[..., Any]] | None = None,
) -> Callable[[str, str], bool]:
    """The ``(category, name) -> bool`` resolver of ``load_executable`` over ``HANDLERS``."""
    registry = HANDLERS if handlers is None else handlers

    def resolve(category: str, name: str) -> bool:
        return category != "handlers" or name in registry

    return resolve


def adapter_for(
    kind: str, kinds: NameRegistry[Callable[..., Any]] | None = None
) -> Callable[..., Any]:
    """The adapter factory of *kind* (``kinds`` defaults to ``EXECUTABLE_KINDS``)."""
    registry = EXECUTABLE_KINDS if kinds is None else kinds
    try:
        return registry.resolve(kind)
    except NameNotFoundError:
        raise ExecutableKindError(
            f"no adapter for the executable kind {kind!r}; known: {registry.list()}"
        ) from None


def adapter_problems(envelope: Any) -> list[str]:
    """What the adapter of ``envelope.kind`` refuses it with; see the module contract."""
    try:
        factory = adapter_for(envelope.kind)
    except ExecutableKindError:
        return []
    try:
        factory(envelope)
    except ExecutableDocumentError as error:
        return list(error.problems)
    return []
