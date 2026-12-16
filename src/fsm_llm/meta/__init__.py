"""
FSM-LLM meta-builder
====================

Builds FSM-LLM artifacts with a model: an FSM definition, or a workflow or an agent as an
executable document. The model writes a compact spec and code compiles and checks it.

    from fsm_llm.meta import MetaBuilderAgent, MetaBuilderConfig

    agent = MetaBuilderAgent(MetaBuilderConfig(model="..."))
    result = agent.run("A support bot that takes an order number and reports the status")
    print(result.artifact_json)

``fsm-llm-meta`` (``fsm_llm.meta.cli``) is the command line, ``fsm_llm.meta.design`` the design
session that keeps changing a draft, and ``fsm_llm.meta.executable`` the executable
``meta_builder`` and the primitive ``meta_build``. This package sits above ``fsm_llm.agents``,
which imports nothing of it.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.engine.executables.namespaces import EXECUTABLE_SOURCES

from .builder import MetaBuilderAgent
from .builders import FSMArtifactBuilder
from .definition import build_meta_builder_fsm
from .definitions import (
    ArtifactType,
    BuildProgress,
    MetaBuilderConfig,
    MetaBuilderResult,
    MetaDraft,
)
from .exceptions import (
    BuilderError,
    MetaBuilderError,
    MetaValidationError,
    OutputError,
)
from .output import format_artifact_json, format_summary, save_artifact


def _builtin_executables() -> list[Any]:
    """The ``meta`` source of ``executable_sources``: the one executable ``meta_builder``.

    Lazy on purpose: ``meta.executable`` is imported on the first call, as the sources of
    ``agents`` and ``reasoning`` are.
    """
    from .executable import MetaBuilderExecutable

    return [MetaBuilderExecutable()]


# Also declared as the entry point ``fsm_llm.executable_sources`` in ``pyproject.toml``, so a
# registry serves the id without an import of this package.
# `override=True`: re-importing the package (a reload) replaces the factory, never collides.
EXECUTABLE_SOURCES.register("meta", _builtin_executables, override=True)

__all__ = [
    "ArtifactType",
    "BuildProgress",
    "BuilderError",
    "FSMArtifactBuilder",
    "MetaBuilderAgent",
    "MetaBuilderConfig",
    "MetaBuilderError",
    "MetaBuilderResult",
    "MetaDraft",
    "MetaValidationError",
    "OutputError",
    "build_meta_builder_fsm",
    "format_artifact_json",
    "format_summary",
    "save_artifact",
]
