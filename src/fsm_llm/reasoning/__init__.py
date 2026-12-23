"""
FSM-LLM Reasoning Engine
========================

Structured reasoning: an orchestrator graph classifies a problem, applies one
strategy graph and validates the answer.

Basic Usage:
    from fsm_llm.reasoning import solve

    result = solve("Your problem here")  # ``await asolve(...)`` in a loop
    print(result.status.value, result.answer)

``get_available_reasoning_types()`` lists the strategies.
"""

from fsm_llm.engine.executables.namespaces import EXECUTABLE_SOURCES

from .__version__ import __version__
from .constants import ReasoningType
from .exceptions import (
    ReasoningError,
    ReasoningExecutionError,
    ReasoningRegistryError,
)
from .solving import asolve, solve
from .utilities import get_available_reasoning_types


def _builtin_executables() -> list:
    """The ``reasoning`` source of ``executable_sources``: the strategies and ``reasoning.solve``.

    Lazy on purpose: ``reasoning.executables`` is imported on the first call, not when this
    package is imported.
    """
    from .executables import builtin_executables

    return builtin_executables()


# `override=True`: re-importing the package (a reload) replaces the factory, never collides.
EXECUTABLE_SOURCES.register("reasoning", _builtin_executables, override=True)

__all__ = [
    # The solve
    "solve",
    "asolve",
    "ReasoningType",
    # Exceptions
    "ReasoningError",
    "ReasoningExecutionError",
    "ReasoningRegistryError",
    # Utilities
    "get_available_reasoning_types",
    # Version
    "__version__",
]
