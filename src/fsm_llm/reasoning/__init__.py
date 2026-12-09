"""
FSM-LLM Reasoning Engine
========================

A structured reasoning framework for solving complex problems using
Finite State Machines to guide Large Language Models through systematic
reasoning processes.

Basic Usage:
    from fsm_llm.reasoning import solve

    result = solve("Your problem here")  # ``await asolve(...)`` in a loop
    print(result.status.value, result.answer)

Available Reasoning Types:
    - SIMPLE_CALCULATOR: Direct arithmetic calculations
    - ANALYTICAL: Breaking down complex systems
    - DEDUCTIVE: Deriving specific from general
    - INDUCTIVE: Finding patterns from examples
    - CREATIVE: Generating novel solutions
    - CRITICAL: Evaluating arguments
    - HYBRID: Combining approaches
    - ABDUCTIVE: Finding best explanations
    - ANALOGICAL: Learning through analogies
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
    """The ``reasoning`` source of ``executable_sources``: nine strategies and ``reasoning.solve``.

    Lazy on purpose: ``reasoning.executables`` is imported on the first call, so importing this
    package loads ``fsm_llm.engine.executables`` (the source namespace lives there) but not
    ``reasoning.executables``.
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
