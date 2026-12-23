"""FSM definition verification: the validator and the flow analyses.

This package re-exports the public names of the validator. Everything else is
imported by module name: the flow analyses (``flow``), the strict check (``check``),
the role rules and the executable load sequence (``executable``,
``executable_model``, ``executable_pattern``: lazy, never re-exported here).
"""

from .result import FSMValidationResult
from .validator import FSMValidator, validate_fsm_from_file

__all__ = [
    "FSMValidationResult",
    "FSMValidator",
    "validate_fsm_from_file",
]
