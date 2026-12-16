"""Pre-built FSM definitions for the agent patterns that are code, not a file.

A pattern that is a file under ``agents/patterns/`` has no builder here:
``pattern_inputs.pattern_fsm`` over ``pattern_files.load_envelope`` makes its FSM. The shared helpers live in ``_common`` (state, edge and condition
constructors) and ``_loop`` (the typed-field helpers); import a private helper from its defining module,
never from here.
"""

from ._loop import loop_field_context_keys

__all__ = [
    "loop_field_context_keys",
]
