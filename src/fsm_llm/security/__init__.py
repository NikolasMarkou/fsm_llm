"""Context-key security filters for the FSM-LLM framework.

Holds the internal-key prefix test (`has_internal_prefix`) and the
secret-looking context-entry filter (`is_forbidden_context_entry` and its
name, value-shape and vocabulary layers). These are the single decision
points every context filter imports; never re-inline either check.

Also holds the shared path-confinement check (`resolve_within`) and the
API-key compare of the two HTTP servers (`presented_api_key`,
`api_key_matches`, `checked_api_key`).

This package imports only the standard library, never `fsm_llm.constants` or any
other `fsm_llm` module; `fsm_llm.constants` re-exports the filter names from here.
The `__init__` re-exports the public names only; a private helper is imported from
the module that defines it.
"""

from .api_keys import api_key_matches, checked_api_key, presented_api_key
from .names import (
    INTERNAL_KEY_PREFIXES,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from .paths import resolve_within
from .patterns import COMPILED_FORBIDDEN_CONTEXT_PATTERNS, FORBIDDEN_CONTEXT_PATTERNS

__all__ = [
    "COMPILED_FORBIDDEN_CONTEXT_PATTERNS",
    "FORBIDDEN_CONTEXT_PATTERNS",
    "INTERNAL_KEY_PREFIXES",
    "api_key_matches",
    "checked_api_key",
    "has_internal_prefix",
    "is_forbidden_context_entry",
    "presented_api_key",
    "resolve_within",
]
