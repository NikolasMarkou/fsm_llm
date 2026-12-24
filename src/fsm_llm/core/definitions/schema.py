"""The definition version this release reads and the ``schema`` header of an executable.

A leaf core module: it imports nothing from ``fsm_llm`` and never logs.
"""

from __future__ import annotations

__all__ = [
    "EXECUTABLE_SCHEMA_ID",
    "SCHEMA_VERSION_DEFAULT",
]

# The `schema` header value of an executable envelope. Here, in the eager leaf, so
# `fsm-llm-validate` can route on the header without importing the lazy envelope module.
EXECUTABLE_SCHEMA_ID = "fsm-llm/executable"

# The version an omitted `FSMDefinition.version` takes. `fsm_id` hashes an explicit version,
# so a document that writes another one gets another id; no reader branches on the value.
SCHEMA_VERSION_DEFAULT = "6.0"
