"""The definition version this release reads, and the ``N.M`` version parser.

A leaf core module: it imports nothing from ``fsm_llm`` and never logs.
"""

from __future__ import annotations

import re

__all__ = [
    "EXECUTABLE_SCHEMA_ID",
    "SCHEMA_VERSION_DEFAULT",
    "parse_version",
]

# The `schema` header value of an executable envelope. Here, in the eager leaf, so
# `fsm-llm-validate` can route on the header without importing the lazy envelope module.
EXECUTABLE_SCHEMA_ID = "fsm-llm/executable"

# The version an omitted `FSMDefinition.version` takes. `fsm_id` hashes an explicit version,
# so a document that writes another one gets another id; no reader branches on the value.
SCHEMA_VERSION_DEFAULT = "6.0"

_VERSION_RE = re.compile(r"([0-9]+)\.([0-9]+)", re.ASCII)


def parse_version(text: object) -> tuple[int, int] | None:
    """``(major, minor)`` of an exact ``N.M`` version, else None. Never raises.

    Only a `str` of ASCII digits, one dot, ASCII digits parses: "4", "4.1.1", "v4.1",
    " 4.1" and a non-string give None.
    """
    if not isinstance(text, str):
        return None
    match = _VERSION_RE.fullmatch(text)
    return (int(match[1]), int(match[2])) if match else None
