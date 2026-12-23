"""The leaf piece of ``state_kinds`` that needs no registry: ``RawLintServices``.

A leaf: it imports only the standard library and never logs. A hook that reads the
registry (``owned_result_keys``, ``kind_of``) cannot live here: importing them is a
cycle with the registry that builds ``KINDS`` from the hooks. ``state_kinds``
re-exports the name; import it from there.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RawLintServices:
    """The facts a raw lint needs and the leaves may not import.

    The default result key of an ``llm`` state and
    the reader of the string literals of a JsonLogic node.
    """

    default_result_key: str
    string_literals: Callable[[Any], set[str]]
