"""The leaf piece of ``state_kinds`` that needs no registry: ``RawLintServices``.

Moved out of ``state_kinds.py`` (plan b437dce8 step 2, a pure move: no body changed). The hooks
that read the registry (``owned_result_keys``, ``kind_of``) cannot move here: a hook module that
imports them is a cycle with the registry that builds ``KINDS`` from the hooks. A leaf like
``kind_call.py``: it imports only the standard library and never logs.

Interface contract (``fsm_llm.core.state_kinds`` re-exports the name; import it from there):

- ``RawLintServices``: the facts a raw lint needs and the leaves may not import.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RawLintServices:
    """What a raw lint needs and this leaf may not import (see the module
    contract). Built once per validation by ``validator``."""

    result_kinds: tuple[str, ...]
    default_result_key: str
    string_literals: Callable[[Any], set[str]]
    default_call_result_key: str = "call_result"
    default_parallel_result_key: str = "parallel_result"
    default_wait_result_key: str = "wait_result"
