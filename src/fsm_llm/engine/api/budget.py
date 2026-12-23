"""The lifetime turn budget on the ``API`` side: the defaults of an ``API`` and what each new
conversation or frame is given.

The record, the charge and the validator live in ``engine/fsm/budget.py``; this module only
decides WHICH limits a conversation starts with. Module-level functions, never methods called
through ``self`` (a ``Mock(spec=API)`` double would answer a ``Mock``). A spent count is never
carried: fork, resume and a snapshot restore start a FRESH budget, and a frame a log restore
rebuilds passes the limits its push logged.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from fsm_llm.engine.fsm.budget import check_turn_limits

from .surface import _ApiSurface


def budget_kwargs(
    api: _ApiSurface,
    max_steps: int | None = None,
    max_seconds: float | None = None,
) -> dict[str, Any]:
    """The budget keywords of ``FSMManager.start_conversation`` for one new conversation or
    frame: an explicit limit wins, otherwise the ``API`` default; a limit that is ``None`` is
    left OUT. The explicit values are validated first (``ValueError``)."""
    check_turn_limits(max_steps, max_seconds)
    defaults = getattr(api, "_turn_budget", None)
    default_steps, default_seconds = (
        defaults if isinstance(defaults, tuple) else (None, None)
    )
    chosen = {
        "max_steps": default_steps if max_steps is None else max_steps,
        "max_seconds": default_seconds if max_seconds is None else max_seconds,
    }
    return {name: value for name, value in chosen.items() if value is not None}


def logged_limits(limits: Mapping[str, Any] | None) -> dict[str, Any]:
    """The ``max_steps`` and ``max_seconds`` of *limits* as a ``stack/push`` event records
    them: a limit that is set and finite (``None``, an absent key and ``inf`` mean no limit)."""
    return {
        name: value
        for name in ("max_steps", "max_seconds")
        if (value := (limits or {}).get(name)) is not None and value != math.inf
    }
