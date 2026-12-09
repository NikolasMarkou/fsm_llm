"""The lifetime turn budget on the ``API`` side: the defaults of an ``API`` and what each new
conversation or frame is given.

The record, the charge and the validator live in ``engine/fsm/budget.py`` (``engine/fsm``
imports no ``API``); this module only decides WHICH limits a conversation starts with. These are
MODULE-LEVEL functions taking the API, not methods called through ``self``: a ``self._helper()``
call resolves to a ``Mock`` under the ``Mock(spec=API)`` unbound-self tests, so the default is
read with ``getattr`` and a double without it counts as "no default".

Interface contract:
    - The ``API`` default pair is not built here: ``API.__init__`` calls ``check_turn_limits``
      (``ValueError``, as ``FSMManager.start_conversation``) and keeps the pair as
      ``self._turn_budget``, which ``budget_kwargs`` reads.
    - ``budget_kwargs(api, max_steps=None, max_seconds=None) -> dict``: the keyword arguments for
      ``FSMManager.start_conversation`` of a new conversation or pushed frame: an explicit
      limit wins, otherwise the ``API`` default; a limit that is ``None`` is left OUT. Validates
      the explicit values (``ValueError``) so a refusal happens before anything is registered.
      Fork, resume and a snapshot restore start a FRESH budget (a spent count is never carried):
      the root takes the API defaults, and a frame that a log restore rebuilds passes the limits
      its push logged, so an explicit limit comes back and the API default fills in only for a
      limit the frame never had.
    - ``logged_limits(limits) -> dict``: the ``max_steps`` and ``max_seconds`` of a
      ``budget_kwargs`` result as the ``stack/push`` event carries them: a limit that is set and
      finite, nothing else (``None``, an absent key and ``inf`` mean no limit).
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
    """Return the budget keywords for one new conversation or frame (see the module docstring)."""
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
    """Return the limits of *limits* that a ``stack/push`` event records (see the module docstring)."""
    return {
        name: value
        for name in ("max_steps", "max_seconds")
        if (value := (limits or {}).get(name)) is not None and value != math.inf
    }
