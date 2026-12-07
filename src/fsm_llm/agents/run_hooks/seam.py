"""The names of the run-hook seam: the ``scope`` keys the run sets and the ``Retry`` verdict.

Moved unchanged from ``agents/handlers/context.py`` (plan 791517ca, step 1, a pure move) so that the
handler library can be deleted without taking the hook seam with it.

Interface contract:

- ``RUN_RESULT``: the ``scope`` key under which ``PatternAgent`` puts the ``AgentResult`` of a finished
  run for the ``after_run`` hooks; a hook may replace it, and the value left there is what ``run``
  returns.
- ``RUN_TASK`` and ``RUN_ATTEMPT``: the ``scope`` keys the run seam sets before each attempt, the
  caller's own task (before any ``before_run`` rewrite) and the attempt number from 0.
- ``Retry(note)``: the verdict of an ``after_run`` hook that rejects the attempt; the run goes again on
  the base task followed by ``note``. A hook that accepts returns ``None`` and owns its own bound.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["RUN_ATTEMPT", "RUN_RESULT", "RUN_TASK", "Retry"]

#: The ``scope`` key under which ``PatternAgent`` puts the ``AgentResult`` of a finished run for the
#: ``after_run`` hooks: a hook may replace it, and the value left there is what ``run`` returns.
RUN_RESULT = "run_result"

#: The ``scope`` keys the run seam sets before each attempt: the caller's own task (before any
#: ``before_run`` rewrite) and the attempt number from 0 (D-032).
RUN_TASK = "run_task"
RUN_ATTEMPT = "run_attempt"


@dataclass(frozen=True)
class Retry:
    """The verdict of an ``after_run`` hook that rejects the attempt: run again on the base task
    followed by ``note``. A hook that accepts returns ``None`` and owns its own bound (D-032)."""

    note: str
