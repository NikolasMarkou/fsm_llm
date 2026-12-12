"""The names of the run-hook seam: the ``scope`` keys the run sets, the ``Retry`` verdict and the
``HookContext`` a hook factory reads.

Interface contract:

- ``RUN_RESULT``: the ``scope`` key under which ``Agent`` puts the ``RunResult`` of a
  finished run for the ``after_run`` hooks; a hook may replace it, and the value left there is what
  ``run`` returns.
- ``RUN_TASK`` and ``RUN_ATTEMPT``: the ``scope`` keys the run sets before each attempt, the
  caller's own task (before any ``before_run`` rewrite) and the attempt number from 0.
- ``RUN_REPLY``: the ``scope`` key under which ``Agent`` puts, once the attempt's ``API`` exists, a reader of the
  last reply of the run (a zero argument callable returning text, ``""`` when none): the one thing of the
  conversation a private primitive (``memory_remember``, ``verify_answer``) reads.
- ``RUN_OUTPUTS``: the ``scope`` key under which ``Agent`` puts the reader of the public context of the run so far
  (a zero argument callable returning a new dict: what ``RunResult.outputs`` would hold), which ``verify_answer`` hands
  to the host's verifier.
- ``RUN_SEED`` and ``RUN_DEADLINE``: the ``scope`` keys the run sets with them: the caller's
  ``initial_context`` (``None`` when none was given) and the ``time.monotonic()`` reading at which the
  attempt's wall clock (``config.timeout_seconds``) is spent. A private primitive that runs the
  agent again (``adapt_subtasks``) reads both.
- ``Retry(note)``: the verdict of an ``after_run`` hook that rejects the attempt; the run goes again
  on the base task followed by ``note``. A hook that accepts returns ``None`` and owns its own bound.
- ``HookContext(config=None, options={}, callables={}, scope={})``: what a hook factory reads. A
  frozen value that ``Agent`` builds per attempt (``config`` the ``AgentSettings``, ``options``
  and ``callables`` read-only copies, ``scope`` the attempt's mutable bag). A factory reads it and
  never stores it, or anything built from it, on a registry or on ``self``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

__all__ = [
    "RUN_OUTPUTS",
    "RUN_REPLY",
    "RUN_ATTEMPT",
    "RUN_DEADLINE",
    "RUN_RESULT",
    "RUN_SEED",
    "RUN_TASK",
    "HookContext",
    "Retry",
]

#: The ``scope`` key under which ``Agent`` puts the ``RunResult`` of a finished run for the
#: ``after_run`` hooks: a hook may replace it, and the value left there is what ``run`` returns.
RUN_RESULT = "run_result"

#: The ``scope`` keys the run seam sets before each attempt: the caller's own task (before any
#: ``before_run`` rewrite) and the attempt number from 0 (D-032).
RUN_TASK = "run_task"
RUN_ATTEMPT = "run_attempt"
RUN_SEED = "run_seed"
RUN_DEADLINE = "run_deadline"
RUN_REPLY = "run_reply"
RUN_OUTPUTS = "run_outputs"


@dataclass(frozen=True)
class Retry:
    """The verdict of an ``after_run`` hook that rejects the attempt: run again on the base task
    followed by ``note``. A hook that accepts returns ``None`` and owns its own bound.
    """

    note: str


@dataclass(frozen=True)
class HookContext:
    """What a hook factory reads of a run (see the module docstring)."""

    config: Any = None
    options: Mapping[str, Any] = field(default_factory=dict)
    callables: Mapping[str, Any] = field(default_factory=dict)
    scope: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))
        object.__setattr__(self, "callables", MappingProxyType(dict(self.callables)))
