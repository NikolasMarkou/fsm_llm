"""The run hooks of a pattern: the seam names and the library hooks.

``agents.agent.Agent.arun`` is the one seam of ``run.hooks`` (``before_run``, ``after_run``,
``on_iteration``); ``drive`` holds the steps they share.

- ``seam`` -- ``Retry``, ``RUN_TASK``, ``RUN_ATTEMPT``, ``RUN_RESULT`` and ``HookContext`` (re-exported here)
- ``drive`` -- the seam as free functions (``hook_calls``, ``run_after``, ``open_scope``, ``hook_write``, ``iteration_hook``)
- ``hooks`` -- the hooks a shipped file binds (``agents.verify_retry``),
  registered in the ``HANDLERS`` namespace when this package is imported; not in ``__all__``
"""

from __future__ import annotations

from . import hooks  # noqa: F401  (registers the hooks in the HANDLERS namespace)
from .seam import (
    RUN_ATTEMPT,
    RUN_DEADLINE,
    RUN_RESULT,
    RUN_SEED,
    RUN_TASK,
    HookContext,
    Retry,
)

__all__ = [
    "RUN_ATTEMPT",
    "RUN_DEADLINE",
    "RUN_RESULT",
    "RUN_SEED",
    "RUN_TASK",
    "HookContext",
    "Retry",
]
