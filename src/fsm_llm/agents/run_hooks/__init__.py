"""The run hooks of a pattern: the seam names, the four library hooks and the memory helpers they call.

``PatternAgent.run`` is the one seam of ``run.hooks`` (``before_run``, ``after_run``, ``on_iteration``).
The package sits OUTSIDE ``fsm_llm.agents.handlers`` (plan 791517ca, step 1: a pure move of
``handlers/hooks.py``, ``handlers/memory.py`` and the names ``Retry``, ``RUN_TASK``, ``RUN_ATTEMPT`` and
``RUN_RESULT`` of ``handlers/context.py``), so deleting the handler library does not take the seam with it.

- ``seam`` -- ``Retry``, ``RUN_TASK``, ``RUN_ATTEMPT``, ``RUN_RESULT`` and the ``HookContext`` protocol (re-exported here)
- ``hooks`` -- the four hooks of the react presets (``agents.verify_retry``, ``agents.periodic_reflection``,
  ``agents.memory_recall``, ``agents.memory_remember``; registered in the ``HANDLERS`` namespace by
  ``agents.handlers.library``; not in ``__all__``)
- ``memory`` -- ``MemoryBackend``, ``augment_task_with_memories`` and ``remember_interaction``, the bodies the
  memory hooks call (re-exported by ``fsm_llm.agents.auto_memory``; not in ``__all__``)

A hook factory reads a ``HookContext`` (``seam``: ``config``, ``options``, ``callables``, ``scope``); the run hands it
the ``HandlerContext`` it builds anyway, in handler mode and in graph mode alike, so this package imports nothing of the
handler library, not even for a type.
"""

from __future__ import annotations

from .seam import RUN_ATTEMPT, RUN_RESULT, RUN_TASK, HookContext, Retry

__all__ = ["RUN_ATTEMPT", "RUN_RESULT", "RUN_TASK", "HookContext", "Retry"]
