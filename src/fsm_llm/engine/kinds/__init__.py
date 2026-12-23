"""State executors: what the kind of a state does in Pass 1 of a turn.

The turn pipeline (``engine/turn/``) is kind-agnostic: at its Pass-1 seam it asks
``executor_for(state, executors)`` for the state's executor and calls it. The contract of an
executor is the docstring of ``StateExecutor`` (``base.py``); the "decide only, ``settle``
applies" rule of the ``call``, ``parallel`` and ``wait`` kinds is stated in ``call.py``.

This package sits BELOW ``engine/turn/``: it never imports the turn, the manager, the API or
the session store. A private name is imported from its defining module and a patch aims at the
module that performs the lookup, never at this package.
"""

from .base import StateExecutor
from .call import CallExecutor
from .conversation import ConversationExecutor
from .llm import LLMExecutor
from .registry import ExecutorsArg, check_executors, executor_for, register_executor

__all__ = [
    "CallExecutor",
    "LLMExecutor",
    "ConversationExecutor",
    "ExecutorsArg",
    "StateExecutor",
    "check_executors",
    "executor_for",
    "register_executor",
]
