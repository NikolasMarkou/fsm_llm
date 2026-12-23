"""The handler system: your own functions run at fixed hook points of the FSM lifecycle.

Each handler decides for itself when to run (``should_execute``). ``HandlerSystem`` runs the
qualifying handlers of a ``HandlerTiming`` in priority order (lower numbers first); each sees
the changes of the ones before it, and the returned dicts are merged into the FSM context.
Handlers are synchronous. Subclass ``BaseHandler``, or use the builder::

    handler = (create_handler("my_handler")
               .at(HandlerTiming.POST_TRANSITION)
               .on_state("completed")
               .do(lambda ctx: {"completion_time": datetime.now().isoformat()}))

``clear_keys_delta`` is defined in ``fsm_llm.context.commit`` and re-bound here.
"""

from fsm_llm.context.commit import clear_keys_delta

from .base import BaseHandler
from .builder import HandlerBuilder, create_handler
from .errors import HandlerExecutionError, HandlerSystemError
from .helpers import clear_keys_on_entry
from .lambda_handler import LambdaHandler
from .protocol import (
    ConditionLambda,
    ExecutionLambda,
    FSMHandler,
    HandlerErrorMode,
    HandlerTiming,
)
from .system import HandlerSystem

__all__ = [
    "BaseHandler",
    "ConditionLambda",
    "ExecutionLambda",
    "FSMHandler",
    "HandlerBuilder",
    "HandlerErrorMode",
    "HandlerExecutionError",
    "HandlerSystem",
    "HandlerSystemError",
    "HandlerTiming",
    "LambdaHandler",
    "clear_keys_delta",
    "clear_keys_on_entry",
    "create_handler",
]
