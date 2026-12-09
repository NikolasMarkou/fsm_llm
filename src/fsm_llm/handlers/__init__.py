"""The handler system: your own functions run at fixed hook points of the FSM lifecycle.

Each handler decides for itself when to run (``should_execute``); no central dispatcher
chooses. ``HandlerSystem`` runs the qualifying handlers of a ``HandlerTiming`` in priority
order (lower numbers first). Each sees the changes of the ones before it, and the returned
dicts are merged into the FSM context. A failing handler is logged and skipped, or raised as
``HandlerExecutionError`` in ``raise`` mode and for a ``critical`` handler. Handlers are
synchronous.

A handler class::

    class MyHandler(BaseHandler):
        def should_execute(self, timing, current_state, target_state, context, updated_keys):
            return timing == HandlerTiming.PRE_PROCESSING and current_state == "collecting_info"

        def execute(self, context):
            return {"processed": True}

The same through the builder::

    handler = (create_handler("my_handler")
               .at(HandlerTiming.POST_TRANSITION)
               .on_state("completed")
               .do(lambda ctx: {"completion_time": datetime.now().isoformat()}))

With a condition of your own::

    handler = (create_handler("conditional_handler")
               .when(lambda timing, state, target, ctx, keys:
                     ctx.get("user_score", 0) > 80 and "premium" in ctx.get("features", []))
               .do(lambda ctx: enable_premium_features(ctx)))

Modules, every public name re-exported here:

- ``protocol``: ``HandlerTiming``, ``HandlerErrorMode``, ``FSMHandler``, the lambda aliases
- ``errors``: ``HandlerSystemError``, ``HandlerExecutionError``
- ``base``: ``BaseHandler``
- ``system``: ``HandlerSystem``
- ``lambda_handler``: ``LambdaHandler``
- ``builder``: ``HandlerBuilder``, ``create_handler``
- ``helpers``: ``clear_keys_on_entry``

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
