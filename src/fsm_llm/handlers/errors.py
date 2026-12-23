"""Handler system exceptions."""

from __future__ import annotations

from typing import Any

from fsm_llm.core.definitions import FSMError


class HandlerSystemError(FSMError):
    """Root of the handler errors (an ``FSMError``)."""

    pass


class HandlerExecutionError(HandlerSystemError):
    """A handler failed: wraps the original error and names the handler.

    ``partial_context`` holds the updates of the handlers that ran before it.
    """

    def __init__(self, handler_name: str, original_error: Exception):
        """Build the message from the handler name and the original error."""
        self.handler_name = handler_name
        self.original_error = original_error
        # Updates from handlers that succeeded *before* this failure.
        self.partial_context: dict[str, Any] = {}
        super().__init__(f"Error in handler {handler_name}: {original_error!s}")

    def __reduce__(self):
        # Exception pickling replays ``cls(*self.args)`` and ``args`` holds only
        # the formatted message: rebuild from the real arguments and restore the
        # instance attributes (``partial_context``, ``details``).
        return (
            self.__class__,
            (self.handler_name, self.original_error),
            self.__dict__.copy(),
        )
