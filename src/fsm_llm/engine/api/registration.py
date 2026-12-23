"""Handler registration for ``API`` (``HandlerRegistrationMixin``): ``register_handler``,
``register_handlers`` and ``create_handler``, over ``self.handler_system``.
"""

from __future__ import annotations

from typing import Any, cast

from fsm_llm.handlers import (
    BaseHandler,
    FSMHandler,
    HandlerBuilder,
    HandlerTiming,
    create_handler,
)

from .surface import _ApiSurface


class HandlerRegistrationMixin(_ApiSurface):
    """Register handlers on the one ``HandlerSystem`` an ``API`` owns."""

    def register_handler(self, handler: FSMHandler) -> None:
        """Register handler with the system."""
        self.handler_system.register_handler(handler)

    def register_handlers(self, handlers: list[FSMHandler]) -> None:
        """Register multiple handlers."""
        for handler in handlers:
            self.register_handler(handler)

    def create_handler(
        self,
        name: str = "CustomHandler",
        timing: HandlerTiming | None = None,
        action: Any | None = None,
    ) -> HandlerBuilder:
        """Create a handler with the fluent builder. With both *timing* and *action*
        the handler is built and registered at once::

            fsm.create_handler(
                name="on_start",
                timing=HandlerTiming.START_CONVERSATION,
                action=lambda ctx: print("started"),
            )
        """
        # mypy: `do()` returns a built BaseHandler (not the builder), so the local is
        # the union. The casts only narrow the type; the runtime object is unchanged.
        builder: HandlerBuilder | BaseHandler = create_handler(name)
        if timing is not None:
            builder = cast(HandlerBuilder, builder).at(timing)
        if action is not None:
            builder = cast(HandlerBuilder, builder).do(action)
        if timing is not None and action is not None:
            self.register_handler(cast(FSMHandler, builder))
        return cast(HandlerBuilder, builder)
