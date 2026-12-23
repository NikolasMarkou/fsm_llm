"""The observer handlers the manager registers on an ``API``.

A monitor handler observes only: it never writes the conversation context. The core has
no way to unregister a handler, so "unregister" switches a handler off.
"""

from __future__ import annotations

import contextvars
from collections.abc import Mapping
from typing import Any

from fsm_llm import API, HandlerTiming
from fsm_llm.handlers import BaseHandler

from ..collector import EventCollector
from ..constants import (
    MONITOR_HANDLER_NAME,
    MONITOR_HANDLER_PRIORITY,
)
from .managed import ManagedAgent

# The (current_state, target_state) the core passed to the last ``should_execute``
# of this context; ``execute`` reads it back. A ContextVar, not a
# ``threading.local``: with ``handler_timeout`` the core runs ``execute`` on a
# worker thread that starts from a copy of the caller's context.
_HANDLER_STATES: contextvars.ContextVar[tuple[str | None, str | None]] = (
    contextvars.ContextVar("monitor_handler_states", default=(None, None))
)


class _MonitorHandler(BaseHandler):
    """Observer handler that hands the core's state arguments to a monitor
    callback.

    The states come from ``should_execute`` (the handler context has no
    ``_target_state``) and are kept in the ``_HANDLER_STATES`` context variable.
    """

    def __init__(
        self,
        name: str,
        timing: HandlerTiming,
        callback: Any,
        collector: EventCollector,
        priority: int = MONITOR_HANDLER_PRIORITY,
    ) -> None:
        super().__init__(name=name, priority=priority)
        self.timing = timing
        self.callback = callback
        self.collector = collector
        self.active = True

    def should_execute(
        self,
        timing: HandlerTiming,
        current_state: str,
        target_state: str | None,
        context: dict[str, Any],
        updated_keys: set[str] | None = None,
    ) -> bool:
        if not self.active or timing != self.timing:
            return False
        _HANDLER_STATES.set((current_state, target_state))
        return True

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        current, target = _HANDLER_STATES.get()
        self.callback(context, current_state=current, target_state=target)
        # Observe only: never write into the conversation context.
        return {}


def _handlers_for(
    callbacks: dict[str, Any],
    collector: EventCollector,
    name_prefix: str = MONITOR_HANDLER_NAME,
    priority: int = MONITOR_HANDLER_PRIORITY,
) -> list[_MonitorHandler]:
    return [
        _MonitorHandler(
            name=f"{name_prefix}_{timing_name.lower()}",
            timing=HandlerTiming[timing_name],
            callback=callback,
            collector=collector,
            priority=priority,
        )
        for timing_name, callback in callbacks.items()
    ]


def monitor_handlers_on(api: API, collector: EventCollector) -> list[_MonitorHandler]:
    """The active monitor handlers of ``collector`` registered on ``api``."""
    handlers = getattr(getattr(api, "handler_system", None), "handlers", []) or []
    return [
        h
        for h in handlers
        if isinstance(h, _MonitorHandler) and h.collector is collector and h.active
    ]


def register_monitor_handlers(
    api: API,
    collector: EventCollector,
    state_roles: Mapping[str, str] | None = None,
) -> list[_MonitorHandler]:
    """Register observer handlers on an API instance for event collection.

    Idempotent per (api, collector): calling it again does not stack a second
    set, and the ``state_roles`` of the FIRST call stay. Returns the handlers now
    active for this collector.

    ``state_roles`` (state id to role name) is passed to
    ``EventCollector.create_handler_callbacks`` with ``api.fsm_id``. The map is read
    live, so the caller may fill the same dict after this call.
    """
    existing = monitor_handlers_on(api, collector)
    if existing:
        return existing
    fsm_id = getattr(api, "fsm_id", None)
    handlers = _handlers_for(
        collector.create_handler_callbacks(
            state_roles, fsm_id if isinstance(fsm_id, str) else None
        ),
        collector,
    )
    for handler in handlers:
        api.register_handler(handler)
    return handlers


def unregister_monitor_handlers(api: API, collector: EventCollector) -> int:
    """Switch off ``collector``'s monitor handlers on ``api``; returns how many."""
    handlers = monitor_handlers_on(api, collector)
    for handler in handlers:
        handler.active = False
    return len(handlers)


def _build_monitor_handlers(collector: EventCollector) -> list[Any]:
    """The handler objects an agent launch passes to ``create_agent(handlers=)``."""
    return list(_handlers_for(collector.create_handler_callbacks(), collector))


def _build_context_capture_handlers(
    collector: EventCollector,
    sink: ManagedAgent,
) -> list[Any]:
    """Handler objects that capture context snapshots into a ManagedAgent
    (``EventCollector.create_context_capture_callbacks``)."""
    return list(
        _handlers_for(
            collector.create_context_capture_callbacks(sink),
            collector,
            f"{MONITOR_HANDLER_NAME}_capture",
            MONITOR_HANDLER_PRIORITY - 1,
        )
    )
