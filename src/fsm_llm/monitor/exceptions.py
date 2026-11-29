"""
Exception hierarchy for fsm_llm.monitor package.
"""

from __future__ import annotations

from fsm_llm.core.definitions import ConversationBusyError, FSMError


class MonitorError(FSMError):
    """Base exception for all monitor errors."""

    pass


class MonitorInitializationError(MonitorError):
    """Raised when monitor initialization fails."""

    pass


class MetricCollectionError(MonitorError):
    """Raised when metric collection fails."""

    pass


class MonitorConnectionError(MonitorError):
    """Raised when monitor cannot connect to the API instance."""

    pass


class MonitorCapacityError(MonitorError):
    """Raised when a launch would exceed a configured capacity limit
    (``max_instances``, ``max_running_agents``, builder sessions)."""

    pass


class LibraryNotConfiguredError(MonitorError):
    """Raised when a request needs the FSM library and ``fsm-llm-monitor --library DIR`` was
    not given (HTTP 404 ``library not configured``)."""


class ConversationEndingError(ConversationBusyError):
    """Raised when a conversation is already being ended by another caller (HTTP 409
    ``conversation is already being ended``). A core ``ConversationBusyError`` (a turn
    holds the gate) keeps its own 409 text."""
