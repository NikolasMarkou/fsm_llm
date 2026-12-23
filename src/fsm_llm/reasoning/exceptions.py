"""
Custom exception hierarchy for the reasoning engine.
"""

from __future__ import annotations

from fsm_llm.core.definitions import FSMError


class ReasoningError(FSMError):
    """Base exception for all reasoning engine errors."""


class ReasoningExecutionError(ReasoningError):
    """A reasoning run failed (``details`` hold the conversation id and the partial context)."""

    def __init__(self, message: str, reasoning_type: str | None = None, **kwargs):
        super().__init__(message, **kwargs)
        self.reasoning_type = reasoning_type


class ReasoningRegistryError(ReasoningError, ValueError):
    """The registry given to ``solve(registry=)`` cannot serve a solve.

    Raised before any model call when its eligible strategies hold no strategy named
    ``analytical`` (the fallback of every solve) or fewer than two.
    """
