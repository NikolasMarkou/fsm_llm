"""Hook points, error modes and the handler protocol.

``HandlerTiming`` and ``HandlerErrorMode`` are the two closed vocabularies, ``FSMHandler`` is
the structural interface every handler satisfies, and ``ExecutionLambda`` and
``ConditionLambda`` are the callable shapes of a lambda handler.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from typing import Any, Protocol

from fsm_llm.core.codes import _parse


class HandlerTiming(str, Enum):
    """
    Enumeration defining hook points where handlers can be executed during FSM lifecycle.

    These timing points provide comprehensive coverage of the FSM execution flow,
    allowing handlers to intervene at precisely the right moments for their specific needs.
    """

    START_CONVERSATION = "start_conversation"
    PRE_PROCESSING = "pre_processing"
    POST_PROCESSING = "post_processing"
    PRE_TRANSITION = "pre_transition"
    POST_TRANSITION = "post_transition"
    CONTEXT_UPDATE = "context_update"
    END_CONVERSATION = "end_conversation"
    ERROR = "error"


class HandlerErrorMode(str, Enum):
    """What ``HandlerSystem`` does when a handler fails.

    ``CONTINUE`` logs the failure and moves on to the next handler; ``RAISE``
    raises ``HandlerExecutionError`` (a ``critical`` handler raises in both
    modes). A ``str`` enum, so ``"raise"`` and ``HandlerErrorMode.RAISE`` are
    interchangeable wherever ``handler_error_mode`` is accepted.
    """

    CONTINUE = "continue"
    RAISE = "raise"

    @classmethod
    def from_string(cls, value: HandlerErrorMode | str) -> HandlerErrorMode:
        """Return the member for a member or an exact value string.

        Raises ``ValueError`` naming ``handler_error_mode`` and the valid values
        for anything else (another string, ``None``, a number).
        """
        return _parse(cls, value, "handler_error_mode")


ExecutionLambda = Callable[[dict[str, Any]], dict[str, Any]]
"""Type alias for execution lambda functions."""


ConditionLambda = Callable[
    [HandlerTiming, str, str | None, dict[str, Any], set[str] | None], bool
]
"""Type alias for condition evaluation lambda functions."""


class FSMHandler(Protocol):
    """The structural interface of a handler.

    Each handler decides for itself when to run (``should_execute``). Handlers
    are synchronous (``execute`` returns a dict, never a coroutine) and run in
    priority order.
    """

    @property
    def priority(self) -> int:
        """The execution priority: lower numbers run first (100 by convention)."""
        ...

    def should_execute(
        self,
        timing: HandlerTiming,
        current_state: str,
        target_state: str | None,
        context: dict[str, Any],
        updated_keys: set[str] | None = None,
    ) -> bool:
        """Whether the handler runs at this hook point.

        *target_state* is ``None`` when no transition is under way; *updated_keys*
        is set at the ``CONTEXT_UPDATE`` timing. Must not mutate *context*.
        """
        ...

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Do the work and return the context updates to merge."""
        ...
