"""``BaseHandler``: the base class for hand-written handlers."""

from __future__ import annotations

from typing import Any

from .protocol import HandlerTiming


class BaseHandler:
    """Base class of a hand-written handler (an ``FSMHandler``).

    A subclass overrides ``should_execute`` (when to run) and ``execute`` (what
    to do). The defaults never run and return no update.
    """

    def __init__(
        self, name: str | None = None, priority: int = 100, critical: bool = False
    ):
        """*name* defaults to the class name; lower *priority* runs first.

        With *critical* a failure is raised even in the "continue" error mode.
        """
        self.name = name or self.__class__.__name__
        self._priority = priority
        self.critical = critical

    @property
    def priority(self) -> int:
        """The execution priority: lower numbers run first."""
        return self._priority

    def should_execute(
        self,
        timing: HandlerTiming,
        current_state: str,
        target_state: str | None,
        context: dict[str, Any],
        updated_keys: set[str] | None = None,
    ) -> bool:
        """Whether the handler runs now; the base answers False (override it).

        *target_state* is ``None`` when no transition is under way; *updated_keys*
        is set at the ``CONTEXT_UPDATE`` timing. Must not mutate *context*.
        """
        return False

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Do the work and return the context updates; the base returns ``{}``."""
        return {}
