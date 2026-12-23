"""``LambdaHandler``: the concrete handler a ``HandlerBuilder`` builds."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .base import BaseHandler
from .errors import HandlerExecutionError
from .protocol import ConditionLambda, ExecutionLambda, HandlerTiming


def _as_set(names: Iterable[str] | str | None) -> set[str]:
    """``names`` as a set: a bare ``str`` is one name (not its characters),
    ``None`` is empty."""
    return {names} if isinstance(names, str) else set(names or ())


class LambdaHandler(BaseHandler):
    """The handler a ``HandlerBuilder`` builds: its conditions, all ANDed, and
    one execution lambda."""

    def __init__(
        self,
        name: str,
        condition_lambdas: list[ConditionLambda],
        execution_lambda: ExecutionLambda,
        timings: set[HandlerTiming] | None,
        states: set[str],
        target_states: set[str],
        required_keys: set[str],
        updated_keys: set[str],
        priority: int = 100,
        not_states: set[str] | None = None,
        not_target_states: set[str] | None = None,
        critical: bool = False,
    ):
        """Take the builder's configuration.

        *timings* ``None`` means every timing and an empty set means none. An
        empty state or key set is no constraint. A bare ``str`` given for a set
        is one name.
        """
        super().__init__(name=name, priority=priority, critical=critical)
        self.condition_lambdas = condition_lambdas
        self.execution_lambda = execution_lambda
        self.timings = timings
        self.states = _as_set(states)
        self.target_states = _as_set(target_states)
        self.required_keys = _as_set(required_keys)
        self.updated_keys = _as_set(updated_keys)
        self.not_states = _as_set(not_states)
        self.not_target_states = _as_set(not_target_states)

    def should_execute(
        self,
        timing: HandlerTiming,
        current_state: str,
        target_state: str | None,
        context: dict[str, Any],
        updated_keys: set[str] | None = None,
    ) -> bool:
        """True when every configured constraint and condition lambda holds.

        A condition lambda that raises is re-raised as ``HandlerExecutionError``.
        """
        # None means "all timings", an empty set means "no timings".
        if self.timings is not None and timing not in self.timings:
            return False

        if self.states and current_state not in self.states:
            return False

        if self.not_states and current_state in self.not_states:
            return False

        if self.target_states and (
            not target_state or target_state not in self.target_states
        ):
            return False

        if (
            self.not_target_states
            and target_state
            and target_state in self.not_target_states
        ):
            return False

        if self.required_keys and not all(key in context for key in self.required_keys):
            return False

        if self.updated_keys and (
            not updated_keys
            or not any(key in updated_keys for key in self.updated_keys)
        ):
            return False

        for condition in self.condition_lambdas:
            try:
                if not condition(
                    timing, current_state, target_state, context, updated_keys
                ):
                    return False
            except Exception as e:
                raise HandlerExecutionError(
                    self.name,
                    RuntimeError(
                        f"Condition lambda raised exception "
                        f"(timing={timing}, state={current_state}): {e!s}"
                    ),
                ) from e

        return True

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Run the execution lambda; ``None`` is returned as ``{}``.

        Raises ``TypeError`` for a result that is neither ``None`` nor a dict.
        A failure propagates unwrapped and unlogged.
        """
        # Do NOT wrap or log the failure here: execute_handlers is the ONE wrapping and logging site (a wrapper here nested the message 2x or 3x).
        result = self.execution_lambda(context)

        if result is None:
            return {}
        if isinstance(result, dict):
            return result

        raise TypeError(f"Handler returned non-dict result: {type(result).__name__}")

    def __str__(self) -> str:
        """The handler name with a ``(Lambda Handler)`` suffix, for logs."""
        return f"{self.name} (Lambda Handler)"
