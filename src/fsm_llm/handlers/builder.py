"""``HandlerBuilder`` (the fluent handler builder) and ``create_handler``."""

from __future__ import annotations

from fsm_llm.core.definitions import BuildError

from .base import BaseHandler
from .lambda_handler import LambdaHandler
from .protocol import ConditionLambda, ExecutionLambda, HandlerTiming


class HandlerBuilder:
    """Fluent builder of a handler from lambdas; every condition set must hold.

    Each chain step returns the builder, ``.do()`` returns the built handler.
    Execution is synchronous only: an ``async def`` execution lambda builds
    but fails at run time ("non-dict result: coroutine").

    Example::

        handler = (create_handler("data_validator")
                   .at(HandlerTiming.PRE_PROCESSING)
                   .on_state("collecting_data")
                   .when_context_has("user_input")
                   .with_priority(50)
                   .do(lambda ctx: validate_and_clean_data(ctx)))
    """

    def __init__(self, name: str = "LambdaHandler"):
        """*name* is the handler's name in logs and errors."""
        self.name = name
        self.condition_lambdas: list[ConditionLambda] = []
        self.execution_lambda: ExecutionLambda | None = None
        self.timings: set[HandlerTiming] | None = None
        self.states: set[str] = set()
        self.target_states: set[str] = set()
        self.required_keys: set[str] = set()
        self.updated_keys: set[str] = set()
        self.priority: int = 100
        self.not_states: set[str] = set()
        self.not_target_states: set[str] = set()
        # Named ``is_critical`` because ``critical`` is the fluent method below.
        self.is_critical: bool = False

    def with_priority(self, priority: int) -> HandlerBuilder:
        """Set the execution priority: lower numbers run first (default 100)."""
        self.priority = priority
        return self

    def critical(self, value: bool = True) -> HandlerBuilder:
        """Mark the handler critical (``False`` clears the mark).

        A critical handler's failure raises ``HandlerExecutionError`` even when
        the ``HandlerSystem`` runs in ``handler_error_mode="continue"``.
        """
        self.is_critical = value
        return self

    def when(self, condition: ConditionLambda) -> HandlerBuilder:
        """Add a condition lambda; the handler runs only when all return True."""
        self.condition_lambdas.append(condition)
        return self

    def at(self, *timings: HandlerTiming) -> HandlerBuilder:
        """Run at the given timings (added to those already set)."""
        if self.timings is None:
            self.timings = set()
        self.timings.update(timings)
        return self

    def on_state(self, *states: str) -> HandlerBuilder:
        """Run only when the current state is one of *states*."""
        self.states.update(states)
        return self

    def not_on_state(self, *states: str) -> HandlerBuilder:
        """Do not run when the current state is one of *states*."""
        self.not_states.update(states)
        return self

    def on_target_state(self, *states: str) -> HandlerBuilder:
        """Run only when the transition target is one of *states*."""
        self.target_states.update(states)
        return self

    def not_on_target_state(self, *states: str) -> HandlerBuilder:
        """Do not run when the transition target is one of *states*."""
        self.not_target_states.update(states)
        return self

    def when_context_has(self, *keys: str) -> HandlerBuilder:
        """Run only when the context holds every one of *keys*."""
        self.required_keys.update(keys)
        return self

    def when_keys_updated(self, *keys: str) -> HandlerBuilder:
        """Run only when at least one of *keys* is being updated."""
        self.updated_keys.update(keys)
        return self

    def on_state_entry(self, *states: str) -> HandlerBuilder:
        """Same as ``.at(HandlerTiming.POST_TRANSITION).on_target_state(*states)``."""
        return self.at(HandlerTiming.POST_TRANSITION).on_target_state(*states)

    def on_state_exit(self, *states: str) -> HandlerBuilder:
        """Same as ``.at(HandlerTiming.PRE_TRANSITION).on_state(*states)``."""
        return self.at(HandlerTiming.PRE_TRANSITION).on_state(*states)

    def on_context_update(self, *keys: str) -> HandlerBuilder:
        """Same as ``.at(HandlerTiming.CONTEXT_UPDATE).when_keys_updated(*keys)``."""
        return self.at(HandlerTiming.CONTEXT_UPDATE).when_keys_updated(*keys)

    def do(self, execution: ExecutionLambda) -> BaseHandler:
        """Set the execution lambda and return the built handler (see ``build``)."""
        self.execution_lambda = execution
        return self.build()

    def build(self) -> BaseHandler:
        """Build a handler from the current configuration.

        Raises ``BuildError`` (a ``ValueError``) when the execution lambda is not
        set or not callable. Nothing else about it is checked: an ``async def``
        one builds and fails when it runs.
        """
        if not self.execution_lambda:
            raise BuildError("Execution lambda is required - use .do() to set it")
        if not callable(self.execution_lambda):
            raise BuildError(
                "Execution lambda must be callable, "
                f"got {type(self.execution_lambda).__name__}"
            )

        handler = LambdaHandler(
            name=self.name,
            condition_lambdas=self.condition_lambdas.copy(),
            execution_lambda=self.execution_lambda,
            timings=self.timings.copy() if self.timings is not None else None,
            states=self.states.copy(),
            target_states=self.target_states.copy(),
            required_keys=self.required_keys.copy(),
            updated_keys=self.updated_keys.copy(),
            priority=self.priority,
            not_states=self.not_states.copy(),
            not_target_states=self.not_target_states.copy(),
            critical=self.is_critical,
        )

        return handler


def create_handler(name: str = "LambdaHandler") -> HandlerBuilder:
    """Return a new ``HandlerBuilder``; *name* names the handler in logs.

    Example::

        handler = (create_handler("my_handler")
                   .at(HandlerTiming.PRE_PROCESSING)
                   .on_state("active")
                   .do(lambda ctx: {"processed": True}))
    """
    return HandlerBuilder(name)
