"""Run-level guards: the scope of one attempt and the holder of a run-ending error.

A ``RunScope`` is the state of ONE attempt (``Agent.arun`` and a frame make one per
run), kept on the attempt's copy of the agent, never on the shared agent.
``Agent._held_stop`` ends the run with the error its ``holder`` took, as a value.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fsm_llm.agents.constants import StopReason
from fsm_llm.agents.exceptions import AgentTimeoutError, BudgetExhaustedError
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunCancelledError
from fsm_llm.logging import logger

# Errors that end a whole run even when a sub-agent raises them inside a tool (a cancelled
# context included).
RUN_ENDING_ERRORS: tuple[type[Exception], ...] = (
    AgentTimeoutError,
    BudgetExhaustedError,
    RunCancelledError,
)


class RunEndingErrorHolder:
    """Carries a run-ending error (``RUN_ENDING_ERRORS``) out of a tool to the driver.

    A tool never raises, so the code that ran a sub-agent stores its error here and
    stops starting new work; the driver reads it after the run loop. One per run: never
    store it on ``self``. ``capture(exc)`` keeps the first such error and is False for
    any other exception.
    """

    def __init__(self) -> None:
        self.error: Exception | None = None

    @property
    def is_set(self) -> bool:
        return self.error is not None

    def capture_stop_of(self, result: Any) -> bool:
        """``capture`` of the run-ending error a sub-run returned as its value.

        False for any other result and for what is no ``RunResult``.
        """
        stop = ending_error_of(result) if isinstance(result, RunResult) else None
        return stop is not None and self.capture(stop)

    def capture(self, exc: BaseException) -> bool:
        if not isinstance(exc, RUN_ENDING_ERRORS):
            return False
        if self.error is None:
            self.error = exc
        else:
            logger.warning(f"Run already ending; dropping a later error: {exc}")
        return True


@dataclass
class RunScope:
    """What one attempt of an ``Agent`` run holds beside the agent's settings.

    Every field defaults to the value of an agent that is in no run.
    """

    #: the caller's task
    task: str | None = None
    #: the caller's ``initial_context``, ``None`` when none was given
    seed: dict[str, Any] | None = None
    #: the ``time.monotonic()`` reading at which the run's wall clock (``config.timeout_seconds``) is spent
    deadline: float | None = None
    #: the task with the block ``memory_recall`` put before it (the task of a verification retry)
    recalled_task: str | None = None
    #: set once the run's ``API`` exists: the reader of the last reply of the run (``""`` when none)
    reply: Callable[[], str] = str
    #: set with ``reply``: the reader of the public context so far (what ``RunResult.outputs`` would hold)
    outputs: Callable[[], dict[str, Any]] = dict
    #: where a worker or sub-run leaves the error that ends the run
    holder: RunEndingErrorHolder = field(default_factory=RunEndingErrorHolder)
    #: what the body of a critical private primitive raised
    primitive_error: Exception | None = None


def scope_of(agent: Any) -> RunScope:
    """The scope of the attempt *agent* is the copy of; a new one outside a run."""
    scope: RunScope | None = agent._scope
    return RunScope() if scope is None else scope


# A private step that calls host code with an effect asks this first, because a cancel can land on the silent turn that enters the step: never drop the check.
def run_cancelled(agent: Any) -> bool:
    """True when the cancel token of *agent*'s context is set; False with no context."""
    context = agent._context
    return context is not None and context.cancel.cancelled


# A spent STEP ledger is no stop here: the step this primitive runs in was charged before it.
def run_stopped(agent: Any) -> bool:
    """True when a primitive that runs several tools must start no further one: the run is
    cancelled, or its clock or the shared one is spent. The next step of the run ends it."""
    deadline = scope_of(agent).deadline
    if run_cancelled(agent) or (deadline is not None and time.monotonic() >= deadline):
        return True
    context = agent._context
    return context is not None and context.budget_spent() == "seconds"


def is_forced_stop(result: RunResult) -> bool:
    """True for a ``max_iterations`` FORCED stop, the pattern's own verdict.

    Unlike a spent budget its ``detail`` names no ``budget``.
    """
    detail = result.detail
    return (
        "budget" not in detail
        and "shared_budget" not in detail
        and detail.get("stop_reason") == StopReason.MAX_ITERATIONS.value
    )


def ending_error_of(result: RunResult) -> Exception | None:
    """The run-ending error that *result* (a sub-run) stands for, else ``None``.

    ``None`` also for a ``max_iterations`` forced stop and a suspension: those end only
    the sub-run and the parent goes on. The inverse of ``stopped_result``.
    """
    if result.status is not Status.ABORTED or is_forced_stop(result):
        return None
    if result.reason is Reason.CANCELLED:
        return RunCancelledError()
    if result.reason is Reason.BUDGET_SPENT:
        budget = str(result.detail.get("budget", "steps"))
        limit = result.detail.get("limit")
        limit = limit if isinstance(limit, (int, float)) else 0
        if budget == "seconds":
            return AgentTimeoutError(float(limit))
        return BudgetExhaustedError(budget, limit)
    return None


def stopped_result(error: Exception, run: RunResult | None = None) -> RunResult:
    """The engine's value for a run that *error* (one of ``RUN_ENDING_ERRORS``) stopped.

    With *run* (a result the run still produced) its answer, outputs and detail stay and
    only the status, the reason and the budget facts change.
    """
    detail: dict[str, Any]
    if isinstance(error, RunCancelledError):
        status, reason, detail = Status.ABORTED, Reason.CANCELLED, {}
    elif isinstance(error, AgentTimeoutError):
        detail = {"budget": "seconds", "limit": error.timeout_seconds}
        status, reason = Status.ABORTED, Reason.BUDGET_SPENT
    else:
        limit = getattr(error, "limit", None)
        detail = {"budget": getattr(error, "budget_type", "steps"), "limit": limit}
        status, reason = Status.ABORTED, Reason.BUDGET_SPENT
    if run is None:
        return RunResult(
            status=status, reason=reason, detail={"kind": "pattern", **detail}
        )
    return run.model_copy(
        update={"status": status, "reason": reason, "detail": {**run.detail, **detail}}
    )
