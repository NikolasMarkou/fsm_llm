"""Run-level guards of the agent patterns: the holder that carries a budget or timeout error out of
a handler or a private primitive.

A ``RunScope`` is the state of ONE attempt (``Agent.arun`` and a frame make one per run), kept on the
attempt's copy of the agent; ``scope_of(agent)`` reads it. ``Agent._held_stop`` ends the run with the error
its ``holder`` took, as a value (``stopped_result``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fsm_llm.agents.constants import StopReason
from fsm_llm.agents.exceptions import AgentTimeoutError, BudgetExhaustedError
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunCancelledError
from fsm_llm.logging import logger

# Errors that end a whole run even when a sub-agent raises them inside a handler (a cancelled
# context included: D-008 of plan 7efd5cb4).
RUN_ENDING_ERRORS: tuple[type[Exception], ...] = (
    AgentTimeoutError,
    BudgetExhaustedError,
    RunCancelledError,
)


class RunEndingErrorHolder:
    """Carries a run-ending error (``RUN_ENDING_ERRORS``: budget, timeout, cancel) out of an FSM
    handler or a tool to the driver.

    Core's default handler error mode (``continue``) swallows a handler's raise and a tool never
    raises, so a sub-agent's error cannot propagate from inside the code that ran it. That code
    stores it here and stops starting new work; the driver reads it after the run loop.

    Interface contract (ADaPT subtasks and Orchestrator workers, through ``RunScope.holder``):
        - One per ``run()`` call. Never store it on ``self``: agents are shared across threads and
          recursive runs.
        - ``capture(exc)``: True when ``exc`` is one of ``RUN_ENDING_ERRORS`` (the first one is
          kept, later ones only logged), False otherwise, so the caller records any other exception
          as an ordinary failure.
        - ``capture_stop_of(result)``: the same for a sub-run that returned its stop as a value: the one
          rule of a worker and of a subtask.
        - ``is_set``: True once an error is held; stop starting new work.
        - ``error``: the held error, ``None`` when empty.
    """

    def __init__(self) -> None:
        self.error: Exception | None = None

    @property
    def is_set(self) -> bool:
        return self.error is not None

    def capture_stop_of(self, result: Any) -> bool:
        """``capture`` of the run-ending error a sub-run returned as its value (``ending_error_of``):
        False for any other result, and for what is no ``RunResult``."""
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
    """What one attempt of an ``Agent`` run holds beside the agent's settings. Every field has the value of
    an agent that is in no run."""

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
    """The scope of the attempt *agent* is the copy of; a new empty one for an agent in no run."""
    scope: RunScope | None = agent._scope
    return RunScope() if scope is None else scope


# DECISION plan-2026-12-12T001207-8c77cf9e/D-191
# A private step that calls host code with an effect (`verify_answer`, `memory_remember`) asks this first: the
# engine runs an ungated tool whatever the token says, and a cancel can land on the silent turn that enters the
# step. It reads the token only: a budget that runs out on that turn still lets the step run. Do NOT drop the
# check (a cancelled run would be judged, or stored in memory). See decisions.md D-191.
def run_cancelled(agent: Any) -> bool:
    """Whether the cancel token of the context *agent* was given is set (``False`` with no context)."""
    context = agent._context
    return context is not None and context.cancel.cancelled


def is_forced_stop(result: RunResult) -> bool:
    """True for a ``max_iterations`` FORCED stop: the pattern's own verdict, which ships an answer and maps to
    ``aborted/budget_spent`` like a spent budget (``status_of_stop_reason``). The tell is ``detail``: a spent
    budget names the ``budget`` the engine stopped on, a forced stop has the ``stop_reason`` ``max_iterations``
    and no ``budget``. Never raises."""
    detail = result.detail
    return (
        "budget" not in detail
        and "shared_budget" not in detail
        and detail.get("stop_reason") == StopReason.MAX_ITERATIONS.value
    )


def ending_error_of(result: RunResult) -> Exception | None:
    """The run-ending error that *result* (a sub-run of an ``Agent``) stands for: ``aborted/cancelled`` is
    ``RunCancelledError``, ``aborted/budget_spent`` with the budget ``seconds`` an ``AgentTimeoutError`` and
    any other spent budget a ``BudgetExhaustedError``; ``None`` for a result that ended any other way, a
    ``max_iterations`` forced stop included (``is_forced_stop``: it ships an answer and the parent goes on), and a
    suspension (``aborted/needs_user_input``: the sub-run stood still, which ends only that sub-run, so the
    parent goes on as for a failed one, plan 9ee64bbc D-013). The inverse of ``stopped_result``, for a parent that
    keeps the ``RunEndingErrorHolder`` rule. Never raises."""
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

    Interface contract (callers: ``agents.agent.Agent``, for the error a worker or sub-run left in a run's
    holder, and ``adapt_subtasks.sub_run`` for a sub-run with no time left): a timeout or a budget is
    ``aborted/budget_spent`` with ``detail["budget"]`` (``"seconds"`` or the budget the error names) and
    ``detail["limit"]``, a cancel is ``aborted/cancelled``, exactly the values ``FsmInstance.arun`` returns
    for the same stops. With *run* (a result the run still produced) its answer, outputs and detail stay and
    only the status, the reason and the budget facts change. Never raises.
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
