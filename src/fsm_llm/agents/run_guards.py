"""Run-level guards of the agent patterns: a caller's evaluation gate that fails closed and the
holder that carries a budget or timeout error out of a handler or a private primitive.

``run_holder(scope)`` is the one holder of a run, kept in the run's ``scope`` (``HookContext.scope``);
the hook ``agents.raise_run_ending_error`` (``run_hooks/hooks.py``) re-raises it."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fsm_llm.agents.constants import StopReason
from fsm_llm.agents.definitions import EvaluationResult
from fsm_llm.agents.exceptions import AgentTimeoutError, BudgetExhaustedError
from fsm_llm.core.codes import SUSPENSION_REASONS, Reason, Status
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunCancelledError
from fsm_llm.logging import logger


def run_evaluation_fn(
    evaluation_fn: Callable[..., Any], *args: Any
) -> EvaluationResult:
    """Run a caller's ``evaluation_fn`` so that it can only fail closed.

    Interface contract (caller: the evaluator tool of ``pattern_callables``):
        - ``evaluation_fn``: the caller's gate, called as ``evaluation_fn(*args)``
          (the tool passes the output text and the named context keys).
        - Returns the function's ``EvaluationResult`` unchanged; an exception,
          or any other return value (a bool, a dict, ``None``), becomes a
          FAILED evaluation (``passed=False``, ``score=0.0``, feedback
          ``"Evaluation error: ..."``) and a WARNING is logged.
        - Never raises (``Exception`` only; ``BaseException`` still passes).
    """
    # DECISION plan-2026-11-05T134105-5ed71cf2/D-012
    # Do NOT let the exception or a wrong-typed return leave this function: an
    # evaluation that fails any other way once left no verdict, and the loop took
    # the model's own (Reflexion) or shipped the first draft (EvaluatorOptimizer),
    # so an outage of the caller's verifier shipped an unverified answer as a
    # success. Do NOT abort the run instead: the loop refines on a failed
    # verdict. See decisions.md D-012.
    try:
        result = evaluation_fn(*args)
    except Exception as e:
        logger.opt(exception=True).warning(
            "Evaluation function raised an exception: {}", e
        )
        return EvaluationResult(
            passed=False, score=0.0, feedback=f"Evaluation error: {e}"
        )
    if not isinstance(result, EvaluationResult):
        logger.warning(
            "Evaluation function returned "
            f"{type(result).__name__}, not EvaluationResult; counted as failed"
        )
        return EvaluationResult(
            passed=False,
            score=0.0,
            feedback=(
                "Evaluation error: evaluation_fn returned "
                f"{type(result).__name__}, not EvaluationResult"
            ),
        )
    return result


#: The reasons the engine ends a run with when it stopped it (``FsmInstance.arun``): the run has no verdict.
#: A suspension (``SUSPENSION_REASONS``: a run that stood still and needs input it cannot get) is one too
#: (plan 9ee64bbc D-013, D-020): it has no answer, so it is never judged, retried or rewritten.
_STOP_REASONS = frozenset(
    {
        Reason.CANCELLED,
        Reason.BUDGET_SPENT,
        Reason.PROVIDER_ERROR,
        Reason.PROMPT_TOO_LARGE,
        *SUSPENSION_REASONS,
    }
)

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
    stores it here and stops starting new work; the driver re-raises it after the run loop.

    Interface contract (ADaPT subtasks; Orchestrator workers through ``run_holder``):
        - One per ``run()`` call. Never store it on ``self``: agents are shared across threads and
          recursive runs.
        - ``capture(exc)``: True when ``exc`` is one of ``RUN_ENDING_ERRORS`` (the first one is
          kept, later ones only logged), False otherwise, so the caller records any other exception
          as an ordinary failure.
        - ``is_set``: True once an error is held; stop starting new work.
        - ``raise_if_set()``: re-raise the held error; no-op when empty.
    """

    def __init__(self) -> None:
        self.error: Exception | None = None

    @property
    def is_set(self) -> bool:
        return self.error is not None

    def capture(self, exc: BaseException) -> bool:
        if not isinstance(exc, RUN_ENDING_ERRORS):
            return False
        if self.error is None:
            self.error = exc
        else:
            logger.warning(f"Run already ending; dropping a later error: {exc}")
        return True

    def raise_if_set(self) -> None:
        if self.error is not None:
            raise self.error


def run_holder(scope: dict[str, Any]) -> RunEndingErrorHolder:
    """The one ``RunEndingErrorHolder`` of a run, kept in its *scope*."""
    holder: RunEndingErrorHolder = scope.setdefault(
        "run_ending_error_holder", RunEndingErrorHolder()
    )
    return holder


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


def run_stopped(result: RunResult) -> bool:
    """True when the engine STOPPED the run (a set cancel token, a spent step ledger or clock, a provider
    failure, a suspension such as ``aborted/needs_user_input``) instead of the pattern reaching a verdict: *result* is then no answer, so a consumer that judges,
    retries or rewrites answers must leave it as it is. A ``max_iterations`` forced stop is a verdict (see
    ``is_forced_stop``), not a stop. Never raises."""
    return result.reason in _STOP_REASONS and not is_forced_stop(result)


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
