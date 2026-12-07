"""The step-wise pattern factories of the handler library (split from ``library.py``, plan a555dcfe).

The Plan-and-Execute four (``agents.plan_step_executor``, ``plan_step_fresh_keys``, ``plan_step_checker`` and
``plan_replan_counter``; bodies in ``plan_execute.py``) and the Evaluator-Optimizer three (``agents.evalopt_evaluator``,
``refine_entry`` and ``refine_exit``; body in ``evaluator_optimizer.py``). The interface contract of a factory
is in ``library.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    EvalOptStates,
    HandlerNames,
    HandlerPriorities,
    PlanExecuteStates,
)
from fsm_llm.agents.tools import has_tools
from fsm_llm.core.definitions import AgentError
from fsm_llm.handlers import create_handler
from fsm_llm.tools import require_int_limit

from .context import HandlerContext
from .evaluator_optimizer import evaluate_output
from .freshness import make_fresh_keys_handler, make_redraft_handlers
from .library_support import _keys, _on_entry, _priority, _states
from .plan_execute import (
    make_replan_handler,
    make_result_checker,
    make_step_tracker,
)

if TYPE_CHECKING:
    from fsm_llm.core.definitions.executable_pattern import HandlerBinding
    from fsm_llm.handlers import BaseHandler


def plan_step_executor(
    ctx: HandlerContext, binding: HandlerBinding | None = None
) -> list[BaseHandler]:
    """``agents.plan_step_executor``: bounds the plan and describes the current step on entry to ``execute_step``."""
    return _on_entry(
        HandlerNames.PLAN_STEP_EXECUTOR,
        binding,
        PlanExecuteStates.EXECUTE_STEP,
        HandlerPriorities.TOOL_EXECUTOR,
        make_step_tracker(),
    )


def plan_step_fresh_keys(
    ctx: HandlerContext, binding: HandlerBinding | None = None
) -> list[BaseHandler]:
    """``agents.plan_step_fresh_keys``: clears ``step_result`` on entry to ``execute_step`` (core extracts a key only while unset)."""
    return _on_entry(
        HandlerNames.PLAN_STEP_FRESH_KEYS,
        binding,
        PlanExecuteStates.EXECUTE_STEP,
        HandlerPriorities.TOOL_EXECUTOR,
        make_fresh_keys_handler(_keys(binding, (ContextKeys.STEP_RESULT,))),
    )


def plan_step_checker(
    ctx: HandlerContext, binding: HandlerBinding | None = None
) -> list[BaseHandler]:
    """``agents.plan_step_checker``: records the step and decides ``step_failed`` on entry to ``check_result``.

    The cap is the option ``max_replans`` (at least 0: no replans). It runs one priority after the
    tool executor, which writes the status it reads.
    """
    # DECISION plan-2026-09-29T103145-06a5ec0a/D-032
    # step_failed is decided on check_result ENTRY, from the status of the
    # tool that just ran (the executor above, D-024 order), and routes the
    # check_result turn that follows. Do NOT move it to PRE_TRANSITION on
    # check_result (core picks the edge before PRE_TRANSITION runs, D-031)
    # and do NOT let the model extract step_failed (a False seed is never
    # re-extracted, and a guessed verdict is not a tool outcome). The
    # max_replans check lives here too, so a failure past the cap routes to
    # synthesize instead of entering replan. See decisions.md D-032.
    limit = require_int_limit(
        "max_replans",
        ctx.options.get("max_replans", Defaults.MAX_REPLANS),
        minimum=0,
    )
    return _on_entry(
        HandlerNames.PLAN_STEP_CHECKER,
        binding,
        PlanExecuteStates.CHECK_RESULT,
        HandlerPriorities.TOOL_EXECUTOR + 1,
        make_result_checker(limit, toolless=not has_tools(ctx.tools)),
    )


def plan_replan_counter(
    ctx: HandlerContext, binding: HandlerBinding | None = None
) -> list[BaseHandler]:
    """``agents.plan_replan_counter``: counts the replan and reopens ``plan_steps`` on entry to ``replan``."""
    return _on_entry(
        HandlerNames.PLAN_REPLANNER,
        binding,
        PlanExecuteStates.REPLAN,
        HandlerPriorities.TOOL_EXECUTOR,
        make_replan_handler(),
    )


def evalopt_evaluator(
    ctx: HandlerContext, binding: HandlerBinding | None = None
) -> list[BaseHandler]:
    """``agents.evalopt_evaluator``: runs the host's ``evaluation_fn`` on entry to ``evaluate`` and records the verdict.

    Reads the required callable ``evaluation_fn`` (``ctx.callables``) and the option ``max_refinements`` (at
    least 0), the default for a context that carries no ``_max_refinements``. ``AgentError`` without the callable.
    """
    limit = require_int_limit(
        "max_refinements",
        ctx.options.get("max_refinements", Defaults.MAX_REFINEMENTS),
        minimum=0,
    )
    evaluation_fn = ctx.callables.get("evaluation_fn")
    if not callable(evaluation_fn):
        raise AgentError("agents.evalopt_evaluator needs the callable 'evaluation_fn'")
    return _on_entry(
        HandlerNames.EVAL_OPT_EVALUATOR,
        binding,
        EvalOptStates.EVALUATE,
        HandlerPriorities.TOOL_EXECUTOR,
        lambda context: evaluate_output(context, evaluation_fn, limit),
    )


def _redraft() -> tuple[
    Callable[[dict[str, Any]], dict[str, Any]],
    Callable[[dict[str, Any]], dict[str, Any]],
]:
    """The ``refine`` (entry, exit) pair over ``generated_output`` and ``previous_output``."""
    # DECISION plan-2026-09-24T045559-3e4eb3e5/D-013: refine must re-extract
    # generated_output (core skips a set key), so entering refine moves
    # the draft to previous_output and leaving it restores the draft if
    # none was produced. Do NOT drop the stash: refine's prompt reads it.
    # The evaluation keys need no clearing: the evaluator rewrites them.
    return make_redraft_handlers(
        ContextKeys.GENERATED_OUTPUT, ContextKeys.PREVIOUS_OUTPUT
    )


def refine_entry(
    ctx: HandlerContext, binding: HandlerBinding | None = None
) -> list[BaseHandler]:
    """``agents.refine_entry``: on entry to ``refine`` the draft moves to ``previous_output`` so it is extracted again."""
    return _on_entry(
        HandlerNames.EVAL_OPT_REFINE_ENTRY,
        binding,
        EvalOptStates.REFINE,
        HandlerPriorities.TOOL_EXECUTOR,
        _redraft()[0],
    )


def refine_exit(
    ctx: HandlerContext, binding: HandlerBinding | None = None
) -> list[BaseHandler]:
    """``agents.refine_exit``: on exit from ``refine`` the stashed draft is restored when none was produced."""
    return [
        create_handler(HandlerNames.EVAL_OPT_REFINE_EXIT)
        .with_priority(_priority(binding, HandlerPriorities.TOOL_EXECUTOR))
        .on_state_exit(*_states(binding, (EvalOptStates.REFINE,)))
        .do(_redraft()[1])
    ]
