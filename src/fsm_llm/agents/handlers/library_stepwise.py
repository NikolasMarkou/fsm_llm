"""The step-wise pattern factories of the handler library (split from ``library.py``, plan a555dcfe).

The Plan-and-Execute four (``agents.plan_step_executor``, ``plan_step_fresh_keys``, ``plan_step_checker`` and
``plan_replan_counter``; bodies in ``plan_execute.py``). The interface contract of a factory is in
``library.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    HandlerNames,
    HandlerPriorities,
    PlanExecuteStates,
)
from fsm_llm.agents.tools import has_tools
from fsm_llm.tools import require_int_limit

from .context import HandlerContext
from .freshness import make_fresh_keys_handler
from .library_support import _keys, _on_entry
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
