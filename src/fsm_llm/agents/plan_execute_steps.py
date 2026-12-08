"""The step bookkeeping of Plan-and-Execute: the bodies of its two private primitives.

Interface contract (``patterns/plan_execute.json`` applies both through ``pattern_primitives``):

- ``describe_step(context) -> {"plan_run": updates}`` (state ``describe_step``, after a plan or a
  replan): bounds the plan and describes the current step.
- ``check_step(context, handlers, checker) -> {"plan_run": updates}`` (state ``check_result``): runs
  the tool the step selected (``handlers.execute_tool``; ``handlers`` is the run's own ``AgentHandlers``,
  ``None`` for a run with no tool), records the step (``checker``) and describes the next one. Besides the
  context keys it reads, *context* holds ``trace_length`` (entries of ``agent_trace``) and ``replans``.
  ``AgentError``, before anything runs, when the registry holds a ``requires_approval`` tool. Never
  raises for a tool.

``updates`` are context updates in handler form (``None`` removes the key); ``agent_trace`` holds only
the NEW entries and ``iteration_count`` counts the model turns of the run (1 per plan, 2 per step). The
``recorded`` state of the file writes each of them with ``set``.

``bounded_plan(value) -> list`` is the one rule for ``plan_steps``: a list is kept (cut to
``Defaults.MAX_PLAN_STEPS`` with a WARNING); a non-blank string is ONE step, never a sequence of
characters; any other value is an empty plan (a WARNING unless None). ``make_result_checker(max_replans,
*, toolless=False)`` reads the ``ToolRunStatus`` of the step's tool call; with ``toolless=True`` (the run
has no tool, ``agents.tools.has_tools``) a step that recorded a non-empty result counts as a success,
because no tool status could ever prove it. Never raises.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    LogMessages,
    StopReason,
    ToolRunStatus,
)
from fsm_llm.agents.handlers.executor import AgentHandlers
from fsm_llm.agents.tools import flagged_tool_names
from fsm_llm.core.definitions import AgentError
from fsm_llm.logging import logger

__all__ = [
    "PLAN_RUN",
    "REPLANS",
    "TRACE_LENGTH",
    "bounded_plan",
    "check_step",
    "describe_step",
    "make_result_checker",
    "track_step",
]

#: The one context key the two primitives write; the ``recorded`` state spreads and drops it.
PLAN_RUN = "plan_run"
#: The two inputs of ``check_step`` that are no context key of their own.
TRACE_LENGTH = "trace_length"
REPLANS = "replans"

_Body = Callable[[dict[str, Any]], dict[str, Any]]


def bounded_plan(value: Any) -> list[Any]:
    """``plan_steps`` as a list of at most ``Defaults.MAX_PLAN_STEPS`` steps (see the module docstring)."""
    if isinstance(value, list):
        plan = value
    elif isinstance(value, str):
        plan = [value.strip()] if value.strip() else []
        logger.warning("plan_steps is a string, not a list: treated as one step")
    else:
        if value is not None:
            logger.warning(
                f"plan_steps is a {type(value).__name__}, not a list: ignored"
            )
        plan = []
    limit = Defaults.MAX_PLAN_STEPS
    if len(plan) > limit:
        logger.warning(f"Plan of {len(plan)} steps capped at {limit} steps")
        plan = plan[:limit]
    return plan


def track_step(context: dict[str, Any]) -> dict[str, Any]:
    """Bound the plan and describe the current step (unchanged past the end of the plan)."""
    raw = context.get(ContextKeys.PLAN_STEPS, [])
    plan_steps = bounded_plan(raw)
    updates: dict[str, Any] = {}
    if plan_steps != raw:
        updates[ContextKeys.PLAN_STEPS] = plan_steps
    current_index = context.get(ContextKeys.CURRENT_STEP_INDEX, 0)
    if current_index < len(plan_steps):
        step_desc = plan_steps[current_index]
        total = len(plan_steps)
        logger.info(
            LogMessages.PLAN_STEP.format(
                current=current_index + 1,
                total=total,
                description=str(step_desc)[:80],
            )
        )
        updates[ContextKeys.CURRENT_STEP_DESCRIPTION] = (
            f"Step {current_index + 1}/{total}: {step_desc}"
        )
    return updates


def make_result_checker(max_replans: int, *, toolless: bool = False) -> _Body:
    """Record the step and decide ``step_failed`` from the tool status."""

    def check_result(context: dict[str, Any]) -> dict[str, Any]:
        plan_steps = bounded_plan(context.get(ContextKeys.PLAN_STEPS, []))
        current_index = context.get(ContextKeys.CURRENT_STEP_INDEX, 0)
        step_results = list(context.get(ContextKeys.STEP_RESULTS) or [])

        # DECISION plan_2026-05-31_f08da86d/D-001 [STALE]: tie the per-entry
        # `success` flag to a REAL tool execution for this step. A weak
        # model that NARRATES a step (zero tool calls) must not produce a
        # success=True entry that passes _has_execution_evidence. The
        # tool run comes just before this one in `check_step` (D-024) and
        # writes TOOL_STATUS "success"/"failed" ONLY when
        # a tool genuinely ran (else "skipped"/"rejected"). Do NOT edit
        # _has_execution_evidence instead (see decisions.md D-001).
        status = context.get(ContextKeys.TOOL_STATUS)
        tool_ran = status in ToolRunStatus.RAN
        step_failed = status == ToolRunStatus.FAILED
        # A tool step records the tool observation, not the pre-tool note.
        observation = context.get(ContextKeys.TOOL_RESULT) if tool_ran else None
        step_result = observation or context.get(ContextKeys.STEP_RESULT)
        # DECISION plan-2026-11-28T175224-276ef57a/D-041
        # A run with NO tool (a built agent is a prompt over this pattern) has no tool status that
        # could prove a step, so with the rule above every one of its steps recorded `success: false`:
        # the run reached `synthesize` and wrote its answer and still ended `failed/no_result` (9b and
        # 27b, 0 of 18 built-agent runs ok), and the false flags in `step_results` were read by the
        # synthesize reply, which then told the user that the steps "failed". Without a tool, a step
        # with a recorded result IS the execution. Do NOT drop the tool rule for a run that has tools
        # (D-001: a narrated step must not pass), do NOT count a step with no result (an empty plan
        # or a step the model left blank stays no evidence) and do NOT decide it from the answer text.
        step_ok = status == ToolRunStatus.SUCCESS or (toolless and not step_failed)
        if step_result:
            step_results.append(
                {
                    "step_index": current_index,
                    "result": str(step_result),
                    "success": step_ok,
                }
            )

        updates: dict[str, Any] = {
            ContextKeys.STEP_RESULTS: step_results,
            ContextKeys.STEP_FAILED: step_failed,
        }
        # DECISION plan-2026-10-01T093600-944e2692/D-043: a timed-out step
        # (outcome unknown: it may still run and take effect) ends the
        # plan and goes to synthesis. Do NOT treat it as failed (a replan
        # would run the same side effect again) nor as done (the next
        # step would build on an outcome nobody knows).
        # DECISION plan-2026-10-01T093600-944e2692/D-047: the plan was cut
        # short, so the run did not reach its goal: record NO_RESULT (read
        # by `_run_outcome`, success=False). Do NOT leave it unrecorded
        # (an earlier successful step read as evidence, success=True) and
        # do NOT record MAX_ITERATIONS or STALLED (no budget ran out).
        if status == ToolRunStatus.UNKNOWN:
            logger.warning(
                f"Step {current_index + 1} timed out with an unknown "
                "outcome: synthesizing the results so far"
            )
            updates[ContextKeys.ALL_STEPS_COMPLETE] = True
            updates[ContextKeys.FORCED_STOP_REASON] = StopReason.NO_RESULT.value
        elif step_failed:
            if context.get(ContextKeys.REPLAN_COUNT, 0) >= max_replans:
                logger.warning(
                    f"Step {current_index + 1} failed with {max_replans} "
                    "replans used: synthesizing the results so far"
                )
                updates[ContextKeys.ALL_STEPS_COMPLETE] = True
                # DECISION plan-2026-11-05T134105-5ed71cf2/D-011
                # Same seam as the UNKNOWN branch (D-047): the cap cuts the
                # plan short, so the run did not reach its goal. Do NOT
                # leave it unrecorded (an earlier successful step reads as
                # evidence and the run ships success=True).
                updates[ContextKeys.FORCED_STOP_REASON] = StopReason.NO_RESULT.value
        else:
            next_index = current_index + 1
            updates[ContextKeys.CURRENT_STEP_INDEX] = next_index
            if next_index >= len(plan_steps):
                updates[ContextKeys.ALL_STEPS_COMPLETE] = True
        return updates

    return check_result


def _applied(context: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """*context* as the next reader sees it: *updates* applied, ``None`` entries gone."""
    return {k: v for k, v in {**context, **updates}.items() if v is not None}


def describe_step(context: dict[str, Any]) -> dict[str, Any]:
    """The primitive after a plan or a replan (see the module docstring)."""
    updates = track_step(context)
    updates[ContextKeys.ITERATION_COUNT] = (
        context.get(ContextKeys.ITERATION_COUNT, 0) + 1
    )
    return {PLAN_RUN: updates}


# DECISION plan-2026-09-29T103145-06a5ec0a/D-032
# step_failed is decided HERE, in the one call that ran the step's tool, from the status of that
# run, and routes the transitions that follow. Do NOT let the model extract step_failed (a False
# seed is never re-extracted, and a guessed verdict is not a tool outcome). The max_replans check
# lives in the checker too, so a failure past the cap routes to synthesize instead of replan.
# DECISION plan-2026-12-08T081741-86494fb1/D-006
# The tool of a step runs inside this private primitive, through the same `AgentHandlers` executor the
# handler pattern used (unknown tool, stall count, input recovery, redaction, observation, timeout).
# Do NOT move it to a `call` state per tool (declared parameters only, and a result over the record
# limit is lost), do NOT hand the executor `ShownResults`, and do NOT drop the flagged-tool refusal:
# the executor is built with no approval predicate. The `AgentHandlers` instance is per run: it holds
# the stall count. See decisions.md D-006.
def check_step(
    context: dict[str, Any], handlers: AgentHandlers | None, checker: _Body
) -> dict[str, Any]:
    """The primitive of ``check_result`` (see the module docstring)."""
    if handlers is not None and (flagged := flagged_tool_names(handlers.registry)):
        raise AgentError(
            f"the plan executor has no human-in-the-loop approval, but tools "
            f"{flagged} have requires_approval=True"
        )
    done = context.pop(TRACE_LENGTH, 0)
    context[ContextKeys.REPLAN_COUNT] = context.pop(REPLANS, 0)
    # the executor numbers a step by the length of the trace and appends to it
    context[ContextKeys.AGENT_TRACE] = [None] * done
    updates = handlers.execute_tool(context) if handlers is not None else {}
    updates.update(checker(_applied(context, updates)))
    if ContextKeys.CURRENT_STEP_INDEX in updates and not updates.get(
        ContextKeys.ALL_STEPS_COMPLETE
    ):
        updates.update(track_step(_applied(context, updates)))
    updates[ContextKeys.AGENT_TRACE] = updates.get(ContextKeys.AGENT_TRACE, [])[done:]
    updates[ContextKeys.ITERATION_COUNT] = (
        context.get(ContextKeys.ITERATION_COUNT, 0) + 2
    )
    return {PLAN_RUN: updates}
