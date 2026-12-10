"""The step bookkeeping of Plan-and-Execute: the bodies of its two private primitives.

Interface contract (``patterns/plan_execute.json`` applies both through ``pattern_primitives``):

- ``describe_step(context) -> {"plan_run": updates}`` (state ``describe_step``, after a plan or a
  replan): bounds the plan and describes the current step.
- ``check_step(context, runner, checker) -> {"plan_run": updates}`` (state ``check_result``): runs
  the tool the step selected (``runner.execute_tool``; ``runner`` is the run's own ``StepTools``,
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

from fsm_llm.agents.base.loop import forced_stop_skip
from fsm_llm.agents.base.recording import call_label, record_tool_step, with_feedback
from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    LogMessages,
    StopReason,
    ToolRunStatus,
)
from fsm_llm.agents.tools import (
    flagged_tool_names,
    normalize_tool_input,
    tool_call_from_context,
)
from fsm_llm.core.definitions import AgentError
from fsm_llm.logging import logger
from fsm_llm.tools import ToolCall, ToolRegistry, redact_secret_entries

__all__ = [
    "PLAN_RUN",
    "REPLANS",
    "TRACE_LENGTH",
    "StepTools",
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


class StepTools:
    """Runs the tool one plan step selected; one per run (it holds the stall count).

    Interface contract (caller: ``check_step``): ``execute_tool(context) -> updates`` reads
    ``tool_name``, ``tool_input``, ``should_terminate``, the forced-stop keys and the trace; a ``None``
    entry removes the key. It never raises for a tool. It has NO approval path: ``check_step`` refuses a
    ``requires_approval`` tool before it is called.
    """

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry
        self._consecutive_no_tool = 0

    def execute_tool(self, context: dict[str, Any]) -> dict[str, Any]:
        forced = forced_stop_skip(context)
        if forced is not None:
            return forced
        tool_name = context.get(ContextKeys.TOOL_NAME)
        # DECISION plan-2026-09-24T045559-3e4eb3e5/D-012
        # An unknown name is a no-tool turn. Do NOT send it down the real-tool
        # path: its [TOOL FAILED] observation would satisfy the conclude guard.
        unknown = bool(tool_name) and tool_name != ContextKeys.NO_TOOL
        unknown = unknown and str(tool_name) not in self.registry
        if not tool_name or tool_name == ContextKeys.NO_TOOL or unknown:
            return self._no_tool(context, tool_name if unknown else None)

        # The input is recovered ONCE and the log, the trace and the run use this call.
        tool_input = tool_call_from_context(context, self.registry).parameters
        self._consecutive_no_tool = 0
        if tool_input != normalize_tool_input(context.get(ContextKeys.TOOL_INPUT)):
            logger.info(f"Recovered empty tool_input for '{tool_name}' from the task")

        # plan-2026-09-29T103145-06a5ec0a/D-016: the tool gets `tool_input`;
        # the log, observation, action and trace get this redacted copy.
        shown_input = redact_secret_entries(tool_input)
        logger.info(LogMessages.TOOL_SELECTED.format(name=tool_name, input=shown_input))
        reasoning = context.get(ContextKeys.REASONING, "")
        result = self.registry.execute(
            ToolCall(tool_name=tool_name, parameters=tool_input, reasoning=reasoning)
        )
        if result.success:
            logger.info(LogMessages.TOOL_EXECUTED.format(name=tool_name))
        else:
            logger.warning(
                LogMessages.TOOL_FAILED.format(name=tool_name, error=result.error)
            )
        # a failure (or a timeout, outcome unknown) is prefixed so the model can tell
        observation = result.observation
        recorded = record_tool_step(
            context,
            tool_name=tool_name,
            shown_input=shown_input,
            observation=observation,
            status=result.status,
            thought=reasoning,
            action=call_label(tool_name, tool_input),
        )
        # DECISION plan-2026-10-01T093600-944e2692/D-043: the status is
        # `ToolResult.status` (`unknown` for a timed-out call). Do NOT write
        # "failed" for a timeout: the checker reads this key, and "failed"
        # reads as safe to run again.
        return {
            ContextKeys.TOOL_NAME: None,
            ContextKeys.TOOL_INPUT: None,
            ContextKeys.TOOL_RESULT: observation,
            ContextKeys.TOOL_STATUS: result.status,
            ContextKeys.TOOL_ERROR: result.error,
            **recorded,
            ContextKeys.SHOULD_TERMINATE: None,
        }

    def _no_tool(self, context: dict[str, Any], unknown: Any) -> dict[str, Any]:
        """The updates of a step that selected no tool, or the unknown tool *unknown*."""
        # Clear the selection as the real-tool path does: core re-extracts a
        # key only while it is unset, so a kept name blocks every later tool.
        clear = {ContextKeys.TOOL_NAME: None, ContextKeys.TOOL_INPUT: None}
        miss = f"Unknown tool '{unknown}'. " if unknown else ""
        names = ", ".join(t.name for t in self.registry.list_tools())
        # Block premature termination: a step must use a tool
        if context.get(ContextKeys.SHOULD_TERMINATE):
            return with_feedback(
                f"{miss}You must use at least one tool before concluding. "
                f"Available: {names}",
                {
                    ContextKeys.TOOL_STATUS: ToolRunStatus.REJECTED,
                    **clear,
                    ContextKeys.SHOULD_TERMINATE: False,
                },
            )
        self._consecutive_no_tool += 1
        # Stall detection: force terminate after 3 consecutive no-tool cycles
        if self._consecutive_no_tool >= 3:
            logger.warning(
                f"Stall detected: {self._consecutive_no_tool} consecutive "
                f"iterations with no tool selected, forcing termination"
            )
            return {
                ContextKeys.TOOL_RESULT: (
                    "No tool was called for 3 consecutive iterations. "
                    "Terminating \u2014 provide your best answer now."
                ),
                ContextKeys.TOOL_STATUS: ToolRunStatus.SKIPPED,
                ContextKeys.SHOULD_TERMINATE: True,
                # DECISION plan_2026-05-30_5598b755/D-004 [STALE]
                # The act->conclude / think->conclude guards require
                # observation_count>0 OR max_iterations_reached. A stalled
                # tool-free run has no observations, so flag the forced
                # termination here too, otherwise the guard would block
                # conclude and the loop would run to the hard budget ceiling.
                ContextKeys.MAX_ITERATIONS_REACHED: True,
                ContextKeys.FORCED_STOP_REASON: StopReason.STALLED.value,
            }
        return with_feedback(
            f"{miss}WARNING: No tool was called but the task is not complete. "
            f"You must select a tool from: {names}. "
            "Do not answer from memory \u2014 use a tool to gather information.",
            {
                ContextKeys.TOOL_STATUS: ToolRunStatus.SKIPPED,
                **clear,
                ContextKeys.SHOULD_TERMINATE: None,
            },
        )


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
# The tool of a step runs inside this private primitive, through `StepTools` (unknown tool, stall
# count, input recovery, redaction, observation, timeout).
# Do NOT move it to a `call` state per tool (declared parameters only, and a result over the record
# limit is lost), do NOT hand it `ShownResults`, and do NOT drop the flagged-tool refusal: it has no
# approval path. The `StepTools` instance is per run: it holds the stall count. See decisions.md D-006.
def check_step(
    context: dict[str, Any], runner: StepTools | None, checker: _Body
) -> dict[str, Any]:
    """The primitive of ``check_result`` (see the module docstring)."""
    if runner is not None and (flagged := flagged_tool_names(runner.registry)):
        raise AgentError(
            f"the plan executor has no human-in-the-loop approval, but tools "
            f"{flagged} have requires_approval=True"
        )
    done = context.pop(TRACE_LENGTH, 0)
    context[ContextKeys.REPLAN_COUNT] = context.pop(REPLANS, 0)
    # the executor numbers a step by the length of the trace and appends to it
    context[ContextKeys.AGENT_TRACE] = [None] * done
    updates = runner.execute_tool(context) if runner is not None else {}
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


# Moved here with the class that carried it (plan f2de25c6 step 7.1, D-038): the rule binds the file, not a class.
# DECISION plan-2026-09-19T175721-21cd7f8e/D-046
# The file's seed `plan_steps: []` is the ONLY exit of the `plan` state (its one edge is
# `has_context: plan_steps`, key EXISTENCE): with it a model that cannot plan ends the run as
# success=False, without it the run loops on `plan` until BudgetExhaustedError. Do NOT remove it
# from patterns/plan_execute.json. It is still asked for (an empty container reads as unset for
# agent FSMs). See decisions.md D-046.
# DECISION plan-2026-09-24T091842-c1d5bfbc/D-024
# The file runs the step's tool AFTER the execute_step turn, in `check_result`: the tool selection
# is extracted during that turn. Do NOT call it on the way into execute_step (step 1 never ran a
# tool, step k ran step k-1's input).
# DECISION plan-2026-11-05T134105-5ed71cf2/D-011
# The run has NO iteration limiter: it counted every transition (2k+1 for a k-step plan),
# set a flag no edge reads and only made `forced_stop_skip` skip later tools. The bound is core's
# step ceiling. Do NOT add one without an edge that reads its flag.
