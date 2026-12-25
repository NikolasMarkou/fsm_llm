"""The step bookkeeping of Plan-and-Execute: the bodies of its three private primitives.

None runs a tool: the ``run_tool`` state of the graph does. Two of them return ``{"plan_run": updates}``: context updates as a delta (``None``
removes the key), where ``agent_trace`` holds only the NEW entries.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    LogMessages,
    StopReason,
    ToolRunStatus,
)
from fsm_llm.agents.outcome import forced_stop_skip
from fsm_llm.agents.recording import call_label, call_observation, record_tool_step
from fsm_llm.agents.tools import fitted_input
from fsm_llm.core.codes import Reason
from fsm_llm.logging import logger
from fsm_llm.tools import ToolRegistry, redact_secret_entries

__all__ = [
    "PLAN_RUN",
    "REPLANS",
    "TRACE_LENGTH",
    "StepTools",
    "bounded_plan",
    "check_step",
    "describe_step",
    "make_result_checker",
    "pick_tool",
    "track_step",
]

#: The one context key the two primitives write; the ``recorded`` state spreads and drops it.
PLAN_RUN = "plan_run"
#: The two inputs of ``check_step`` that are no context key of their own.
TRACE_LENGTH = "trace_length"
REPLANS = "replans"

#: What ``StepTools.record`` writes for the checker of the same step only.
_STEP_ONLY = (
    ContextKeys.TOOL_RESULT,
    ContextKeys.TOOL_STATUS,
)

_Body = Callable[[dict[str, Any]], dict[str, Any]]


def bounded_plan(value: Any) -> list[Any]:
    """``plan_steps`` as a list of at most ``Defaults.MAX_PLAN_STEPS`` steps.

    A non-blank string is ONE step, never a sequence of characters.
    """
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


def _refused(context: Mapping[str, Any]) -> bool:
    """Whether the tool of this step was not run because an approval was not given."""
    record = context.get(ContextKeys.ACT_RESULT)
    return (
        context.get(ContextKeys.PLAN_PENDING) is True
        and isinstance(record, Mapping)
        and record.get("reason")
        in (Reason.APPROVAL_DENIED.value, Reason.APPROVAL_REQUIRED.value)
    )


def make_result_checker(max_replans: int, *, toolless: bool = False) -> _Body:
    """A body that records the step and decides ``step_failed`` from the tool status.

    With *toolless* a step that recorded a non-empty result counts as a success.
    """

    def check_result(context: dict[str, Any]) -> dict[str, Any]:
        plan_steps = bounded_plan(context.get(ContextKeys.PLAN_STEPS, []))
        current_index = context.get(ContextKeys.CURRENT_STEP_INDEX, 0)
        step_results = list(context.get(ContextKeys.STEP_RESULTS) or [])

        # The per-entry `success` flag is tied to a REAL tool execution of this step: a narrated step (zero tool calls) must not count as execution evidence.
        status = context.get(ContextKeys.TOOL_STATUS)
        tool_ran = status in ToolRunStatus.RAN
        step_failed = status == ToolRunStatus.FAILED
        # A tool step records the tool observation, not the pre-tool note.
        observation = context.get(ContextKeys.TOOL_RESULT) if tool_ran else None
        step_result = observation or context.get(ContextKeys.STEP_RESULT)
        # In a run with NO tool a step with a recorded result IS the execution: keep the tool rule for a run that has tools and never count a step with no result.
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
        # A timed-out step (outcome unknown) ends the plan and goes to synthesis: never treat it as failed (a replan repeats the side effect) or as done.
        # The plan was cut short, so record NO_RESULT (success=False): never leave it unrecorded, and never record MAX_ITERATIONS or STALLED (no budget ran out).
        # So does a refused one: a replan would ask the human the same thing again.
        if status == ToolRunStatus.UNKNOWN or _refused(context):
            updates[ContextKeys.STEP_FAILED] = False
            logger.warning(
                f"Step {current_index + 1} was refused or timed out with an unknown "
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
                # The replan cap cuts the plan short too: record NO_RESULT, or an earlier successful step reads as evidence and the run ships success=True.
                updates[ContextKeys.FORCED_STOP_REASON] = StopReason.NO_RESULT.value
        else:
            next_index = current_index + 1
            updates[ContextKeys.CURRENT_STEP_INDEX] = next_index
            if next_index >= len(plan_steps):
                updates[ContextKeys.ALL_STEPS_COMPLETE] = True
        return updates

    return check_result


def pick_tool(context: dict[str, Any], tools: ToolRegistry) -> dict[str, Any]:
    """The call the current step selected, for the state that applies it.

    ``plan_pending`` is false for a step with no tool to run: none selected, an unknown
    name (kept, so ``check_step`` can say so) or a run that is past its forced stop.
    """
    name = str(context.get(ContextKeys.TOOL_NAME) or "")
    task, raw = context.get(ContextKeys.TASK), context.get(ContextKeys.TOOL_INPUT)
    stopped = context.get(ContextKeys.MAX_ITERATIONS_REACHED) is True
    pending = not stopped and name in tools
    return {
        ContextKeys.TOOL_INPUT: fitted_input(tools, name, raw, task) if pending else {},
        ContextKeys.PLAN_PENDING: pending,
    }


class StepTools:
    """Writes down what one plan step did; one per run (it holds the stall count)."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry
        self._consecutive_no_tool = 0

    def record(self, context: dict[str, Any]) -> dict[str, Any]:
        """The updates of the step: the tool the graph just ran for it, or no tool."""
        forced = forced_stop_skip(context)
        if forced is not None:
            return forced
        tool_name = context.get(ContextKeys.TOOL_NAME)
        if context.get(ContextKeys.PLAN_PENDING) is not True:
            # An unknown tool name is a no-tool turn: never record it as a failed call, whose [TOOL FAILED] observation would satisfy the conclude guard.
            unknown = bool(tool_name) and tool_name != ContextKeys.NO_TOOL
            # A step the model answered itself is a step done: the prompt offers "none", so never count it as a stall.
            answered = not unknown and bool(context.get(ContextKeys.STEP_RESULT))
            return self._no_tool(tool_name if unknown else None, answered=answered)

        self._consecutive_no_tool = 0
        # The tool got `tool_input`; the observation, the action and the trace get this redacted copy.
        tool_input = context.get(ContextKeys.TOOL_INPUT)
        shown_input = redact_secret_entries(tool_input)
        # a failure (or a timeout, outcome unknown) is prefixed so the model can tell
        observation, status = call_observation(
            str(tool_name), context.get(ContextKeys.ACT_RESULT)
        )
        recorded = record_tool_step(
            context,
            tool_name=str(tool_name),
            shown_input=shown_input,
            observation=observation,
            status=status,
            thought=context.get(ContextKeys.REASONING, ""),
            action=call_label(tool_name, tool_input),
        )
        # The status is `unknown` for a timed-out call: never write "failed" for a timeout, which the checker reads as safe to run again.
        return {
            ContextKeys.TOOL_NAME: None,
            ContextKeys.TOOL_INPUT: None,
            ContextKeys.TOOL_RESULT: observation,
            ContextKeys.TOOL_STATUS: status,
            **recorded,
            ContextKeys.SHOULD_TERMINATE: None,
        }

    def _no_tool(self, unknown: Any, *, answered: bool) -> dict[str, Any]:
        """The updates of a step that selected no tool, or the unknown tool *unknown*."""
        miss = f"Unknown tool '{unknown}'. " if unknown else ""
        names = ", ".join(t.name for t in self.registry.list_tools())
        self._consecutive_no_tool = 0 if answered else self._consecutive_no_tool + 1
        # Stall detection: force terminate after 3 consecutive steps with no tool and no answer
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
                # A stalled tool-free run has no observations, so flag the forced termination here: otherwise the conclude guard blocks and the loop runs to the budget ceiling.
                ContextKeys.MAX_ITERATIONS_REACHED: True,
                ContextKeys.FORCED_STOP_REASON: StopReason.STALLED.value,
            }
        # Clear the selection as the real-tool path does: core re-extracts a
        # key only while it is unset, so a kept name blocks every later tool.
        return {
            ContextKeys.AGENT_FEEDBACK: (
                f"{miss}WARNING: No tool was called but the task is not complete. "
                f"You must select a tool from: {names}. "
                "Do not answer from memory \u2014 use a tool to gather information."
            ),
            ContextKeys.TOOL_STATUS: ToolRunStatus.SKIPPED,
            ContextKeys.TOOL_NAME: None,
            ContextKeys.TOOL_INPUT: None,
            ContextKeys.SHOULD_TERMINATE: None,
        }


def _applied(context: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """*context* as the next reader sees it: *updates* applied, ``None`` entries gone."""
    return {k: v for k, v in {**context, **updates}.items() if v is not None}


def describe_step(context: dict[str, Any]) -> dict[str, Any]:
    """The primitive after a plan or a replan: bound the plan, describe the step."""
    updates = track_step(context)
    updates[ContextKeys.ITERATION_COUNT] = (
        context.get(ContextKeys.ITERATION_COUNT, 0) + 1
    )
    return {PLAN_RUN: updates}


# step_failed is decided HERE from the status of the step's tool run, never extracted by the model; the max_replans check lives here too, so a failure past the cap goes to synthesize.
# The step's tool runs in the `run_tool` state, never here: a call the graph does not apply is one no approver, no role and no log line sees.
def check_step(
    context: dict[str, Any], runner: StepTools | None, checker: _Body
) -> dict[str, Any]:
    """The primitive of ``check_result``: judge and record the step.

    *runner* is ``None`` for a run with no tool. Never raises for a tool.
    """
    done = context.pop(TRACE_LENGTH, 0)
    context[ContextKeys.REPLAN_COUNT] = context.pop(REPLANS, 0)
    # the executor numbers a step by the length of the trace and appends to it
    context[ContextKeys.AGENT_TRACE] = [None] * done
    updates = runner.record(context) if runner is not None else {}
    updates.update(checker(_applied(context, updates)))
    if ContextKeys.CURRENT_STEP_INDEX in updates and not updates.get(
        ContextKeys.ALL_STEPS_COMPLETE
    ):
        updates.update(track_step(_applied(context, updates)))
    updates[ContextKeys.AGENT_TRACE] = updates.get(ContextKeys.AGENT_TRACE, [])[done:]
    updates[ContextKeys.ITERATION_COUNT] = (
        context.get(ContextKeys.ITERATION_COUNT, 0) + 2
    )
    # The tool's result, status and error are read by the checker above and never leave this step: a later step must not meet a stale one.
    for key in _STEP_ONLY:
        updates.pop(key, None)
    return {PLAN_RUN: updates}


# The seed `plan_steps: []` of patterns/plan_execute.json is the ONLY exit of the `plan` state for a model that cannot plan: never remove it.
# `pick_tool` stands between the turn that selects the tool and the state that applies it: the input is fitted once, before an approver is asked about the call.
# The run has NO iteration limiter (the bound is core's step ceiling): never add one without an edge that reads its flag.
