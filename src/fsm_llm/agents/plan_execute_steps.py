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

from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    LogMessages,
    StopReason,
    ToolRunStatus,
)
from fsm_llm.agents.outcome import forced_stop_skip
from fsm_llm.agents.recording import call_label, record_tool_step, with_feedback
from fsm_llm.agents.tools import (
    normalize_tool_input,
    refuse_flagged_tools,
    tool_call_from_context,
)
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
                # The replan cap cuts the plan short too: record NO_RESULT, or an earlier successful step reads as evidence and the run ships success=True.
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
        # An unknown tool name is a no-tool turn: never send it down the real-tool path, where its [TOOL FAILED] observation would satisfy the conclude guard.
        unknown = bool(tool_name) and tool_name != ContextKeys.NO_TOOL
        unknown = unknown and str(tool_name) not in self.registry
        if not tool_name or tool_name == ContextKeys.NO_TOOL or unknown:
            return self._no_tool(context, tool_name if unknown else None)

        # The input is recovered ONCE and the log, the trace and the run use this call.
        tool_input = tool_call_from_context(context, self.registry).parameters
        self._consecutive_no_tool = 0
        if tool_input != normalize_tool_input(context.get(ContextKeys.TOOL_INPUT)):
            logger.info(f"Recovered empty tool_input for '{tool_name}' from the task")

        # The tool gets `tool_input`; the log, observation, action and trace get this redacted copy.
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
        # The status is `ToolResult.status` (`unknown` for a timed-out call): never write "failed" for a timeout, which the checker reads as safe to run again.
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
                # A stalled tool-free run has no observations, so flag the forced termination here: otherwise the conclude guard blocks and the loop runs to the budget ceiling.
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


# step_failed is decided HERE from the status of the step's tool run, never extracted by the model; the max_replans check lives here too, so a failure past the cap goes to synthesize.
# The step's tool runs inside this private primitive through a per-run `StepTools`: never a `call` state per tool, never `ShownResults`, and keep the flagged-tool refusal (no approval path).
def check_step(
    context: dict[str, Any], runner: StepTools | None, checker: _Body
) -> dict[str, Any]:
    """The primitive of ``check_result`` (see the module docstring)."""
    if runner is not None:
        refuse_flagged_tools(runner.registry, "the plan executor")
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


# The seed `plan_steps: []` of patterns/plan_execute.json is the ONLY exit of the `plan` state for a model that cannot plan: never remove it.
# The file runs the step's tool AFTER the execute_step turn, in `check_result`, because the tool selection is extracted during that turn: never on the way in.
# The run has NO iteration limiter (the bound is core's step ceiling): never add one without an edge that reads its flag.
