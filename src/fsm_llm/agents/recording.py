"""How a tool step is written down: trace entry, observation and call label."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from fsm_llm.agents.constants import (
    OBSERVATION_ENTRY,
    ContextKeys,
    Defaults,
    ToolObservationPrefix,
    ToolRunStatus,
)
from fsm_llm.agents.tools import normalize_tool_input
from fsm_llm.core.codes import Reason, Status
from fsm_llm.logging import logger
from fsm_llm.tools import redact_secret_entries, smart_truncate


def trace_entry(
    iteration: int, *, thought: str = "", action: str = "", observation: str = ""
) -> dict[str, Any]:
    """One ``agent_trace`` entry, with a UTC ``timestamp``: the one builder of it."""
    return {
        "iteration": iteration,
        "thought": thought,
        "action": action,
        "observation": observation,
        "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }


#: What is said of a tool call that did not succeed, by its reason; any other reason is named.
_WHY = {
    Reason.TOOL_TIMEOUT.value: "stopped waiting; its outcome is unknown: "
    "it may still be running, so do not assume it did not run",
    Reason.APPROVAL_DENIED.value: "was refused by the human approver and was not "
    "performed",
    Reason.APPROVAL_REQUIRED.value: "needs an approval nobody gave and was not performed",
    Reason.INPUTS_MISSING.value: "did not run: its arguments do not fit its parameters",
    Reason.UNKNOWN_TARGET.value: "does not exist",
}


def call_outcome(tool_name: str, record: Any) -> tuple[str, str]:
    """``(text, ToolRunStatus)`` of one tool call, from its record or its branch entry.

    The text of a call that did not succeed says its reason, never the tool's own
    error: the engine writes that text nowhere.
    """
    if not isinstance(record, dict):  # its state broke off: nobody knows how far it got
        text = f"Error: Tool {tool_name!r} gave no result; its outcome is unknown"
        return text, ToolRunStatus.UNKNOWN
    if record.get("status") == Status.OK.value:
        text = smart_truncate(str(record.get("value")), Defaults.MAX_OBSERVATION_LENGTH)
        return text, ToolRunStatus.SUCCESS
    reason = record.get("reason")
    timed_out = reason == Reason.TOOL_TIMEOUT.value
    return (
        f"Error: Tool {tool_name!r} {_WHY.get(str(reason), f'failed ({reason})')}",
        ToolRunStatus.UNKNOWN if timed_out else ToolRunStatus.FAILED,
    )


def call_observation(tool_name: str, record: Any) -> tuple[str, str]:
    """``call_outcome`` as the model is shown it: a call that did not succeed is prefixed."""
    text, status = call_outcome(tool_name, record)
    if status == ToolRunStatus.SUCCESS:
        return text, status
    unknown = status == ToolRunStatus.UNKNOWN
    prefix = ToolObservationPrefix.OUTCOME_UNKNOWN if unknown else None
    return f"{prefix or ToolObservationPrefix.FAILED} {text}", status


def call_label(tool_name: Any, tool_input: Any) -> str:
    """How one tool call is shown: ``<tool>(<redacted parameters>)``."""
    return f"{tool_name}({redact_secret_entries(normalize_tool_input(tool_input))})"


def next_step_number(trace: list[Any]) -> int:
    """The step number of the next tool observation: one past the trace length.

    Never count ``observations`` instead: that list is capped and would repeat numbers.
    """
    return len(trace) + 1


def record_tool_step(
    context: dict[str, Any],
    *,
    tool_name: str,
    shown_input: Any,
    observation: str,
    status: str,
    thought: str,
    action: str,
) -> dict[str, Any]:
    """Record one tool step; return the delta that carries it.

    The new trace step is appended to the ``agent_trace`` list of *context* in place;
    for a batch pass ``{**context, **previous_delta}``. *shown_input* is the REDACTED
    input. The delta holds ``observations`` (cut and pruned to their limits),
    ``observation_count`` and ``agent_trace``.
    """
    observations = context.get(ContextKeys.OBSERVATIONS)
    trace = context.get(ContextKeys.AGENT_TRACE)
    observations = observations if isinstance(observations, list) else []
    trace = trace if isinstance(trace, list) else []
    step_num = next_step_number(trace)
    entry = OBSERVATION_ENTRY.format(
        step=step_num, tool=tool_name, input=shown_input, result=observation
    )
    observations.append(smart_truncate(entry, Defaults.MAX_OBSERVATION_LENGTH))
    if len(observations) > Defaults.MAX_OBSERVATIONS:
        logger.debug(f"Pruning observations to the last {Defaults.MAX_OBSERVATIONS}")
        observations = observations[-Defaults.MAX_OBSERVATIONS :]
    step = trace_entry(
        step_num, thought=thought, action=action, observation=observation
    )
    trace.append({**step, "tool_input": shown_input, ContextKeys.TOOL_STATUS: status})
    return {
        ContextKeys.OBSERVATIONS: observations,
        ContextKeys.OBSERVATION_COUNT: len(observations),
        ContextKeys.AGENT_TRACE: trace,
    }


def artifact_text(value: Any) -> str:
    """The text form of a generated artifact read from context.

    A non-empty ``dict`` or ``list`` gives indented JSON. Every falsy value that is not
    a ``str`` gives ``""``: answer extraction relies on ``""``
    meaning that nothing was produced, so ``[]``, ``{}`` or ``false`` must not count as
    an answer.
    """
    if value is None or (not isinstance(value, str) and not value):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)
    return str(value)
