"""How a tool step is written down: trace entry, observation and call label."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from fsm_llm.agents.constants import OBSERVATION_ENTRY, ContextKeys, Defaults
from fsm_llm.agents.tools import normalize_tool_input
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


def call_label(tool_name: Any, tool_input: Any) -> str:
    """How one tool call is shown: ``<tool>(<redacted parameters>)``."""
    return f"{tool_name}({redact_secret_entries(normalize_tool_input(tool_input))})"


def next_step_number(trace: list[Any]) -> int:
    """The step number of the next tool observation: one past the trace length.

    Never count ``observations`` instead: that list is capped and would repeat numbers.
    """
    return len(trace) + 1


def with_feedback(message: str, delta: dict[str, Any]) -> dict[str, Any]:
    """An executor delta whose message also reaches the next think turn.

    The message is stored as ``tool_result`` (transient) and as ``agent_feedback``,
    which stays until it has been read. A key of *delta* wins.
    """
    return {
        ContextKeys.TOOL_RESULT: message,
        ContextKeys.AGENT_FEEDBACK: message,
        **delta,
    }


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
    a ``str`` gives ``""``: answer extraction and the success rule rely on ``""``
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
