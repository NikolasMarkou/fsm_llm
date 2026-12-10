"""How a tool step is written down: ``record_tool_step`` (with ``next_step_number``), the feedback
delta ``with_feedback``, the one way a call is shown (``call_label``) and ``artifact_text``. Used by the
step executor of Plan-and-Execute, ParallelReact's batch, the turns of ``native_fc`` and the answer
extraction of the outcome rule (``agents.outcome``). A pure move of ``agents/base/recording.py`` (plan f2de25c6 step 7.2
D-015)."""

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
    """One ``agent_trace`` entry: ``iteration``, ``thought``, ``action``, ``observation`` and the UTC ``timestamp``
    (ISO 8601, ``Z`` suffix) the entry has always carried (the dump of the removed step model;
    ``final_context["agent_trace"]`` is public context). The one builder of the entry: ``record_tool_step`` and the
    turns of ``native_fc`` add their own keys to it. Never raises."""
    return {
        "iteration": iteration,
        "thought": thought,
        "action": action,
        "observation": observation,
        "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }


def call_label(tool_name: Any, tool_input: Any) -> str:
    """How one tool call is shown: ``<tool>(<redacted parameters>)``.

    The parameters are the :func:`redact_secret_entries` copy of the
    :func:`normalize_tool_input` form (secret-looking keys at any depth, in
    nested mappings and in lists, show ``<redacted>``): the trace ``action`` of
    an executed call. Never raises.
    """
    return f"{tool_name}({redact_secret_entries(normalize_tool_input(tool_input))})"


def next_step_number(trace: list[Any]) -> int:
    """Step number for the next tool observation: one past the trace length.

    Shared by every writer of a tool step. ``agent_trace`` is never pruned, so the
    number keeps rising after ``observations`` is capped at
    ``MAX_OBSERVATIONS`` (LOOP-16: counting observations repeated numbers).
    Never raises.
    """
    return len(trace) + 1


def with_feedback(message: str, delta: dict[str, Any]) -> dict[str, Any]:
    """An executor delta whose message also reaches the next think turn.

    The message is stored as ``tool_result`` and as ``agent_feedback``: ``tool_result`` is
    transient (the compactor deletes it at the next turn's PRE_PROCESSING, before think
    extracts), ``agent_feedback`` stays until it has been read. A key of *delta* wins.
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

    The one writer of Plan-and-Execute's step executor and ParallelReact's batch.

    Args:
        context: Read for ``observations`` and ``agent_trace`` (a missing or non-list value
            is empty); the new trace step is appended to that list in place. For a batch,
            pass ``{**context, **previous_delta}``.
        shown_input: The REDACTED input, kept in the entry and as the trace step's
            ``tool_input``, which ``OutcomeMixin._build_trace`` turns back into
            ``ToolCall.parameters``.
        observation: The model-facing text.
        status: A ``ToolRunStatus``.

    Returns:
        ``observations`` (the new entry cut to ``Defaults.MAX_OBSERVATION_LENGTH``, the
        list pruned to the last ``Defaults.MAX_OBSERVATIONS``), ``observation_count`` and
        ``agent_trace``. Never raises.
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

    ``None`` and every falsy value that is not a ``str`` (``False``, ``0``, ``{}``, ``[]``)
    give ``""``; a ``str`` is returned as is; a non-empty ``dict`` or ``list`` (an ``any``
    artifact the model returned as native JSON) gives indented JSON, so ``RunResult.answer``
    stays a string that ``output_schema`` validation can parse; anything else gives
    ``str(value)``. Unserialisable leaves go through ``str``.

    Answer extraction, the success rule and ``evaluation_fn`` rely on ``""`` meaning that
    nothing was produced: an artifact the model filled with ``[]``, ``{}`` or ``false`` must
    not count as an answer.
    """
    if value is None or (not isinstance(value, str) and not value):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)
    return str(value)
