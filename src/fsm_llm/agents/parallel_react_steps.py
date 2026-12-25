"""The private step of ``patterns/parallel_react.json``: record a batch of tool results.

The engine runs the tools of a batch in a ``parallel`` state; this module only turns
its entries into the observations and the trace the loop reads.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.agents.constants import ContextKeys, ToolRunStatus
from fsm_llm.agents.recording import call_label, call_observation, record_tool_step
from fsm_llm.tools import redact_secret_entries

__all__ = ["BATCH_STEPS", "record_batch"]

#: The key the trace steps of one batch are returned under.
BATCH_STEPS = "batch_steps"


#: Said before the result of a call the engine cut to fit the batch (its entry says ``truncated``).
_CUT_NOTE = "[this result was cut: it was over its share of what a batch may return]"


def _shown(name: str, entry: Any) -> tuple[str, str]:
    """The observation text and the ``ToolRunStatus`` of one branch entry."""
    text, status = call_observation(name, entry)
    if isinstance(entry, dict) and entry.get("truncated") is True:
        text = f"{_CUT_NOTE} {text}"  # the engine cut it: say so, then show the head
    return text, status


def record_batch(context: dict[str, Any]) -> dict[str, Any]:
    """Write down a batch: its observations, trace steps and status. Never raises.

    ``tool_status`` is ``unknown`` when one call timed out, else ``success`` when any
    call succeeded, else ``failed``. A call whose entry is missing is not recorded. The
    text of a failed call names its reason code and never the tool's own error.
    """
    calls = context.get("batch")
    entries = context.get("batch_results")
    calls = calls if isinstance(calls, list) else []
    entries = entries if isinstance(entries, list) else []
    observations = list(context.get(ContextKeys.OBSERVATIONS) or [])
    trace = list(context.get("trace") or [])
    before = len(trace)
    statuses: set[str] = set()
    for call, entry in zip(calls, entries, strict=False):
        name = str(call.get("tool_name")) if isinstance(call, dict) else ""
        params = call.get("tool_input") if isinstance(call, dict) else None
        text, status = _shown(name, entry)
        statuses.add(status)
        observations = record_tool_step(
            {ContextKeys.OBSERVATIONS: observations, ContextKeys.AGENT_TRACE: trace},
            tool_name=name,
            shown_input=redact_secret_entries(
                params if isinstance(params, dict) else {}
            ),
            observation=text,
            status=status,
            thought="",
            action=call_label(name, params),
        )[ContextKeys.OBSERVATIONS]
    if ToolRunStatus.UNKNOWN in statuses:
        batch = ToolRunStatus.UNKNOWN
    elif ToolRunStatus.SUCCESS in statuses:
        batch = ToolRunStatus.SUCCESS
    else:
        batch = ToolRunStatus.FAILED
    return {
        ContextKeys.OBSERVATIONS: observations,
        BATCH_STEPS: trace[before:],
        ContextKeys.OBSERVATION_COUNT: len(observations),
        ContextKeys.TOOL_STATUS: batch,
    }
