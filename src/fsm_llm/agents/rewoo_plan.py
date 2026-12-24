"""The plan executor of the REWOO pattern: the body of ``rewoo_execute``.

It makes no model call and has no approval path. A plan cut off at ``max_tokens``
never gets here (the graph takes ``plan_cut``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from fsm_llm.agents.constants import ContextKeys, Defaults, LogMessages
from fsm_llm.agents.tools import refuse_flagged_tools
from fsm_llm.logging import logger
from fsm_llm.tools import ToolCall, ToolRegistry, redact_secret_entries

__all__ = ["evidence_id", "execute_plans", "substitute_evidence_refs"]

# A plan id the model wrote as 1, "1", "E1" or "#E1" (any case).
_PLAN_ID = re.compile(r"#?E?(\d+)", re.IGNORECASE)


def evidence_id(raw: Any, position: int) -> str:
    """The ``E<n>`` evidence key of a plan step. Never raises.

    *raw* may be ``1``, ``"1"``, ``"E1"`` or ``"#E1"``; anything else gives the step's
    1-based *position*.
    """
    if isinstance(raw, int) and not isinstance(raw, bool):
        return f"E{raw}"
    if isinstance(raw, float) and raw.is_integer():
        return f"E{int(raw)}"
    if isinstance(raw, str):
        match = _PLAN_ID.fullmatch(raw.strip())
        if match:
            return f"E{int(match.group(1))}"
    if raw is not None:
        logger.warning(f"REWOO plan_id {raw!r} is not a step number; using E{position}")
    return f"E{position}"


def substitute_evidence_refs(value: Any, evidence: dict[str, str]) -> Any:
    """Replace ``#E<n>`` references in a string, dict or list with evidence values.

    An unknown reference becomes ``[unavailable]``.
    """
    if isinstance(value, str):

        def replace_ref(match: re.Match[str]) -> str:
            ref_key = match.group(1)
            if ref_key not in evidence:
                logger.warning(
                    f"Evidence reference #{ref_key} not found in evidence store"
                )
            return evidence.get(ref_key, "[unavailable]")

        return re.sub(r"#(E\d+)", replace_ref, value)
    if isinstance(value, dict):
        return {k: substitute_evidence_refs(v, evidence) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute_evidence_refs(item, evidence) for item in value]
    return value


# A plan cut off at max_tokens runs no tool (`patterns/rewoo.json` routes it to `plan_cut`): never drop that edge or execute a salvaged prefix.
def execute_plans(
    context: dict[str, Any],
    tools: ToolRegistry,
    *,
    stopped: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    """Run the ``plan_blueprint`` steps in order with ``tools.execute``.

    At most ``Defaults.MAX_PLAN_STEPS`` steps run, and none once *stopped* is true.

    Returns ``evidence``, ``evidence_status`` and ``rewoo_trace``, always all three.
    Never raises for a tool: a failed call stores its error text. ``AgentError`` when
    the registry holds a ``requires_approval`` tool.
    """
    plan_blueprint = context.get(ContextKeys.PLAN_BLUEPRINT, [])
    if not isinstance(plan_blueprint, list):
        logger.warning("plan_blueprint is not a list, skipping execution")
        plan_blueprint = []
    if len(plan_blueprint) > Defaults.MAX_PLAN_STEPS:
        logger.warning(
            f"Plan of {len(plan_blueprint)} steps capped at "
            f"{Defaults.MAX_PLAN_STEPS} steps"
        )
        plan_blueprint = plan_blueprint[: Defaults.MAX_PLAN_STEPS]

    evidence: dict[str, str] = {}
    status: list[dict[str, Any]] = []
    trace_entries: list[dict[str, Any]] = []

    for step in plan_blueprint:
        if not isinstance(step, dict):
            continue
        if stopped():
            logger.warning("The run was stopped: the rest of the plan does not run")
            break
        # no approval path here: a flagged tool, also one registered since the run began
        refuse_flagged_tools(tools, "the plan executor")

        plan_id = evidence_id(step.get("plan_id"), len(status) + 1)
        tool_name = step.get("tool_name", "")
        description = step.get("description", "")
        tool_input = substitute_evidence_refs(step.get("tool_input", {}), evidence)

        logger.info(
            LogMessages.PLAN_STEP.format(
                current=plan_id, total=len(plan_blueprint), description=description
            )
        )

        if isinstance(tool_input, str):
            tool_input = {"input": tool_input}
        elif not isinstance(tool_input, dict):
            tool_input = {"input": str(tool_input)}

        result = tools.execute(
            ToolCall(tool_name=tool_name, parameters=tool_input, reasoning=description)
        )

        # Store evidence (a failed call stores its error text)
        evidence[plan_id] = result.summary
        status.append(
            {
                "id": plan_id,
                "tool_name": tool_name,
                "success": result.success,
                ContextKeys.TOOL_STATUS: result.status,
            }
        )

        if result.success:
            logger.info(LogMessages.TOOL_EXECUTED.format(name=tool_name))
        else:
            logger.warning(
                LogMessages.TOOL_FAILED.format(name=tool_name, error=result.error)
            )

        # Record in trace (include "action" key for cross-agent consistency)
        trace_entries.append(
            {
                "action": f"{tool_name}({plan_id})",
                "thought": description,
                "plan_id": plan_id,
                "tool_name": tool_name,
                # the redacted copy: the tool got the real input
                "tool_input": redact_secret_entries(tool_input),
                "description": description,
                "result": result.summary,
                "success": result.success,
                ContextKeys.TOOL_STATUS: result.status,
            }
        )

    return {
        ContextKeys.EVIDENCE: evidence,
        ContextKeys.EVIDENCE_STATUS: status,
        ContextKeys.REWOO_TRACE: trace_entries,
    }


# Success requires non-empty tool evidence read from EVIDENCE_STATUS, never from the `evidence` mapping (failed calls store their error text there).
