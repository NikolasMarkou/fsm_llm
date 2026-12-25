"""The bookkeeping of a REWOO plan: the body of ``rewoo_next``.

It makes no model call and runs no tool: the ``act`` state of the graph applies the tool
of each step. A plan cut off at ``max_tokens`` never gets here (the graph takes
``plan_cut``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    LogMessages,
    ToolRunStatus,
)
from fsm_llm.agents.recording import call_outcome
from fsm_llm.logging import logger
from fsm_llm.tools import redact_secret_entries

__all__ = [
    "evidence_id",
    "next_step",
    "plan_steps_of",
    "substitute_evidence_refs",
]

_Fit = Callable[[str, Any], dict[str, Any]]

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


def plan_steps_of(blueprint: Any) -> list[dict[str, Any]]:
    """The steps of a plan that run: its objects, at most ``Defaults.MAX_PLAN_STEPS``."""
    if not isinstance(blueprint, list):
        logger.warning("plan_blueprint is not a list, skipping execution")
        return []
    if len(blueprint) > Defaults.MAX_PLAN_STEPS:
        logger.warning(
            f"Plan of {len(blueprint)} steps capped at {Defaults.MAX_PLAN_STEPS} steps"
        )
    return [s for s in blueprint[: Defaults.MAX_PLAN_STEPS] if isinstance(s, dict)]


def _call_of(
    step: dict[str, Any], evidence: dict[str, str], fit: _Fit
) -> tuple[str, dict[str, Any]]:
    """The tool name and the argument object of *step*, its references filled in."""
    name = str(step.get("tool_name") or "")
    return name, fit(
        name, substitute_evidence_refs(step.get("tool_input", {}), evidence)
    )


# A plan cut off at max_tokens runs no tool (`patterns/rewoo.json` routes it to `plan_cut`): never drop that edge or execute a salvaged prefix.
# The tool itself runs in the `act` state, never here: a call the graph does not apply is one no approver, no role and no log line sees.
def next_step(context: dict[str, Any], *, fit: _Fit) -> dict[str, Any]:
    """The step between two tool calls of a plan: write down the last, prepare the next.

    ``turn`` counts the entries of the state, so step ``turn - 1`` just ran and its record
    is ``act_result``. Returns ``evidence``, ``evidence_status`` and ``rewoo_trace`` with
    that call added, the ``tool_name`` and ``tool_input`` of the next one (*fit* makes the
    argument object from the tool name and what the model wrote), and
    ``plan_pending``: whether there is one.
    """
    plan = plan_steps_of(context.get(ContextKeys.PLAN_BLUEPRINT, []))
    turn = context["turn"]
    evidence: dict[str, str] = dict(context.get(ContextKeys.EVIDENCE) or {})
    status = list(context.get(ContextKeys.EVIDENCE_STATUS) or [])
    trace = list(context.get(ContextKeys.REWOO_TRACE) or [])
    if 2 <= turn <= len(plan) + 1:
        step = plan[turn - 2]
        name, tool_input = _call_of(step, evidence, fit)
        plan_id = evidence_id(step.get("plan_id"), len(status) + 1)
        text, tool_status = call_outcome(name, context.get(ContextKeys.ACT_RESULT))
        ran = tool_status == ToolRunStatus.SUCCESS
        description = step.get("description", "")
        evidence[plan_id] = (
            text  # a failed call too: the answer must not read it as missing
        )
        status.append(
            {
                "id": plan_id,
                "tool_name": name,
                "success": ran,
                ContextKeys.TOOL_STATUS: tool_status,
            }
        )
        trace.append(
            {
                "action": f"{name}({plan_id})",
                "thought": description,
                "plan_id": plan_id,
                "tool_name": name,
                # the redacted copy: the tool got the real input
                "tool_input": redact_secret_entries(tool_input),
                "description": description,
                "result": text,
                "success": ran,
                ContextKeys.TOOL_STATUS: tool_status,
            }
        )
    pending = turn <= len(plan)
    name, tool_input = _call_of(plan[turn - 1], evidence, fit) if pending else ("", {})
    if pending:
        logger.info(
            LogMessages.PLAN_STEP.format(
                current=turn,
                total=len(plan),
                description=plan[turn - 1].get("description", ""),
            )
        )
    return {
        ContextKeys.EVIDENCE: evidence,
        ContextKeys.EVIDENCE_STATUS: status,
        ContextKeys.REWOO_TRACE: trace,
        ContextKeys.TOOL_NAME: name,
        ContextKeys.TOOL_INPUT: tool_input,
        ContextKeys.PLAN_PENDING: pending,
    }


# A tool costs four engine steps and a plan has at most ten: `agent.step_budget` of the file keeps the ceiling above that at one iteration too.
# Success requires non-empty tool evidence read from EVIDENCE_STATUS, never from the `evidence` mapping (failed calls store their error text there).
