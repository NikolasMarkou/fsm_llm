"""The forced-stop vocabulary of the agent loops that run in a private step: ``forced_stop_skip`` and
``recorded_forced_reason``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm.agents.constants import (
    FORCED_STOP_REASONS,
    ContextKeys,
    StopReason,
    ToolRunStatus,
)
from fsm_llm.logging import logger


def forced_stop_skip(context: Mapping[str, Any]) -> dict[str, Any] | None:
    """The executor delta for a turn after a forced stop, else None.

    The tool executor of Plan-and-Execute's step: once ``max_iterations_reached is True`` (limiter, stall detector;
    seeded False, framework-only) no tool runs. The delta clears the selection
    and keeps ``should_terminate`` True, so the act -> conclude evidence guard
    routes the run to its answer. Never raises.
    """
    if context.get(ContextKeys.MAX_ITERATIONS_REACHED) is not True:
        return None
    logger.info("Iteration budget reached: the selected tool is not run")
    return {
        ContextKeys.TOOL_RESULT: "Iteration budget reached; no tool was run.",
        ContextKeys.TOOL_STATUS: ToolRunStatus.SKIPPED,
        ContextKeys.TOOL_NAME: None,
        ContextKeys.TOOL_INPUT: None,
        ContextKeys.SHOULD_TERMINATE: True,
    }


def recorded_forced_reason(context: Mapping[str, Any]) -> StopReason | None:
    """The ``FORCED_STOP_REASONS`` member a forcing handler recorded, else None.

    Interface contract (caller: ``BaseAgent._forced_stop_reason``): reads ``forced_stop_reason`` and returns
    it only when it is a string in ``FORCED_STOP_REASONS`` (returned as the
    member). Never raises.
    """
    reason = context.get(ContextKeys.FORCED_STOP_REASON)
    if isinstance(reason, str) and reason in FORCED_STOP_REASONS:
        return StopReason(reason)
    return None
