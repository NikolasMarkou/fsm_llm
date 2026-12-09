"""The subtask round of the ADaPT pattern: the body of its private primitive (``pattern_primitives``).

Interface contract:

- ``adapt_subtasks(context, run_subtask, max_depth, holder) -> {"subtask_results": [...]}`` runs
  the subtasks of ``context["subtasks"]`` one after another through ``run_subtask(text, depth)``, at
  most ``Defaults.ADAPT_MAX_SUBTASKS`` of them (the rest are dropped with a WARNING). ``AND`` runs
  them all, ``OR`` stops after the first that succeeds. Each entry is ``{subtask, answer, success,
  depth}``. A run-ending error of a subtask (``RUN_ENDING_ERRORS``) goes into ``holder`` and no
  further subtask starts; any other exception is a failed entry; once the round is abandoned (its tool
  call outlived ``handler_timeout``: ``tools.timeouts.call_abandoned``) none starts either. Never raises
  for a subtask. No list of subtasks, or a run already at ``max_depth``, gives ``[]``.
- ``normalize_operator(value) -> "AND" | "OR"``: any casing or padding of ``or`` is ``OR``, everything
  else is ``AND`` (a WARNING for a value that is neither).
- ``sub_run(agent, subtask, depth) -> AgentResult | RunResult``: *agent* (the attempt's copy of a
  ``PatternAgent`` or an ``Agent``, in the middle of a run) runs *subtask* once more, a copy of itself
  starting at *depth* with what is left of the parent's wall clock and the parent's own ``initial_context``.
  When nothing is left a ``PatternAgent`` raises ``AgentTimeoutError`` and an ``Agent`` (``stops_are_values``)
  returns the value ``stopped_result`` gives it.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.definitions import config_with
from fsm_llm.agents.exceptions import AgentTimeoutError
from fsm_llm.agents.run_guards import ending_error_of, stopped_result
from fsm_llm.agents.run_hooks.seam import RUN_DEADLINE, RUN_SEED
from fsm_llm.core.results import RunResult
from fsm_llm.logging import logger
from fsm_llm.tools.timeouts import call_abandoned

if TYPE_CHECKING:
    from .agent import Agent
    from .definitions import AgentResult
    from .pattern_agent import PatternAgent
    from .run_guards import RunEndingErrorHolder

__all__ = ["adapt_subtasks", "normalize_operator", "sub_run"]


def normalize_operator(value: Any) -> str:
    """``"OR"`` for any casing or padding of "or", else ``"AND"`` (see the module text)."""
    operator = str(value or "AND").strip().upper()
    if operator not in ("AND", "OR"):
        logger.warning(f"ADaPT operator {value!r} is not AND/OR; using AND.")
        return "AND"
    return operator


def adapt_subtasks(
    context: dict[str, Any],
    run_subtask: Callable[[str, int], AgentResult | RunResult],
    max_depth: int,
    holder: RunEndingErrorHolder,
) -> dict[str, Any]:
    """Run the subtasks of *context* one level down; see the module text."""
    subtasks = context.get(ContextKeys.SUBTASKS)
    depth = context.get(ContextKeys.CURRENT_DEPTH, 0) + 1
    if not isinstance(subtasks, list) or depth > max_depth:
        return {ContextKeys.SUBTASK_RESULTS: []}
    if len(subtasks) > Defaults.ADAPT_MAX_SUBTASKS:
        logger.warning(
            f"ADaPT decomposition produced {len(subtasks)} subtasks at depth {depth}; "
            f"running the first {Defaults.ADAPT_MAX_SUBTASKS}."
        )
    operator = normalize_operator(context.get(ContextKeys.OPERATOR))
    results: list[dict[str, Any]] = []
    for subtask in subtasks[: Defaults.ADAPT_MAX_SUBTASKS]:
        if holder.is_set or call_abandoned():
            break
        text = str(subtask)
        entry = {"subtask": text, "answer": "", "success": False, "depth": depth}
        try:
            sub = run_subtask(text, depth)
            entry.update(answer=sub.answer or "", success=sub.success)
            if (
                isinstance(sub, RunResult)
                and (stop := ending_error_of(sub)) is not None
                and holder.capture(stop)
            ):
                # an ``Agent`` sub-run ends as a value; the parent keeps the rule of the class: the stop
                # goes into the holder and no further subtask starts (D-024)
                results.append(entry)
                break
        except Exception as error:
            # DECISION plan-2026-09-29T103145-06a5ec0a/D-014
            # A sub-run's AgentTimeoutError/BudgetExhaustedError goes into the attempt's holder and
            # is re-raised AFTER the run by the `after_run` hook (`agents.raise_run_ending_error`).
            # Do NOT raise it from here: core's handler error mode "continue" swallowed it when this
            # was a handler, and a tool never raises. Do NOT keep the holder on the agent: recursive
            # and concurrent runs share it.
            if holder.capture(error):
                logger.warning(
                    f"ADaPT subtask hit the run budget at depth {depth}: {error}"
                )
                break
            logger.opt(exception=True).warning(
                "ADaPT subtask failed at depth {}: {}", depth, error
            )
            entry["answer"] = f"Subtask error: {error}"
        results.append(entry)
        if operator == "OR" and entry["success"]:
            break
    return {ContextKeys.SUBTASK_RESULTS: results}


def sub_run(
    agent: PatternAgent | Agent, subtask: str, depth: int
) -> AgentResult | RunResult:
    """One run of *subtask* by a copy of *agent* at *depth*; see the module text."""
    scope = agent._scope or {}
    remaining = scope.get(RUN_DEADLINE, 0.0) - time.monotonic()
    if remaining <= 0:
        error = AgentTimeoutError(agent.config.timeout_seconds)
        if getattr(agent, "stops_are_values", False):
            # an ``Agent`` ends a sub-run it cannot start as the value of a spent clock (D-024)
            return stopped_result(error)
        raise error
    child = copy.copy(agent)
    child._options = {**agent._options, "depth": depth}
    child.config = config_with(agent.config, timeout_seconds=remaining)
    return child.run(subtask, scope.get(RUN_SEED))
