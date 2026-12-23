"""The subtask round of the ADaPT pattern: the body of its private primitive."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.exceptions import AgentTimeoutError
from fsm_llm.agents.run_guards import scope_of, stopped_result
from fsm_llm.logging import logger
from fsm_llm.tools.timeouts import call_abandoned

if TYPE_CHECKING:
    from fsm_llm.core.results import RunResult

    from .agent import Agent
    from .run_guards import RunEndingErrorHolder

__all__ = ["adapt_subtasks", "normalize_operator", "sub_run"]


def normalize_operator(value: Any) -> str:
    """``"OR"`` for any casing or padding of "or", else ``"AND"``.

    A value that is neither logs a WARNING.
    """
    operator = str(value or "AND").strip().upper()
    if operator not in ("AND", "OR"):
        logger.warning(f"ADaPT operator {value!r} is not AND/OR; using AND.")
        return "AND"
    return operator


def adapt_subtasks(
    context: dict[str, Any],
    run_subtask: Callable[[str, int], RunResult],
    max_depth: int,
    holder: RunEndingErrorHolder,
) -> dict[str, Any]:
    """Run the subtasks of *context* one level down: ``{"subtask_results": [...]}``.

    At most ``Defaults.ADAPT_MAX_SUBTASKS`` run, one after another. ``AND`` runs them
    all, ``OR`` stops after the first success. A run-ending error of a subtask goes into
    *holder* and no further subtask starts; any other exception is a failed entry. No
    list of subtasks, or a run already at *max_depth*, gives ``[]``.
    """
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
            if holder.capture_stop_of(sub):
                # an ``Agent`` sub-run ends as a value: the stop goes into the holder and no further
                # subtask starts
                results.append(entry)
                break
        except Exception as error:
            # A sub-run's timeout or budget error goes into the attempt's holder and is read after the run; never raise it here, never keep the holder on the agent (runs share it).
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


def sub_run(agent: Agent, subtask: str, depth: int) -> RunResult:
    """One run of *subtask* by a copy of *agent* at *depth*.

    *agent* is the attempt's copy, in the middle of a run. The sub-run gets what is left
    of the parent's wall clock and the parent's own ``initial_context``; when nothing is
    left it returns the value of a spent clock (``stopped_result``).
    """
    scope = scope_of(agent)
    remaining = (scope.deadline or 0.0) - time.monotonic()
    if remaining <= 0:
        # an ``Agent`` ends a sub-run it cannot start as the value of a spent clock
        return stopped_result(AgentTimeoutError(agent.config.timeout_seconds))
    child = copy.copy(agent)
    child._options = {**agent._options, "depth": depth}
    child.config = agent.config.updated(timeout_seconds=remaining)
    return child.run(subtask, scope.seed)


# The rules of `patterns/adapt.json`, which carries no comment (`test_adapt.py` and `test_pattern_shapes.py`
# hold them). Do NOT edit the file so that one stops holding:
# `subtasks` is a `list` field and `operator` an optional `str`, each with narrowed `context_keys`; never type `subtasks` `any` (the subtask round needs a list).
# `attempt_result` is `str`, never `any`: the answer path reads it only as a str, so a native object would never reach the answer.
# `attempt`, `assess` and `decompose` make no state-level bulk call: it was the one channel through which a model reply could write any unset key (`final_answer` included).
# Only `combine` speaks; never add narration to an intermediate state (it costs a model call and, written before the verdict, could bias it).
# `assess` and `decompose` each end in an unconditional lowest-priority edge to `combine`; never remove or gate it (a BLOCKED state burns the step ceiling).
