"""The delegation of the orchestrator pattern: the body of its private primitive (``pattern_primitives``).

Interface contract: ``delegate_to_workers(context, worker_factory, max_workers, holder) -> dict`` runs
``worker_factory`` once per subtask of ``context["subtasks"]``, one after another; with no factory it stores a
placeholder per subtask for the model to fill. Subtasks beyond ``max_workers`` are not run: they go to
``skipped_subtasks`` (never into ``worker_results``), with a WARNING and a trace count. A worker's run-ending
error (``RUN_ENDING_ERRORS``), raised or returned as the value of a stopped ``Agent`` run (``run_guards.ending_error_of``), goes into ``holder`` and no further worker starts; any other worker exception is a
failed result. Once the round is abandoned (its tool call outlived ``handler_timeout``, or the wait for it was
interrupted: ``tools.timeouts.call_abandoned``) no further worker starts either; the worker already running
cannot be interrupted and ends in its own time, its result dropped. Never raises for a worker. Returns ``worker_results`` (every round), ``skipped_subtasks``,
and ``worker_delegation``: ``{"entry": <the new agent_trace entry>, "turns": <iteration_count, 3 more per round>}``,
which the ``collect`` state spreads (``iteration_count`` is handler-only, so a ``call`` may not return it).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.run_guards import ending_error_of
from fsm_llm.core.results import RunResult
from fsm_llm.logging import logger
from fsm_llm.tools.timeouts import call_abandoned

if TYPE_CHECKING:
    from .run_guards import RunEndingErrorHolder

__all__ = ["delegate_to_workers"]


def delegate_to_workers(
    context: dict[str, Any],
    worker_factory: Callable[[str], RunResult] | None,
    max_workers: int,
    holder: RunEndingErrorHolder,
) -> dict[str, Any]:
    """Run the subtasks of *context* through *worker_factory*; see the module docstring."""
    subtasks = context.get(ContextKeys.SUBTASKS, [])
    if not isinstance(subtasks, list):
        subtasks = [str(subtasks)]

    skipped = [str(subtask) for subtask in subtasks[max_workers:]]
    subtasks = subtasks[:max_workers]
    if skipped:
        logger.warning(
            f"Orchestrator got {len(subtasks) + len(skipped)} subtasks, "
            f"max_workers={max_workers}; skipping {len(skipped)}"
        )

    existing_results = context.get(ContextKeys.WORKER_RESULTS, [])
    if not isinstance(existing_results, list):
        existing_results = []

    new_results: list[dict[str, Any]] = []

    for i, subtask in enumerate(subtasks):
        if holder.is_set:
            break
        if call_abandoned():
            logger.warning(
                f"The delegation round was abandoned: {len(subtasks) - i} subtasks not started"
            )
            break
        subtask_str = str(subtask)
        logger.debug(f"Delegating subtask {i + 1}/{len(subtasks)}: {subtask_str[:100]}")

        if worker_factory is not None:
            try:
                worker_result = worker_factory(subtask_str)
                # DECISION plan-2026-12-09T152531-f2de25c6/D-051
                # A worker built the documented way (`Agent(...).run`) returns its stop as a VALUE
                # (`aborted/cancelled`, `aborted/budget_spent`), where the class raised it; it ends the round as
                # the raise did: the stop goes into the holder and no further worker starts, exactly as
                # `adapt_subtasks` does. Do NOT read only `answer` and `success` of a result here, and do NOT
                # take a `max_iterations` forced stop for a stop (`ending_error_of` is None for it).
                if (
                    isinstance(worker_result, RunResult)
                    and (stop := ending_error_of(worker_result)) is not None
                    and holder.capture(stop)
                ):
                    logger.warning(f"Worker ended the run: {stop}")
                    break
                new_results.append(
                    {
                        "subtask": subtask_str,
                        "answer": worker_result.answer,
                        "success": worker_result.success,
                    }
                )
            except Exception as e:
                if holder.capture(e):
                    logger.warning(f"Worker ended the run: {e}")
                    break
                logger.opt(exception=True).warning("Worker failed for subtask: {}", e)
                new_results.append(
                    {
                        "subtask": subtask_str,
                        "answer": f"Worker error: {e}",
                        "success": False,
                    }
                )
        else:
            # No worker_factory: store subtask for LLM inline processing
            new_results.append(
                {
                    "subtask": subtask_str,
                    "answer": f"[Pending LLM processing: {subtask_str}]",
                    "success": False,
                }
            )

    all_results = existing_results + new_results

    # DECISION plan-2026-09-29T103145-06a5ec0a/D-049: skipped subtasks go
    # to their own key, never into worker_results. Do NOT record them as
    # failed worker entries: the collect judge reads worker_results, took
    # them for unfinished work and re-delegated (hierarchical_orchestrator
    # 23 -> 66 calls). Do NOT drop them silently either (PAT-10, D-042).
    ran = {str(entry.get("subtask")) for entry in all_results}
    previous = context.get(ContextKeys.SKIPPED_SUBTASKS)
    skipped_all = [
        subtask_str
        for subtask_str in dict.fromkeys(
            [*(previous if isinstance(previous, list) else []), *skipped]
        )
        if subtask_str not in ran
    ]

    return {
        ContextKeys.WORKER_RESULTS: all_results,
        ContextKeys.SKIPPED_SUBTASKS: skipped_all,
        ContextKeys.WORKER_DELEGATION: {
            "entry": {
                "action": "delegate",
                "subtasks_delegated": len(subtasks),
                "subtasks_skipped": len(skipped),
                "results_count": len(new_results),
            },
            "turns": context.get(ContextKeys.ITERATION_COUNT, 0) + 3,
        },
    }
