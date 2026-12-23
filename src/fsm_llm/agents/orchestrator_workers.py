"""The delegation of the orchestrator pattern: the body of its private primitive."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.logging import logger
from fsm_llm.tools.timeouts import call_abandoned

if TYPE_CHECKING:
    from fsm_llm.core.results import RunResult

    from .run_guards import RunEndingErrorHolder

__all__ = ["delegate_to_workers"]


def delegate_to_workers(
    context: dict[str, Any],
    worker_factory: Callable[[str], RunResult] | None,
    max_workers: int,
    holder: RunEndingErrorHolder,
) -> dict[str, Any]:
    """Run the subtasks of *context* through *worker_factory*, one after another.

    With no factory it stores a placeholder per subtask. Subtasks beyond *max_workers*
    go to ``skipped_subtasks``, never into ``worker_results``. A worker's run-ending
    error, raised or returned as a value, goes into *holder* and no further worker
    starts; any other worker exception is a failed result. Never raises for a worker.
    """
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
                # A worker's stop returned as a VALUE (`aborted/...`) ends the round as a raise did: never read only `answer` and `success`, and a `max_iterations` forced stop is no stop.
                if holder.capture_stop_of(worker_result):
                    logger.warning(f"Worker ended the run: {holder.error}")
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

    # Skipped subtasks go to their own key, never into worker_results (the collect judge re-delegated them as unfinished work), and are never dropped silently.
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
