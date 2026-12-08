"""The bookkeeping of the agent loops that run on handlers or in a private step: the forced-stop
vocabulary (``forced_stop_skip``, ``recorded_forced_reason``, ``concluded_on_evidence``), loop freshness
(``make_fresh_keys_handler``) and the two iteration limiters (``ThinkTurnLimiter``, which counts think turns
on the instance, for ParallelReact; ``make_iteration_limiter``, which counts in context, for ADaPT)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from fsm_llm.agents.constants import (
    FORCED_STOP_REASONS,
    AgentStates,
    ContextKeys,
    Defaults,
    LogMessages,
    StopReason,
    ToolRunStatus,
)
from fsm_llm.context.commit import clear_keys_delta
from fsm_llm.logging import logger


def forced_stop_skip(context: Mapping[str, Any]) -> dict[str, Any] | None:
    """The executor delta for a turn after a forced stop, else None.

    Shared by the tool executors (Plan-and-Execute's step, ParallelReact's
    batch): once ``max_iterations_reached is True`` (limiter, stall detector;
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

    Interface contract (callers: the limiter and the fresh keys below,
    ``BaseAgent._forced_stop_reason``): reads ``forced_stop_reason`` and returns
    it only when it is a string in ``FORCED_STOP_REASONS`` (returned as the
    member). Never raises.
    """
    reason = context.get(ContextKeys.FORCED_STOP_REASON)
    if isinstance(reason, str) and reason in FORCED_STOP_REASONS:
        return StopReason(reason)
    return None


def concluded_on_evidence(leaving: str, context: Mapping[str, Any]) -> bool:
    """True when the turn leaving ``leaving`` concludes on its own verdict.

    Interface contract (caller: ``ThinkTurnLimiter.check_iteration_limit``):
    ``leaving`` is ``think`` with ``should_terminate is True`` and
    ``observation_count`` is above 0: the first disjunct of the conclude edge
    (``fsm_definitions.conclude_on_evidence_logic``), so this turn takes that
    edge. Every other state gives False. Never raises.
    """
    if leaving != AgentStates.THINK:
        return False
    if context.get(ContextKeys.SHOULD_TERMINATE) is not True:
        return False
    count = context.get(ContextKeys.OBSERVATION_COUNT)
    return isinstance(count, int) and count > 0


# DECISION plan-2026-09-29T103145-06a5ec0a/D-008: loop freshness is ONE rule,
# built here. Register the handler on entry to the PRODUCING (redo) state,
# never on entry to the judging state: PRE_TRANSITION runs before entry, so
# that would erase the limiter's forced verdict (3e4eb3e5 D-013). Do NOT
# clear a True a forcing handler recorded a reason for: the forced edge must
# still route.
def make_fresh_keys_handler(
    keys: Iterable[str],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build an entry handler that makes a producing state re-extract ``keys``.

    Core extracts a key only while it is unset (skip-if-set, typed
    ``field_extractions`` included), so a loop value left in context freezes
    after round 1. Clearing it on entry to the state that produces it lets
    that state's extraction run again.

    Interface contract (ParallelReact's think; register with
    ``on_state_entry(<producing state>)``; a key another state writes for this
    one to read, such as ``agent_feedback``, is cleared with
    ``on_state_exit(<consuming state>)`` instead, D-029):
        - ``keys``: non-empty; the context keys the producing state writes.
        - Returns a handler whose delta is core ``clear_keys_delta`` (each
          listed key that holds a value set to ``None``, which core deletes).
          A ``True`` a forcing handler recorded a reason for
          (:func:`recorded_forced_reason`) is left untouched; one forced by the
          bare ``max_iterations_reached`` flag is cleared (the think conclude
          edge reads the flag itself). The handler never raises.
        - Raises ``ValueError`` at build time for empty ``keys``.
    """
    fresh = tuple(dict.fromkeys(keys))
    if not fresh:
        raise ValueError("make_fresh_keys_handler needs at least one key")

    def refresh_keys(context: dict[str, Any]) -> dict[str, Any]:
        kept = recorded_forced_reason(context) is not None
        cleared = clear_keys_delta(
            [k for k in fresh if not (kept and context.get(k) is True)], context
        )
        return dict.fromkeys(cleared)

    return refresh_keys


class ThinkTurnLimiter:
    """The ReAct-family iteration limiter: counts think turns on the instance.

    Interface contract (caller: ``ParallelReactAgent``): create one per
    ``run()`` call (never store it on ``self``, 089d0ec7 D-014) and register
    :meth:`check_iteration_limit` as the PRE_TRANSITION limiter. Construction
    never raises.
    """

    def __init__(self) -> None:
        self._current_iteration = 0
        self._transitions = 0

    def check_iteration_limit(self, context: dict[str, Any]) -> dict[str, Any]:
        """Count think turns and force the stop once the budget is spent.

        Called as a PRE_TRANSITION handler on every transition. ``max_iterations``
        (``_max_iterations`` in context) counts think turns: the count rises on
        each transition out of ``think``. The stop is forced (``max_iterations_
        reached`` and ``should_terminate`` True) when a later transition closes
        a cycle with ``count >= max - 1``, so the next think turn concludes: a
        limit of N gives N think turns and N - 1 tool turns, and no tool runs
        after the flag. Independently, the stop is forced
        ``FORCED_STOP_MARGIN`` transitions (at most ``max``) before the
        ``max * FSM_BUDGET_MULTIPLIER`` loop ceiling, so a run with long cycles
        concludes instead of raising ``BudgetExhaustedError``. A limit of 1
        behaves like 2 (the first cycle's tool always runs). A turn that
        concludes on its own evidence (:func:`concluded_on_evidence`) with no
        recorded forced reason is never forced, and withdraws an earlier flag
        (``max_iterations_reached`` back to False), so the last think turn's
        own conclusion reports ``success=True``. Never raises.
        """
        # DECISION plan-2026-09-29T103145-06a5ec0a/D-028
        # LOOP-04: count think exits here, on the instance. Do NOT move this
        # into make_iteration_limiter or give that factory a state filter
        # (3e4eb3e5 D-003, c1d5bfbc D-007: the other patterns count every turn).
        # Do NOT force the stop on the think exit itself: the think -> act
        # decision is already made, so the cycle's tool would be skipped and
        # max_iterations=1 would run no tool at all. Keep the `- 1` early rule:
        # the flag lands at the end of cycle max - 1, and think turn max
        # concludes on it. See decisions.md D-028.
        self._transitions += 1
        leaving = context.get(ContextKeys.CURRENT_STATE) or AgentStates.THINK
        if leaving == AgentStates.THINK:
            self._current_iteration += 1
        max_iterations = context.get(
            ContextKeys.ITERATION_BUDGET, Defaults.MAX_ITERATIONS
        )

        logger.debug(
            LogMessages.ITERATION.format(
                current=self._current_iteration, max=max_iterations
            )
        )

        # DECISION plan-2026-09-29T103145-06a5ec0a/D-051: a turn whose own
        # verdict concludes on evidence (think: should_terminate, which think
        # entry refreshed) is the
        # model's conclusion, not the budget's, even after the flag: the
        # flag is withdrawn so the run reports success. Do NOT drop the
        # recorded-reason check (a stall or reflection cap stays forced) and
        # do NOT read should_terminate on a state that does not refresh it.
        if (
            concluded_on_evidence(leaving, context)
            and recorded_forced_reason(context) is None
        ):
            update: dict[str, Any] = {
                ContextKeys.ITERATION_COUNT: self._current_iteration
            }
            if context.get(ContextKeys.MAX_ITERATIONS_REACHED) is True:
                logger.info("The model concluded on its own on the last turn")
                update[ContextKeys.MAX_ITERATIONS_REACHED] = False
            return update

        cycle_closed = leaving != AgentStates.THINK
        spent = cycle_closed and self._current_iteration >= max_iterations - 1
        margin = min(Defaults.FORCED_STOP_MARGIN, max_iterations)
        ceiling = max_iterations * Defaults.FSM_BUDGET_MULTIPLIER
        if spent or self._transitions >= ceiling - margin:
            return {
                ContextKeys.ITERATION_COUNT: self._current_iteration,
                ContextKeys.MAX_ITERATIONS_REACHED: True,
                ContextKeys.SHOULD_TERMINATE: True,
            }

        return {ContextKeys.ITERATION_COUNT: self._current_iteration}


# DECISION plan-2026-09-24T045559-3e4eb3e5/D-003: a context-counting pattern
# builds its limiter here; do NOT hand-roll a per-pattern copy (the copies
# drifted: 7 of 8 triggered at `>= max`, not `>= max - 1`), and do NOT fold
# this into ThinkTurnLimiter.check_iteration_limit (it counts on the instance,
# this counts in context; merging changes ReAct semantics).
def make_iteration_limiter(
    max_iterations: int,
    forced: dict[str, Any],
    *,
    context_max_key: str,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """
    Build a PRE_TRANSITION iteration limiter that counts in context.

    Args:
        max_iterations: The fallback limit when ``context_max_key`` is absent
            from the context.
        forced: Context updates returned verbatim (copied once) when the limit
            is hit, e.g. ``{SHOULD_TERMINATE: True}``.
        context_max_key: Context key whose value overrides ``max_iterations``
            at call time.

    Returns:
        A handler returning ``{ITERATION_COUNT: count}``, plus ``forced`` once
        ``count >= limit - 1``. It never raises.

    The transition decision is already made before a PRE_TRANSITION handler
    fires, so the limiter triggers one iteration early (``>= max - 1``) and the
    forced transition fires on the next iteration rather than overshooting by
    1. The forced keys only change routing where a transition reads them.
    PRE_TRANSITION handlers do not run on a BLOCKED turn, so the run's step
    ceiling (core ``max_steps``, set by ``BaseAgent._run_budgets``) is the
    backstop bound.
    """
    forced_updates = dict(forced)

    def check_iteration_limit(context: dict[str, Any]) -> dict[str, Any]:
        count = context.get(ContextKeys.ITERATION_COUNT, 0) + 1
        limit = context.get(context_max_key, max_iterations)
        logger.debug(LogMessages.ITERATION.format(current=count, max=limit))
        if count >= limit - 1:
            return {ContextKeys.ITERATION_COUNT: count, **forced_updates}
        return {ContextKeys.ITERATION_COUNT: count}

    return check_iteration_limit
