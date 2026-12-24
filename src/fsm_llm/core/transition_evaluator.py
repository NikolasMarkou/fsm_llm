"""The transition evaluator: which transition of a state wins on a context, with no LLM.

A transition passes when all its conditions pass. Among the passing transitions:

- DETERMINISTIC: one target holds the unique lowest ``priority`` value and wins
  outright. The gap between priorities and the number of conditions play no part.
- AMBIGUOUS: two or more targets tie at the lowest ``priority``. Only that tied
  group reaches the classifier, one candidate per distinct target.
- BLOCKED: no transition passes; the conversation stays in the state.

No confidence is computed: ranking is by ``priority`` alone.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.constants import CONTEXT_KEY_VISITS
from fsm_llm.logging import logger

from .definitions import (
    FSMContext,
    State,
    Transition,
    TransitionCondition,
    TransitionEvaluation,
    TransitionEvaluationError,
    TransitionEvaluationResult,
    TransitionOption,
)
from .definitions.arrival import visit_overlay
from .expressions import evaluate_logic, is_missing


class TransitionEvaluator:
    """Decides the outcome of a state's transitions on a context.

    DETERMINISTIC, AMBIGUOUS or BLOCKED, by conditions and ``priority`` alone (see
    the module docstring). It makes no model call: a tie is handed to the caller.
    """

    def evaluate_transitions(
        self, current_state: State, context: FSMContext
    ) -> TransitionEvaluation:
        """Evaluate the transitions of *current_state* on *context*.

        The gates read the non-hidden WorkingMemory buffers overlaid by
        ``context.data`` (data wins) and the ``visits`` overlay. Raises
        ``TransitionEvaluationError`` for any failure of the evaluation.
        """
        logger.debug(f"Evaluating transitions from state: {current_state.id}")
        try:
            # Start from `context.get_merged_data()`, not `context.data.copy()`: a WorkingMemory value may gate a transition, never override data.
            data = context.get_merged_data()
            # The overlay wins over a context key of that name (`visits` is reserved) and is never stored.
            data[CONTEXT_KEY_VISITS] = visit_overlay(data)
            return self._outcome(current_state, data)
        except Exception as e:
            error_msg = f"Error evaluating transitions from {current_state.id}: {e!s}"
            logger.error(error_msg)
            raise TransitionEvaluationError(error_msg) from e

    def transition_passes(
        self, transition: Transition, context: dict[str, Any]
    ) -> bool:
        """Whether every condition of ``transition`` passes on ``context``, a plain dict.

        The one definition of "passes": the ranking uses the same call, and the
        loader runs the edges of a result-key state on sample results with it.
        """
        return self._failed_condition(transition, context) is None

    def winning_targets(
        self, transitions: list[Transition], context: dict[str, Any]
    ) -> list[str]:
        """The targets that win ``transitions`` on ``context``, in definition order.

        The distinct targets of the passing transitions at the lowest ``priority``
        number: ``[]`` is BLOCKED, one target is DETERMINISTIC, two or more is
        AMBIGUOUS. It is the ranking ``evaluate_transitions`` runs, over a plain
        dict. Never raises on a loaded transition (a failing condition does not
        pass). The loader requires with it that a failure edge wins outright.
        """
        judged = self._judged(transitions, context)
        return [t.target_state for t in self._winning_entries(judged)]

    def _judged(
        self, transitions: list[Transition], context: dict[str, Any]
    ) -> list[tuple[Transition, str | None]]:
        """Each transition with its first failed condition (``None``: it passes)."""
        return [(t, self._failed_condition(t, context)) for t in transitions]

    @staticmethod
    def _winning_entries(
        judged: list[tuple[Transition, str | None]],
    ) -> list[Transition]:
        """The one ranking: the passing transitions at the lowest priority, one per target.

        Empty is BLOCKED, one entry DETERMINISTIC, two or more AMBIGUOUS. Do not
        copy it: a copy with another comparison would let the loader certify what
        the runtime then routes differently.
        """
        passing = [t for t, failed in judged if failed is None]
        # Priority is decisive: never offer higher-priority-value transitions to the classifier.
        lowest = min((t.priority for t in passing), default=None)
        # Tied transitions to the same target are one candidate; never hand the duplicates to the classifier.
        first_per_target: dict[str, Transition] = {}
        for transition in passing:
            if transition.priority == lowest:
                first_per_target.setdefault(transition.target_state, transition)
        return list(first_per_target.values())

    def _failed_condition(
        self, transition: Transition, context: dict[str, Any]
    ) -> str | None:
        """The description of the first condition of *transition* that does not pass, in
        ``evaluation_priority`` order, or ``None`` when all pass (or there is none)."""
        for condition in sorted(
            transition.conditions or [], key=lambda c: c.evaluation_priority
        ):
            if not self._evaluate_single_condition(condition, context):
                return condition.description
        return None

    def _evaluate_single_condition(
        self, condition: TransitionCondition, context: dict[str, Any]
    ) -> bool:
        """Whether one condition passes: its required keys are present and its logic is truthy.

        A logic error is logged and does not pass.
        """
        if any(
            is_missing(context, key) for key in condition.requires_context_keys or ()
        ):
            return False
        if not condition.logic:
            return True
        try:
            return bool(evaluate_logic(condition.logic, context))
        except Exception as e:
            logger.warning(
                f"JsonLogic evaluation failed for condition '{condition.description}': {e}"
            )
            return False

    def _outcome(self, state: State, context: dict[str, Any]) -> TransitionEvaluation:
        """DETERMINISTIC, AMBIGUOUS with the tied options, or BLOCKED with what failed."""
        judged = self._judged(state.transitions, context)
        tied = self._winning_entries(judged)
        if len(tied) == 1:
            logger.debug(f"Deterministic transition selected: {tied[0].target_state}")
            return TransitionEvaluation(
                result_type=TransitionEvaluationResult.DETERMINISTIC,
                deterministic_transition=tied[0].target_state,
            )
        if tied:
            logger.debug(f"Ambiguous transitions detected: {len(tied)} options")
            return TransitionEvaluation(
                result_type=TransitionEvaluationResult.AMBIGUOUS,
                available_options=[
                    TransitionOption(
                        target_state=t.target_state,
                        description=t.llm_description or t.description,
                        priority=t.priority,
                    )
                    for t in tied
                ],
            )
        logger.warning(f"No valid transitions from state: {state.id}")
        judged.sort(key=lambda entry: entry[0].priority)
        return TransitionEvaluation(
            result_type=TransitionEvaluationResult.BLOCKED,
            blocked_reason="; ".join(failed for _, failed in judged if failed)
            or "No conditions satisfied",
        )
