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

from dataclasses import dataclass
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


@dataclass
class TransitionEvaluatorConfig:
    """Configuration for transition evaluation behavior."""

    # Ranking is by ``priority`` alone; never add an accepted-and-ignored ranking field.

    # Diagnostics only: a transition passes only if ALL its conditions pass whatever this flag says; never delete the field (callers pass it).
    strict_condition_matching: bool = True

    detailed_logging: bool = False  # Enable detailed evaluation logging


class TransitionEvaluator:
    """Decides the outcome of a state's transitions on a context.

    DETERMINISTIC, AMBIGUOUS or BLOCKED, by conditions and ``priority`` alone (see
    the module docstring). It makes no model call: a tie is handed to the caller.
    """

    def __init__(self, config: TransitionEvaluatorConfig | None = None):
        """Use *config*, or the default ``TransitionEvaluatorConfig``."""
        self.config = config or TransitionEvaluatorConfig()
        logger.debug(f"TransitionEvaluator initialized with config: {self.config}")

    def evaluate_transitions(
        self,
        current_state: State,
        context: FSMContext,
        extracted_data: dict[str, Any] | None = None,
    ) -> TransitionEvaluation:
        """Evaluate the transitions of *current_state* on *context*.

        ``extracted_data`` is optional data overlaid on the context. The pipeline
        does NOT pass it: it commits the extraction and runs the CONTEXT_UPDATE
        handlers first, so ``context`` already holds what the gate must decide on.
        Pass it only for data not yet in ``context``.

        Raises ``TransitionEvaluationError`` for any failure of the evaluation.
        """
        logger.debug(f"Evaluating transitions from state: {current_state.id}")

        try:
            working_context = self._prepare_working_context(context, extracted_data)

            evaluated = self._evaluate_individual_transitions(
                current_state.transitions, working_context
            )

            return self._determine_evaluation_result(evaluated, current_state)

        except Exception as e:
            error_msg = f"Error evaluating transitions from {current_state.id}: {e!s}"
            logger.error(error_msg)
            raise TransitionEvaluationError(error_msg) from e

    def _prepare_working_context(
        self, context: FSMContext, extracted_data: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """The dict the gates are evaluated on.

        Non-hidden WorkingMemory buffers, overlaid by ``context.data`` (data
        wins), overlaid by newly extracted data (an extracted ``None`` never
        overwrites a stored value).
        """
        # Start from `context.get_merged_data()`, not `context.data.copy()`: a WorkingMemory value may gate a transition, never override data.
        working_context = context.get_merged_data()
        # `visits.<state_id>` reads the count kept under the internal key `_visits`, 0 for a
        # state never entered. The overlay always wins over a context key of that name
        # (`visits` is a reserved name) and is never stored.
        working_context[CONTEXT_KEY_VISITS] = visit_overlay(working_context)

        if extracted_data:
            if self.config.detailed_logging:
                logger.debug(f"Merging extracted data: {list(extracted_data.keys())}")

            # An extracted None means "nothing said this turn": it never overwrites a stored value, as on the commit path.
            working_context.update(
                {
                    key: value
                    for key, value in extracted_data.items()
                    if value is not None or key not in working_context
                }
            )

        return working_context

    def _evaluate_individual_transitions(
        self, transitions: list[Transition], context: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """One dict per transition, sorted by ``priority`` (ties keep definition order).

        Each dict holds ``transition``, ``passes_conditions`` and ``failed_conditions``.
        """
        if not transitions:
            logger.debug("No transitions available from current state")
            return []

        # `_evaluate_transition_conditions` catches each condition's own error,
        # so nothing here raises.
        results = [
            self._evaluate_single_transition(transition, context)
            for transition in transitions
        ]

        # Rank by priority only; the sort is stable, so ties keep definition order.
        results.sort(key=lambda x: x["transition"].priority)

        if self.config.detailed_logging:
            logger.debug(f"Evaluated {len(results)} transitions")
            for result in results[:3]:  # Log top 3 results
                logger.debug(
                    f"  {result['transition'].target_state}: "
                    f"priority={result['transition'].priority}, "
                    f"passes={result['passes_conditions']}"
                )

        return results

    def transition_passes(
        self, transition: Transition, context: dict[str, Any]
    ) -> bool:
        """Whether every condition of ``transition`` passes on ``context``.

        The one definition of "passes": the ranking uses the same call, and the
        loader runs the edges of a result-key state on sample results with it.
        ``context`` is a plain dict.
        """
        return bool(
            self._evaluate_single_transition(transition, context)["passes_conditions"]
        )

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
        evaluated = self._evaluate_individual_transitions(transitions, context)
        return [
            entry["transition"].target_state
            for entry in self._winning_entries(evaluated)
        ]

    def _evaluate_single_transition(
        self, transition: Transition, context: dict[str, Any]
    ) -> dict[str, Any]:
        """The result dict of one transition; one with no conditions passes."""
        evaluation_result: dict[str, Any] = {
            "transition": transition,
            "passes_conditions": True,
            "failed_conditions": [],
        }

        if transition.conditions:
            condition_results = self._evaluate_transition_conditions(
                transition.conditions, context
            )

            evaluation_result["passes_conditions"] = condition_results["all_pass"]
            evaluation_result["failed_conditions"] = condition_results["failed"]
        return evaluation_result

    def _evaluate_transition_conditions(
        self, conditions: list[TransitionCondition], context: dict[str, Any]
    ) -> dict[str, Any]:
        """``{"all_pass": bool, "failed": [descriptions]}`` over *conditions*.

        Conditions run in ``evaluation_priority`` order; one that raises does not pass.
        """
        result: dict[str, Any] = {"all_pass": True, "failed": []}

        sorted_conditions = sorted(conditions, key=lambda c: c.evaluation_priority)

        for condition in sorted_conditions:
            try:
                condition_passes = self._evaluate_single_condition(condition, context)

                if not condition_passes:
                    result["all_pass"] = False
                    result["failed"].append(condition.description)

                    # Early exit if strict matching is enabled
                    if self.config.strict_condition_matching:
                        break

            except Exception as e:
                result["all_pass"] = False
                result["failed"].append(f"{condition.description} (error: {e!s})")
                logger.warning(f"Condition evaluation error: {e}")

                if self.config.strict_condition_matching:
                    break

        return result

    def _evaluate_single_condition(
        self, condition: TransitionCondition, context: dict[str, Any]
    ) -> bool:
        """Whether one condition passes: its required keys are present and its logic is truthy.

        A logic error is logged and does not pass.
        """
        if condition.requires_context_keys:
            missing_keys = [
                key
                for key in condition.requires_context_keys
                if is_missing(context, key)
            ]

            if missing_keys:
                if self.config.detailed_logging:
                    logger.debug(f"Condition failed: missing keys {missing_keys}")
                return False

        if condition.logic:
            try:
                passed = bool(evaluate_logic(condition.logic, context))
                if self.config.detailed_logging:
                    # The raw result may be a context value (a bare ``var`` gate):
                    # log the verdict only.
                    logger.debug(
                        f"JsonLogic evaluation: {passed} for {condition.description}"
                    )
                return passed
            except Exception as e:
                logger.warning(
                    f"JsonLogic evaluation failed for condition '{condition.description}': {e}"
                )
                return False

        # If no logic specified, condition passes if required keys are present
        return True

    def _determine_evaluation_result(
        self,
        evaluated: list[dict[str, Any]],
        current_state: State,
    ) -> TransitionEvaluation:
        """The outcome of the dicts of ``_evaluate_individual_transitions``."""
        tied = self._winning_entries(evaluated)
        if not tied:
            return self._create_blocked_result(evaluated, current_state)
        if len(tied) == 1:
            return self._create_deterministic_result(tied[0])

        return self._create_ambiguous_result(tied)

    @staticmethod
    def _winning_entries(evaluated: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The one ranking: the passing entries at the lowest priority, one per target.

        Empty is BLOCKED, one entry DETERMINISTIC, two or more AMBIGUOUS. Do not
        copy it: a copy with another comparison would let the loader certify what
        the runtime then routes differently.
        """
        passing_transitions = [
            entry for entry in evaluated if entry["passes_conditions"]
        ]
        if not passing_transitions:
            return []

        # Priority is decisive: never rank by confidence or offer higher-priority-value transitions to the classifier.
        lowest = min(entry["transition"].priority for entry in passing_transitions)
        tied = [
            entry
            for entry in passing_transitions
            if entry["transition"].priority == lowest
        ]
        # Tied transitions to the same target are one candidate, collapsed by target in definition order; never hand the duplicates to the classifier.
        first_per_target: dict[str, dict[str, Any]] = {}
        for entry in tied:
            first_per_target.setdefault(entry["transition"].target_state, entry)
        return list(first_per_target.values())

    def _create_deterministic_result(
        self, winner: dict[str, Any]
    ) -> TransitionEvaluation:
        """Create result for deterministic transition selection."""
        logger.debug(
            f"Deterministic transition selected: {winner['transition'].target_state}"
        )

        return TransitionEvaluation(
            result_type=TransitionEvaluationResult.DETERMINISTIC,
            deterministic_transition=winner["transition"].target_state,
        )

    def _create_ambiguous_result(
        self, passing_transitions: list[dict[str, Any]]
    ) -> TransitionEvaluation:
        """Create the result for a tie: the classifier chooses among its options."""
        logger.debug(
            f"Ambiguous transitions detected: {len(passing_transitions)} options"
        )

        options = []
        for entry in passing_transitions:
            transition = entry["transition"]

            description = transition.llm_description or transition.description

            options.append(
                TransitionOption(
                    target_state=transition.target_state,
                    description=description,
                    priority=transition.priority,
                )
            )

        return TransitionEvaluation(
            result_type=TransitionEvaluationResult.AMBIGUOUS,
            available_options=options,
        )

    def _create_blocked_result(
        self, all_transitions: list[dict[str, Any]], current_state: State
    ) -> TransitionEvaluation:
        """Create result for blocked transitions (no valid options)."""
        logger.warning(f"No valid transitions from state: {current_state.id}")

        blocked_reasons = []
        for entry in all_transitions:
            if entry["failed_conditions"]:
                blocked_reasons.extend(entry["failed_conditions"])

        reason_summary = (
            "; ".join(blocked_reasons) if blocked_reasons else "No conditions satisfied"
        )

        return TransitionEvaluation(
            result_type=TransitionEvaluationResult.BLOCKED,
            blocked_reason=reason_summary,
        )
