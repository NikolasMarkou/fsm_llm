"""
Transition Evaluator Module for FSM-LLM: Intelligent State Transition Resolution.

This module implements the core transition evaluation logic for the FSM-LLM
architecture. It serves as the decision engine that determines whether state transitions can
be resolved deterministically based on context and conditions, or whether a tie needs the
classifier to choose.

Architecture Role
-----------------
The TransitionEvaluator is a critical component of the 2-pass processing model:

**Pass 1 (Analysis & Evaluation)**: Data extraction, context preparation, and
this module determines transition feasibility
**Pass 2 (Generation)**: Response generation based on evaluation results

This separation allows for:
- More efficient processing by avoiding unnecessary LLM calls
- Consistent transition logic independent of LLM interpretation
- Better debugging and validation of transition decisions
- Improved conversation flow predictability

Evaluation Outcomes
-------------------
The evaluator produces three distinct outcomes:

1. **DETERMINISTIC**: Single clear transition path identified
   - All conditions satisfied for target transition
   - Among the transitions whose conditions pass, the one with the unique
     lowest ``priority`` value wins outright. The gap between priorities and
     the number of conditions play no part.
   - Results in immediate transition without LLM consultation

2. **AMBIGUOUS**: Multiple valid transition paths detected
   - Two or more passing transitions share the lowest ``priority`` value
   - Only a tie at the lowest priority reaches the LLM classifier, which
     selects among the tied transitions (one candidate per distinct target); a
     transition with a higher priority value can never beat a lower one

3. **BLOCKED**: No valid transition paths available
   - All transitions fail their required conditions
   - Context lacks necessary data for any path
   - May trigger error handling or user clarification prompts

No confidence is computed: ranking is by ``priority`` alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fsm_llm.constants import CONTEXT_KEY_VISITS
from fsm_llm.logging import logger

# --------------------------------------------------------------
# local imports
# --------------------------------------------------------------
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

# --------------------------------------------------------------
# Evaluation Configuration
# --------------------------------------------------------------


@dataclass
class TransitionEvaluatorConfig:
    """Configuration for transition evaluation behavior."""

    # DECISION plan-2026-09-30T062855-07ad3f8c/D-038: the no-op fields
    # ``ambiguity_threshold``, ``minimum_confidence`` and
    # ``evidence_conditions_normalizer`` are removed (passing one is a
    # TypeError). Ranking is by ``priority`` alone. Do NOT add them back as
    # accepted-and-ignored fields or behind a warning. Supersedes the "do NOT
    # delete" notes of plan-2026-09-21T203800-8a03483a/D-003 and
    # plan-2026-09-22T080837-8b258a25/D-013.

    # DECISION plan-2026-09-21T203800-8a03483a/D-018 (B13): diagnostics only.
    # A transition passes only if ALL its conditions pass, whatever this flag
    # says; it never changes the outcome. True stops at the first failing
    # condition, False evaluates the rest so ``failed_conditions`` and the
    # notes list every failure. Do NOT invent a "non-strict" outcome (some
    # conditions may fail) and do NOT delete the field: callers pass it.
    strict_condition_matching: bool = True

    # Debugging
    detailed_logging: bool = False  # Enable detailed evaluation logging


# --------------------------------------------------------------
# Transition Evaluator
# --------------------------------------------------------------


class TransitionEvaluator:
    """
    Evaluates state transitions to determine if they can be resolved deterministically.

    This class implements the core logic for the 2-pass architecture's second pass,
    deciding whether transitions can be handled automatically or need LLM assistance.
    """

    def __init__(self, config: TransitionEvaluatorConfig | None = None):
        """Initialize transition evaluator with configuration."""
        self.config = config or TransitionEvaluatorConfig()
        logger.debug(f"TransitionEvaluator initialized with config: {self.config}")

    def evaluate_transitions(
        self,
        current_state: State,
        context: FSMContext,
        extracted_data: dict[str, Any] | None = None,
    ) -> TransitionEvaluation:
        """
        Evaluate all possible transitions from current state.

        Args:
            current_state: Current state definition
            context: Current FSM context
            extracted_data: Optional data overlaid on the context. The
                pipeline does NOT pass it: it commits the extraction first and
                runs the CONTEXT_UPDATE handlers, so ``context`` already holds
                what the gate must decide on (a handler's overwrite or delete
                included). Pass it only for data not yet in ``context``.

        Returns:
            TransitionEvaluation with result and recommendations
        """
        logger.debug(f"Evaluating transitions from state: {current_state.id}")

        try:
            # Merge extracted data into working context
            working_context = self._prepare_working_context(context, extracted_data)

            # Evaluate each transition
            evaluated = self._evaluate_individual_transitions(
                current_state.transitions, working_context
            )

            # Determine evaluation result
            return self._determine_evaluation_result(evaluated, current_state)

        except Exception as e:
            error_msg = f"Error evaluating transitions from {current_state.id}: {e!s}"
            logger.error(error_msg)
            raise TransitionEvaluationError(error_msg) from e

    def _prepare_working_context(
        self, context: FSMContext, extracted_data: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """
        Prepare working context for transition evaluation.

        Non-hidden WorkingMemory buffers, overlaid by ``context.data`` (data
        wins), overlaid by newly extracted data (an extracted ``None`` never
        overwrites a stored value).
        """
        # DECISION plan-2026-09-21T203800-8a03483a/D-008: start from
        # context.get_merged_data(), NOT context.data.copy(): a WorkingMemory
        # value may gate a transition, but never override context.data.
        working_context = context.get_merged_data()
        # The visit counter (schema 5.0): `visits.<state_id>` reads the count kept under the
        # internal key `_visits`, 0 for a state never entered. The overlay always wins over a
        # context key of that name (`visits` is a reserved name) and is never stored.
        working_context[CONTEXT_KEY_VISITS] = visit_overlay(working_context)

        if extracted_data:
            # Log context updates
            if self.config.detailed_logging:
                logger.debug(f"Merging extracted data: {list(extracted_data.keys())}")

            # DECISION plan-2026-09-21T203800-8a03483a/D-013: an extracted None
            # means "the model said nothing about this key this turn", not
            # "delete it". Do NOT let it overwrite a stored value (the commit
            # path, clean_context_keys, drops None too, so the gate and the
            # stored context would otherwise disagree).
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
        """
        Evaluate each transition individually, in priority order.

        Returns:
            One dict per transition (``transition``, ``passes_conditions``,
            ``failed_conditions``), sorted by ``priority`` (ties keep
            definition order).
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

        # Rank by priority only; the sort is stable, so ties keep definition
        # order (D-003).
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

        The one definition of "passes" (the evaluator ranks with the same
        call); ``FSMDefinition`` uses it at load time to run a synthesize
        state's edges on sample results. ``context`` is a plain dict.
        """
        return bool(
            self._evaluate_single_transition(transition, context)["passes_conditions"]
        )

    def winning_targets(
        self, transitions: list[Transition], context: dict[str, Any]
    ) -> list[str]:
        """The targets that win ``transitions`` on ``context``, in definition order.

        Interface contract: *transitions* is a list of ``Transition``, *context*
        a plain dict (as for ``transition_passes``). Returns the distinct
        targets of the passing transitions at the lowest ``priority`` number:
        ``[]`` is BLOCKED, one target is DETERMINISTIC, two or more is
        AMBIGUOUS (what ``evaluate_transitions`` would send to the classifier).
        It runs the ranking ``evaluate_transitions`` runs, over the same
        helper. Never raises on a loaded transition (a failing condition is a
        non-passing one). The loader uses it to require that the failure edge
        of a ``call`` or ``synthesize`` state wins outright.
        """
        evaluated = self._evaluate_individual_transitions(transitions, context)
        return [
            entry["transition"].target_state
            for entry in self._winning_entries(evaluated)
        ]

    def _evaluate_single_transition(
        self, transition: Transition, context: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Evaluate a single transition against current context.

        Returns:
            Dictionary with evaluation results and metadata
        """
        evaluation_result: dict[str, Any] = {
            "transition": transition,
            "passes_conditions": True,
            "failed_conditions": [],
        }

        # Evaluate conditions if present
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
        """
        Evaluate all conditions for a transition.

        Returns:
            Dictionary with condition evaluation results
        """
        result: dict[str, Any] = {"all_pass": True, "failed": []}

        # Sort conditions by evaluation priority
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
        """
        Evaluate a single transition condition.

        Returns:
            True if condition passes, False otherwise
        """
        # Check required context keys first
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

        # Evaluate JsonLogic if present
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
        """Determine the final evaluation result from the evaluated transitions.

        Among the passing transitions, the unique lowest ``priority`` value is DETERMINISTIC.
        Two or more tied at the lowest priority are AMBIGUOUS, and only that tied group becomes
        the classifier's candidate set. None passing is BLOCKED.

        Args:
            evaluated: The dicts of ``_evaluate_individual_transitions``
            current_state: Current state definition (names the blocked state)

        Returns:
            TransitionEvaluation with result and recommendations
        """
        tied = self._winning_entries(evaluated)
        if not tied:
            return self._create_blocked_result(evaluated, current_state)
        if len(tied) == 1:
            return self._create_deterministic_result(tied[0])

        return self._create_ambiguous_result(tied)

    @staticmethod
    def _winning_entries(evaluated: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The one ranking: the passing entries at the lowest priority, one per target.

        Empty when none passes (BLOCKED), one entry when the lowest priority
        has a single target (DETERMINISTIC), two or more for a tie
        (AMBIGUOUS). ``_determine_evaluation_result`` and ``winning_targets``
        both read it; do not copy it (a copy with another comparison would
        let the loader certify what the runtime then routes differently).
        """
        passing_transitions = [
            entry for entry in evaluated if entry["passes_conditions"]
        ]
        if not passing_transitions:
            return []

        # DECISION plan-2026-09-21T203800-8a03483a/D-003: priority is decisive.
        # Do NOT rank by confidence, compare confidence gaps against a
        # threshold, or offer higher-priority-value transitions
        # to the classifier: condition count and priority gaps once inverted
        # or blurred the documented "lower priority wins" rule (audit A2).
        lowest = min(entry["transition"].priority for entry in passing_transitions)
        tied = [
            entry
            for entry in passing_transitions
            if entry["transition"].priority == lowest
        ]
        # DECISION plan-2026-11-05T134105-5ed71cf2/D-006: tied transitions to
        # the SAME target are one candidate ("go to done if A or if B"), not
        # an ambiguity. Collapse by target in definition order (the first of
        # a group speaks for it); priority and ranking are untouched. Do NOT
        # hand the duplicates to the classifier: its schema needs unique
        # intent names and raised before the soft-fail `try`.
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

        # Create transition options for LLM evaluation
        options = []
        for entry in passing_transitions:
            transition = entry["transition"]

            # Use LLM-specific description if available, otherwise use regular description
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

        # Collect reasons for blocking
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
