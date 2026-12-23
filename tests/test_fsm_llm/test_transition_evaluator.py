"""
Dedicated unit tests for TransitionEvaluator.

Tests the core transition evaluation logic: DETERMINISTIC, AMBIGUOUS, and BLOCKED outcomes,
condition evaluation, priority ranking, and configuration.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.core.definitions import (
    FSMContext,
    State,
    Transition,
    TransitionCondition,
    TransitionEvaluation,
    TransitionEvaluationResult,
)
from fsm_llm.core.transition_evaluator import (
    TransitionEvaluator,
    TransitionEvaluatorConfig,
)
from tests.test_fsm_llm.support import _a2_state

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_condition(description="cond", logic=None, requires_keys=None, priority=0):
    return TransitionCondition(
        description=description,
        logic=logic,
        requires_context_keys=requires_keys or [],
        evaluation_priority=priority,
    )


def _make_transition(
    target, priority=100, conditions=None, description="", llm_description=None
):
    return Transition(
        target_state=target,
        description=description or f"Go to {target}",
        priority=priority,
        conditions=conditions or [],
        llm_description=llm_description,
    )


def _make_state(state_id, transitions=None):
    return State(
        id=state_id,
        description=f"State {state_id}",
        conversation={
            "purpose": f"Purpose of {state_id}",
            "extraction_instructions": "Extract data",
            "response_instructions": "Respond",
        },
        transitions=transitions or [],
    )


def _make_context(data=None):
    ctx = FSMContext()
    if data:
        ctx.data.update(data)
    return ctx


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDeterministicTransitions:
    """Single clear winner should yield DETERMINISTIC."""


class TestAmbiguousTransitions:
    """Two or more passing transitions tied at the lowest priority -> AMBIGUOUS."""


class TestBlockedTransitions:
    """All transitions fail -> BLOCKED."""

    def test_blocked_missing_required_key(self):
        """No transitions pass when required context key is missing."""
        cond = _make_condition(
            requires_keys=["missing_key"], logic={"==": [{"var": "missing_key"}, "x"]}
        )
        t = _make_transition("end", conditions=[cond])
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.BLOCKED
        assert result.blocked_reason

    def test_blocked_failing_logic(self):
        """Transition blocked by failing JsonLogic condition."""
        cond = _make_condition(
            logic={"==": [{"var": "x"}, "expected"]}, requires_keys=["x"]
        )
        t = _make_transition("end", conditions=[cond])
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t])
        result = evaluator.evaluate_transitions(state, _make_context({"x": "wrong"}))

        assert result.result_type == TransitionEvaluationResult.BLOCKED

    def test_blocked_no_transitions(self):
        """Terminal state with no transitions -> BLOCKED."""
        evaluator = TransitionEvaluator()
        state = _make_state("terminal", [])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.BLOCKED

    def test_blocked_reason_includes_failed_conditions(self):
        """Blocked reason should describe which conditions failed."""
        cond = _make_condition(
            description="user provided email", requires_keys=["email"]
        )
        t = _make_transition("next", conditions=[cond])
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.BLOCKED
        assert (
            "email" in result.blocked_reason.lower()
            or "user provided email" in result.blocked_reason
        )


class TestConditionEvaluation:
    """Test individual condition evaluation logic."""

    def test_multiple_conditions_all_must_pass(self):
        """All conditions must pass for transition to be valid."""
        cond1 = _make_condition(requires_keys=["a"])
        cond2 = _make_condition(requires_keys=["b"])
        t = _make_transition("next", conditions=[cond1, cond2])
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t])

        # Only one key -> BLOCKED
        result_partial = evaluator.evaluate_transitions(state, _make_context({"a": 1}))
        assert result_partial.result_type == TransitionEvaluationResult.BLOCKED

        # Both keys -> DETERMINISTIC
        result_full = evaluator.evaluate_transitions(
            state, _make_context({"a": 1, "b": 2})
        )
        assert result_full.result_type == TransitionEvaluationResult.DETERMINISTIC


class TestPriorityRanking:
    """Priority alone ranks passing transitions (D-003); no confidence score."""

    def test_failed_condition_never_wins(self):
        """A transition whose condition fails loses even with a lower priority."""
        cond = _make_condition(requires_keys=["missing"])
        t_fail = _make_transition("fail", priority=100, conditions=[cond])
        t_pass = _make_transition("pass", priority=500)
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t_fail, t_pass])
        result = evaluator.evaluate_transitions(state, _make_context())

        # The failing condition transition should lose to the plain one
        assert result.deterministic_transition == "pass"


class TestEdgeCases:
    """Edge cases and error handling."""

    def test_evaluation_error_in_condition_continues(self):
        """A condition that RAISES at evaluation time must not crash the evaluator.

        H8 now rejects an unknown operator at LOAD time (a `TransitionCondition`
        with `{"invalid_op": ...}` can no longer be constructed), so this
        resilience contract is exercised with an allow-listed operator that still
        raises at runtime: a taken-branch div-by-zero raises
        `TransitionEvaluationError`, which the evaluator must catch gracefully.
        """
        cond = _make_condition(logic={"<": [{"/": [1, 0]}, 5]})
        t = _make_transition("next", conditions=[cond])
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t])
        # Should not raise - evaluator gracefully handles errors
        result = evaluator.evaluate_transitions(state, _make_context())
        assert result.result_type in (
            TransitionEvaluationResult.BLOCKED,
            TransitionEvaluationResult.DETERMINISTIC,
        )

    def test_empty_context(self):
        """Evaluator should work with empty context."""
        t = _make_transition("next", priority=100)
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC


class TestWorkingContextPreparation:
    """Test context merging for evaluation."""

    def test_none_extracted_data(self):
        """None extracted_data should not cause errors."""
        t = _make_transition("next")
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t])
        result = evaluator.evaluate_transitions(
            state, _make_context(), extracted_data=None
        )

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC


class TestSameTargetTies:
    """Two passing transitions to one target at one priority are one
    candidate, not an ambiguity (F-DV-01). Priority stays decisive."""


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def _a2_evaluate(
    transitions: list[Transition],
    data: dict[str, Any] | None = None,
    config: TransitionEvaluatorConfig | None = None,
) -> TransitionEvaluation:
    context = FSMContext()
    context.data.update(data or {})
    return TransitionEvaluator(config).evaluate_transitions(
        _a2_state(transitions), context
    )


def _a2_conditions(count: int) -> list[TransitionCondition]:
    return [
        TransitionCondition(
            description=f"x is set ({i})",
            requires_context_keys=["x"],
            logic={"==": [{"var": "x"}, 1]},
        )
        for i in range(count)
    ]


class TestStep02A2:
    """A2: among passing transitions the unique lowest priority wins outright."""


def _step10_state(priorities: list[int], passing: list[bool]) -> State:
    return State(
        id="s",
        description="d",
        conversation={
            "purpose": "p",
        },
        transitions=[
            Transition(
                target_state=f"t{i}",
                description=f"to t{i}",
                priority=priority,
                conditions=[
                    TransitionCondition(
                        description=f"c{i}",
                        logic={"==": [{"var": "go"}, ok]},
                    )
                ],
            )
            for i, (priority, ok) in enumerate(zip(priorities, passing, strict=True))
        ],
    )


def _step10_evaluate(state: State, config: Any = None) -> Any:
    from fsm_llm.core.definitions import FSMContext
    from fsm_llm.core.transition_evaluator import TransitionEvaluator

    return TransitionEvaluator(config).evaluate_transitions(
        state, FSMContext(data={"go": True})
    )
