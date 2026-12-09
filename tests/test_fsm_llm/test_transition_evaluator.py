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
        purpose=f"Purpose of {state_id}",
        extraction_instructions="Extract data",
        response_instructions="Respond",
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


class TestTransitionEvaluatorConfig:
    """Test configuration defaults and customisation."""

    def test_default_config(self):
        config = TransitionEvaluatorConfig()
        assert config.strict_condition_matching is True
        assert config.detailed_logging is False

    def test_custom_config(self):
        config = TransitionEvaluatorConfig(
            strict_condition_matching=False,
            detailed_logging=True,
        )
        assert config.strict_condition_matching is False
        assert config.detailed_logging is True


class TestDeterministicTransitions:
    """Single clear winner should yield DETERMINISTIC."""

    def test_single_transition_no_conditions(self):
        """One transition with no conditions -> DETERMINISTIC."""
        evaluator = TransitionEvaluator()
        state = _make_state("start", [_make_transition("end", priority=100)])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "end"

    def test_single_transition_with_passing_condition(self):
        """Transition with satisfied condition -> DETERMINISTIC."""
        cond = _make_condition(
            description="name exists",
            logic={"==": [{"var": "name"}, "Alice"]},
            requires_keys=["name"],
        )
        evaluator = TransitionEvaluator()
        state = _make_state("start", [_make_transition("end", conditions=[cond])])
        result = evaluator.evaluate_transitions(state, _make_context({"name": "Alice"}))

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "end"

    def test_clear_winner_by_priority(self):
        """Two passing transitions, unique lowest priority -> DETERMINISTIC."""
        cond = _make_condition(logic={"==": [{"var": "x"}, 1]}, requires_keys=["x"])
        t1 = _make_transition("win", priority=100, conditions=[cond])
        t2 = _make_transition("lose", priority=500)
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t1, t2])
        result = evaluator.evaluate_transitions(state, _make_context({"x": 1}))

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "win"

    def test_priority_determines_winner_with_large_gap(self):
        """Two unconditioned transitions with large priority gap -> DETERMINISTIC."""
        t1 = _make_transition("first", priority=100)
        t2 = _make_transition("second", priority=900)
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t1, t2])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "first"


class TestAmbiguousTransitions:
    """Two or more passing transitions tied at the lowest priority -> AMBIGUOUS."""

    def test_ambiguous_same_priority(self):
        """Two transitions with same priority and no distinguishing conditions."""
        t1 = _make_transition("a", priority=100)
        t2 = _make_transition("b", priority=100)
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t1, t2])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.AMBIGUOUS
        assert len(result.available_options) == 2
        targets = {opt.target_state for opt in result.available_options}
        assert targets == {"a", "b"}

    def test_close_priorities_are_deterministic(self):
        """A2 (D-003): close but different priorities never go AMBIGUOUS; the
        unique lowest priority wins."""
        t1 = _make_transition("a", priority=100)
        t2 = _make_transition("b", priority=110)
        evaluator = TransitionEvaluator(TransitionEvaluatorConfig())
        state = _make_state("start", [t1, t2])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "a"

    def test_ambiguous_options_use_llm_description(self):
        """Ambiguous options should prefer llm_description when available."""
        t1 = _make_transition(
            "a", priority=100, description="regular", llm_description="LLM desc A"
        )
        t2 = _make_transition("b", priority=100, description="regular")
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t1, t2])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.AMBIGUOUS
        descriptions = {opt.description for opt in result.available_options}
        assert "LLM desc A" in descriptions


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

    def test_condition_without_logic_passes_if_keys_present(self):
        """Condition with no logic should pass if required keys exist."""
        cond = _make_condition(requires_keys=["name"])
        t = _make_transition("next", conditions=[cond])
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t])
        result = evaluator.evaluate_transitions(state, _make_context({"name": "test"}))

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC

    def test_condition_with_nested_var(self):
        """JsonLogic with nested variable access."""
        cond = _make_condition(logic={"==": [{"var": "user.age"}, 25]})
        t = _make_transition("next", conditions=[cond])
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t])
        result = evaluator.evaluate_transitions(
            state, _make_context({"user": {"age": 25}})
        )

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC

    def test_strict_condition_matching_early_exit(self):
        """Strict mode should stop evaluating on first failure."""
        cond1 = _make_condition(
            description="always fails", requires_keys=["nonexistent"], priority=0
        )
        cond2 = _make_condition(description="always passes", priority=1)
        t = _make_transition("next", conditions=[cond1, cond2])
        evaluator = TransitionEvaluator(
            TransitionEvaluatorConfig(strict_condition_matching=True)
        )
        state = _make_state("start", [t])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.BLOCKED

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

    def test_lower_priority_value_wins(self):
        """Lower priority value wins, and scores are ordered by priority."""
        evaluator = TransitionEvaluator()
        t_high = _make_transition("high", priority=100)
        t_low = _make_transition("low", priority=500)
        state = _make_state("start", [t_low, t_high])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.deterministic_transition == "high"
        scores = evaluator._evaluate_individual_transitions([t_low, t_high], {})
        assert [s["transition"].target_state for s in scores] == ["high", "low"]

    def test_condition_count_does_not_beat_priority(self):
        """A2 (D-003): a conditioned transition does not outrank a lower priority
        value; the lower priority value wins.
        """
        cond = _make_condition(logic={"==": [{"var": "x"}, 1]}, requires_keys=["x"])
        t_with_cond = _make_transition("conditioned", priority=500, conditions=[cond])
        evaluator = TransitionEvaluator()

        t_plain_first = _make_transition("plain", priority=100)
        state = _make_state("start", [t_with_cond, t_plain_first])
        result = evaluator.evaluate_transitions(state, _make_context({"x": 1}))
        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "plain"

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

    def test_extracted_data_merged_into_context(self):
        """Extracted data should be available during condition evaluation."""
        cond = _make_condition(
            logic={"==": [{"var": "extracted_key"}, "yes"]},
            requires_keys=["extracted_key"],
        )
        t = _make_transition("next", conditions=[cond])
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t])
        result = evaluator.evaluate_transitions(
            state, _make_context(), extracted_data={"extracted_key": "yes"}
        )

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "next"

    def test_detailed_logging_mode(self):
        """Detailed logging mode should not change evaluation results."""
        config = TransitionEvaluatorConfig(detailed_logging=True)
        evaluator = TransitionEvaluator(config)
        t = _make_transition("next", priority=100)
        state = _make_state("start", [t])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC

    def test_detailed_logging_never_logs_a_raw_gate_result(self):
        """A bare ``var`` gate returns the context value: only the verdict is logged."""
        from loguru import logger

        lines: list[str] = []
        logger.enable("fsm_llm")
        sink = logger.add(lines.append, level="DEBUG", format="{level} {message}")
        try:
            evaluator = TransitionEvaluator(
                TransitionEvaluatorConfig(detailed_logging=True)
            )
            gate = _make_condition("has token", logic={"var": "api_token"})
            state = _make_state("start", [_make_transition("next", conditions=[gate])])
            result = evaluator.evaluate_transitions(
                state, _make_context({"api_token": "tok-LEAK-GATE"})
            )
        finally:
            logger.remove(sink)
            logger.disable("fsm_llm")

        log = "".join(lines)
        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert "JsonLogic evaluation: True for has token" in log
        assert "tok-LEAK-GATE" not in log

    def test_wide_priority_gap_is_deterministic(self):
        """A2 (D-003): the unique lowest priority wins, whatever the gap."""
        evaluator = TransitionEvaluator(TransitionEvaluatorConfig())
        t1 = _make_transition("a", priority=100)
        t2 = _make_transition("b", priority=150)
        state = _make_state("start", [t1, t2])
        result = evaluator.evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "a"


class TestWorkingContextPreparation:
    """Test context merging for evaluation."""

    def test_extracted_data_overrides_existing_context(self):
        """Extracted data should override existing context values."""
        cond = _make_condition(
            logic={"==": [{"var": "status"}, "updated"]}, requires_keys=["status"]
        )
        t = _make_transition("next", conditions=[cond])
        evaluator = TransitionEvaluator()
        state = _make_state("start", [t])
        result = evaluator.evaluate_transitions(
            state,
            _make_context({"status": "old"}),
            extracted_data={"status": "updated"},
        )

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC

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

    def test_two_same_target_transitions_are_deterministic(self):
        state = _make_state(
            "start", [_make_transition("done"), _make_transition("done")]
        )
        result = TransitionEvaluator().evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "done"

    def test_mixed_tie_offers_one_option_per_target_in_definition_order(self):
        state = _make_state(
            "start",
            [
                _make_transition("done", description="first done"),
                _make_transition("other"),
                _make_transition("done", description="second done"),
            ],
        )
        result = TransitionEvaluator().evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.AMBIGUOUS
        assert [o.target_state for o in result.available_options] == ["done", "other"]
        assert result.available_options[0].description == "first done"

    def test_lower_priority_value_still_wins_over_a_same_target_group(self):
        state = _make_state(
            "start",
            [
                _make_transition("done"),
                _make_transition("done"),
                _make_transition("other", priority=50),
            ],
        )
        result = TransitionEvaluator().evaluate_transitions(state, _make_context())

        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "other"

    def test_only_passing_same_target_transitions_collapse(self):
        failing = _make_condition(logic={"==": [{"var": "k"}, "no"]})
        state = _make_state(
            "start",
            [
                _make_transition("done"),
                _make_transition("done", conditions=[failing]),
                _make_transition("other"),
            ],
        )
        result = TransitionEvaluator().evaluate_transitions(
            state, _make_context({"k": "yes"})
        )

        assert result.result_type == TransitionEvaluationResult.AMBIGUOUS
        assert [o.target_state for o in result.available_options] == ["done", "other"]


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

    def test_a2_unconditioned_priorities_0_and_200_still_deterministic_to_lower(
        self,
    ):
        result = _a2_evaluate(
            [
                Transition(target_state="late", description="late", priority=200),
                Transition(target_state="early", description="early", priority=0),
            ]
        )
        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "early"

    def test_a2_priorities_100_and_150_deterministic_not_ambiguous(self):
        result = _a2_evaluate(
            [
                Transition(target_state="b", description="b", priority=150),
                Transition(target_state="a", description="a", priority=100),
            ]
        )
        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "a"

    def test_a2_condition_count_cannot_invert_priority(self):
        result = _a2_evaluate(
            [
                Transition(
                    target_state="rich",
                    description="five conditions",
                    priority=850,
                    conditions=_a2_conditions(5),
                ),
                Transition(
                    target_state="lean",
                    description="one condition",
                    priority=800,
                    conditions=_a2_conditions(1),
                ),
            ],
            data={"x": 1},
        )
        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "lean"

    def test_a2_tie_at_lowest_is_ambiguous_with_only_tied_candidates(self):
        result = _a2_evaluate(
            [
                Transition(target_state="a", description="a", priority=100),
                Transition(target_state="c", description="c", priority=300),
                Transition(target_state="b", description="b", priority=100),
            ]
        )
        assert result.result_type == TransitionEvaluationResult.AMBIGUOUS
        assert [o.target_state for o in result.available_options] == ["a", "b"]

    def test_a2_priority_rule_has_no_threshold_config(self):
        # The former no-op thresholds are gone (plan 07ad3f8c D-038).
        with pytest.raises(TypeError):
            TransitionEvaluatorConfig(ambiguity_threshold=0.9)
        with pytest.raises(TypeError):
            TransitionEvaluatorConfig(minimum_confidence=0.99)
        close = [
            Transition(target_state="a", description="a", priority=100),
            Transition(target_state="b", description="b", priority=110),
        ]
        result = _a2_evaluate(close, config=TransitionEvaluatorConfig())
        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        assert result.deterministic_transition == "a"
        tied = [
            Transition(target_state="a", description="a", priority=100),
            Transition(target_state="b", description="b", priority=100),
        ]
        result = _a2_evaluate(tied, config=TransitionEvaluatorConfig())
        assert result.result_type == TransitionEvaluationResult.AMBIGUOUS


def _step10_state(priorities: list[int], passing: list[bool]) -> State:
    return State(
        id="s",
        description="d",
        purpose="p",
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


class TestStep10ConfidenceRemoved:
    @pytest.mark.parametrize(
        "name",
        [
            "MIN_BASE_CONFIDENCE",
            "PRIORITY_SCALING_DIVISOR",
            "CONDITION_SUCCESS_RATE_BOOST",
        ],
    )
    def test_confidence_constants_are_gone(self, name):
        from fsm_llm import constants

        assert not hasattr(constants, name)

    def test_transition_evaluation_has_no_confidence_field(self):
        from fsm_llm.core.definitions import TransitionEvaluation

        assert "confidence" not in TransitionEvaluation.model_fields
        ev = _step10_evaluate(_step10_state([100], [True]))
        assert not hasattr(ev, "confidence")
        assert "confidence" not in ev.model_dump()

    def test_per_transition_scores_carry_no_confidence(self):
        from fsm_llm.core.transition_evaluator import TransitionEvaluator

        evaluator = TransitionEvaluator()
        state = _step10_state([100, 200], [True, False])
        scores = evaluator._evaluate_individual_transitions(
            state.transitions, {"go": True}
        )
        assert all("confidence" not in s for s in scores)
        cond = evaluator._evaluate_transition_conditions(
            state.transitions[0].conditions, {"go": True}
        )
        assert "confidence_factor" not in cond

    def test_priority_outcomes_unchanged(self):
        from fsm_llm.core.definitions import TransitionEvaluationResult as R

        det = _step10_evaluate(_step10_state([200, 100], [True, True]))
        assert det.result_type == R.DETERMINISTIC
        assert det.deterministic_transition == "t1"
        amb = _step10_evaluate(_step10_state([100, 100, 300], [True, True, True]))
        assert amb.result_type == R.AMBIGUOUS
        assert [o.target_state for o in amb.available_options] == ["t0", "t1"]
        blocked = _step10_evaluate(_step10_state([100], [False]))
        assert blocked.result_type == R.BLOCKED
        assert blocked.blocked_reason == "c0"
