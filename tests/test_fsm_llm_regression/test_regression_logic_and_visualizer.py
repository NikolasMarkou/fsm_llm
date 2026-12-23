"""Regression tests for plan 7 verified bugs in fsm_llm."""

from unittest.mock import MagicMock

import pytest

from fsm_llm.core.expressions import evaluate_logic

# ── VB1: AND([]) returns False instead of True ────


class TestAndEmptyArray:
    """VB1: {"and": []} should return True (vacuous truth)."""

    def test_and_empty_returns_true(self):
        """Empty AND should return True (all elements of empty set satisfy condition)."""
        result = evaluate_logic({"and": []})
        assert result is True

    def test_or_empty_returns_false(self):
        """Empty OR should return False (no elements of empty set satisfy condition)."""
        result = evaluate_logic({"or": []})
        assert result is False

    def test_and_single_truthy(self):
        """AND with single truthy value returns that value."""
        assert evaluate_logic({"and": [42]}) == 42

    def test_and_single_falsy(self):
        """AND with single falsy value returns that value."""
        assert evaluate_logic({"and": [0]}) == 0


# ── VB2: Visualizer box lines not truncated ────


# ── VB3: START_CONVERSATION handler failure leaks instance ────


class TestStartConversationHandlerCleanup:
    """VB3: If START_CONVERSATION handler raises with handler_error_mode='raise', instance should be cleaned up."""

    def test_handler_failure_cleans_up_instance(self):
        """When START_CONVERSATION handler fails (handler_error_mode=raise), instance must not leak."""
        from fsm_llm.core.definitions import FSMDefinition
        from fsm_llm.engine.fsm.manager import FSMManager
        from fsm_llm.handlers import HandlerSystem, HandlerTiming, create_handler

        fsm_def = FSMDefinition(
            name="test",
            description="Test FSM",
            initial_state="start",
            states={
                "start": {
                    "id": "start",
                    "description": "Start",
                    "purpose": "Begin",
                    "transitions": [
                        {"target_state": "end", "description": "Go to end"}
                    ],
                },
                "end": {
                    "id": "end",
                    "description": "End",
                    "purpose": "Finish",
                    "transitions": [],
                },
            },
        )

        handler_system = HandlerSystem(handler_error_mode="raise")
        handler = (
            create_handler("failing_handler")
            .at(HandlerTiming.START_CONVERSATION)
            .do(lambda ctx: (_ for _ in ()).throw(RuntimeError("handler failed")))
        )
        handler_system.register_handler(handler)

        manager = FSMManager(
            fsm_loader=lambda fid: fsm_def,
            llm_interface=MagicMock(),
            handler_system=handler_system,
        )

        # Should raise, and instance should NOT be left in manager.instances
        with pytest.raises(Exception):
            manager.start_conversation("test_fsm")

        assert len(manager.instances) == 0, (
            "Instance leaked after START_CONVERSATION handler failure"
        )


# ── VB4: Early termination skips higher-priority transitions ────


class TestEarlyTerminationRemoved:
    """VB4: early_termination config should be removed from TransitionEvaluatorConfig."""

    def test_all_transitions_evaluated(self):
        """All transitions should be evaluated regardless of confidence."""
        from fsm_llm.core.definitions import (
            FSMContext,
            State,
            Transition,
            TransitionCondition,
        )
        from fsm_llm.core.transition_evaluator import TransitionEvaluator

        # Create a state with 2 transitions, all with conditions that pass.
        # Distinct priorities: the unique lowest value wins (D-003).
        state = State(
            id="test_state",
            description="Test",
            purpose="Test all transitions evaluated",
            transitions=[
                Transition(
                    target_state="low_priority",
                    description="Low priority",
                    priority=500,
                    conditions=[
                        TransitionCondition(
                            description="Always true",
                            logic={"==": [1, 1]},
                        )
                    ],
                ),
                Transition(
                    target_state="high_priority",
                    description="High priority",
                    priority=10,
                    conditions=[
                        TransitionCondition(
                            description="Always true",
                            logic={"==": [1, 1]},
                        )
                    ],
                ),
            ],
        )

        evaluator = TransitionEvaluator()
        context = FSMContext()

        result = evaluator.evaluate_transitions(state, context)

        # The high_priority transition (priority=10) should win since both pass
        # and priority 10 < 200, so it should be deterministic
        assert result.deterministic_transition == "high_priority"
