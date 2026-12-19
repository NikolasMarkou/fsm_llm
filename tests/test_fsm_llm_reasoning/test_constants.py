"""
Unit tests for reasoning engine constants.
"""

from __future__ import annotations

import pytest

from fsm_llm.reasoning.constants import (
    Defaults,
    ReasoningType,
    solve_step_budget,
)
from fsm_llm.reasoning.strategy_files import load_fsm


class TestReasoningType:
    """Test ReasoningType enum."""

    def test_invalid_value(self):
        with pytest.raises(ValueError):
            ReasoningType("nonexistent")


class TestOrchestratorStates:
    """Test OrchestratorStates constants."""


class TestDefaults:
    """Test Defaults configuration values."""

    def test_values(self):
        assert Defaults.MAX_RETRIES == 3
        assert Defaults.MIN_SOLUTION_LENGTH == 20

    def test_solve_steps_budget_is_cumulative(self):
        """D-013: orchestrator steps, one classifier run and one full strategy run per
        attempt. The two budgets are the ``call.max_steps`` of the orchestrator file and
        ``solve_step_budget`` derives the total (plan baa37f40 D-032)."""
        states = load_fsm("orchestrator")["states"]
        strategy = states["execute_reasoning"]["call"]["max_steps"]
        classifier = states["classify"]["call"]["max_steps"]
        assert not hasattr(Defaults, "MAX_SOLVE_STEPS")
        assert solve_step_budget(strategy, classifier) == (
            Defaults.MAX_TOTAL_STEPS
            + classifier
            + (Defaults.MAX_RETRIES + 1) * strategy
        )
        assert solve_step_budget(strategy, classifier) == 180


class TestHandlerOnlyKeys:
    """D-054 of plan 944e2692: the orchestrator's handler-owned keys."""


class TestErrorMessages:
    """Test error message templates."""


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestMagicNumberConstants:
    """F-011: Magic numbers should be in Defaults, not hardcoded."""
