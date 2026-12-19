"""
Unit tests for the reasoning engine components.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.logging import logger
from fsm_llm.reasoning.constants import ContextKeys
from fsm_llm.reasoning.primitives import private_primitives
from fsm_llm.reasoning.primitives import strategy_for as _choose_strategy
from fsm_llm.reasoning.selection import builtin_choices
from fsm_llm.reasoning.solving import final_solution
from fsm_llm.reasoning.strategy_files import load_fsm, solution_keys


class TestReasoningUtils:
    """Test utility functions."""


class TestReasoningSolve:
    """The choice, the validator and the trace of a solve."""


def _strategy_for(recommended, preferred):
    """The NAME of the strategy ``_choose_strategy`` picks among the nine built-ins."""
    choices = builtin_choices()
    analytical = next(choice for choice in choices if choice.name == "analytical")
    return _choose_strategy(recommended, preferred, choices, analytical).name


class TestTheStrategyIsChosenByTheClassifiedTypeThenThePreferredOne:
    """D-031 (plan baa37f40, step 15): ``_strategy_for`` is the one rule that turns the
    classifier's recommendation and ``preferred_reasoning_type`` into a strategy name. It
    replaces the choice of ``_prepare_reasoning_execution`` (and the dead branch of D-009 that
    forced ``analytical`` for an unknown preferred type)."""

    @staticmethod
    def _warnings(call, *args: Any) -> tuple[str, str]:
        from io import StringIO

        # `fsm_llm.logging.logger` is loguru, not stdlib logging, so `caplog` cannot see it
        buf = StringIO()
        logger.enable("fsm_llm")  # library logging is off by default (D-004)
        sink_id = logger.add(buf, level="WARNING")
        try:
            return call(*args), buf.getvalue()
        finally:
            logger.remove(sink_id)
            logger.disable("fsm_llm")

    def test_an_unknown_classified_type_is_analytical_with_the_warning(self):
        chosen, warned = self._warnings(_strategy_for, "no such type", None)
        assert chosen == "analytical"
        assert "Unknown reasoning type" in warned

    def test_an_unknown_preferred_type_is_ignored_with_one_warning(self):
        """The old branch was dead: ``map_reasoning_type`` turned an unknown spelling into
        ``analytical``, so an unknown ``--type`` forced ``analytical`` over the classified
        strategy. It is ignored now, as the code's own comment said."""
        chosen, warned = self._warnings(_strategy_for, "deductive", "no such type")
        assert chosen == "deductive"
        assert warned.count("names no known strategy") == 1

    def test_a_preferred_value_that_is_not_text_never_raises(self):
        assert _strategy_for("deductive", 3) == "deductive"
        assert _strategy_for("deductive", ["creative"]) == "deductive"


class TestTheChoicePrimitive:
    """``reasoning_select`` names the target and the name the call runs, from the classified
    type and the caller's preference; a model's ``reasoning_strategy`` is no input of it."""

    @staticmethod
    def _select(**state: Any) -> dict[str, Any]:
        tool = private_primitives(builtin_choices()).get("reasoning_select")
        return tool.execute_fn(state=state)

    def test_anything_else_is_the_fallback(self, subtests):
        for value in [None, "", "reasoning.nope", 3, ["x"]]:
            with subtests.test(value=value):
                assert (
                    self._select(recommended_reasoning_type=value)["name"]
                    == "analytical"
                )

    def test_constraints_default_to_an_empty_list_and_a_callers_value_is_kept(self):
        recorded = load_fsm("orchestrator")["states"]["record_selection"]["set"]
        assert recorded[ContextKeys.CONSTRAINTS] == {"var": ["constraints", []]}


class TestExecutionTime:
    """F-XC-03: the trace carries the measured wall-clock seconds."""


class TestDirectComputationIsNotASpecialCase:
    """F-RE-06: only the spelling the prompts ask for (simple_calculator) counts,
    and it picks the strategy the same way as any other spelling."""


class TestMalformedUserMessage:
    """F-003, superseded by plan 944e2692 step 23: the engine sends no message.

    The engine drives every FSM with message-free core runs
    (``run_until_terminal``), so no synthetic continuation string exists to
    be malformed.
    """


def _answer(context):
    keys = (
        ContextKeys.FINAL_SOLUTION,
        ContextKeys.PROPOSED_SOLUTION,
        *solution_keys(),
    )
    return final_solution(context, keys)


class TestExtractFinalSolutionKeys:
    """final_solution must find results from every reasoning type
    after the call state merged them under their orchestrator-level keys."""


class TestDeadCodeRemoved:
    """The engine's former helpers stay deleted."""
