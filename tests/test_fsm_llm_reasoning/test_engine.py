"""
Unit tests for the reasoning engine components.
"""

from __future__ import annotations

import importlib.util
import json
from typing import Any

from fsm_llm.logging import logger
from fsm_llm.reasoning import __main__ as cli
from fsm_llm.reasoning.constants import ContextKeys, ReasoningType
from fsm_llm.reasoning.primitives import private_primitives, validate_solution
from fsm_llm.reasoning.primitives import strategy_for as _choose_strategy
from fsm_llm.reasoning.selection import builtin_choices
from fsm_llm.reasoning.solving import final_solution
from fsm_llm.reasoning.strategy_files import load_fsm, solution_keys
from fsm_llm.reasoning.utilities import map_reasoning_type

from .test_engine_scripted import _PROBLEM, _VALID_SCRIPT, _engine, _ScriptedLLM


class TestReasoningUtils:
    """Test utility functions."""

    def test_map_reasoning_type(self):
        """Test reasoning type mapping."""
        assert map_reasoning_type("ANALYTICAL") == "analytical"
        assert map_reasoning_type("creative") == "creative"
        assert map_reasoning_type("unknown") == "analytical"  # default


class TestReasoningSolve:
    """The choice, the validator and the trace of a solve."""

    def test_reasoning_type_enum(self):
        """Test ReasoningType enum."""
        assert ReasoningType.ANALYTICAL.value == "analytical"
        assert ReasoningType.CREATIVE.value == "creative"

        # All reasoning types should have corresponding values
        expected_enum_values = [
            "simple_calculator",
            "analytical",
            "deductive",
            "inductive",
            "abductive",
            "analogical",
            "creative",
            "critical",
            "hybrid",
        ]
        actual_enum_values = [rt.value for rt in ReasoningType]
        for val in expected_enum_values:
            assert val in actual_enum_values
        assert len(actual_enum_values) == len(expected_enum_values)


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

    def test_the_classified_type_is_mapped_by_value_and_alias(self):
        assert _strategy_for("deductive", None) == "deductive"
        assert _strategy_for("  Math ", None) == "simple_calculator"
        assert _strategy_for("brainstorm", "") == "creative"

    def test_an_unknown_classified_type_is_analytical_with_the_warning(self):
        chosen, warned = self._warnings(_strategy_for, "no such type", None)
        assert chosen == "analytical"
        assert "Unknown reasoning type" in warned

    def test_a_known_preferred_type_wins_over_the_classified_one(self):
        assert _strategy_for("deductive", "creative") == "creative"
        assert _strategy_for("deductive", "direct computation") == "simple_calculator"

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

    def test_the_target_and_the_name_are_one_choice(self):
        assert self._select(recommended_reasoning_type="deductive") == {
            "target": "reasoning.deductive",
            "name": "deductive",
        }

    def test_anything_else_is_the_fallback(self, subtests):
        for value in [None, "", "reasoning.nope", 3, ["x"]]:
            with subtests.test(value=value):
                assert (
                    self._select(recommended_reasoning_type=value)["name"]
                    == "analytical"
                )

    def test_the_orchestrator_hands_it_no_model_strategy(self):
        inputs = load_fsm("orchestrator")["states"]["select"]["call"]["inputs"]
        assert inputs == {
            "state": {
                "obj": [
                    "recommended_reasoning_type",
                    {"var": "recommended_reasoning_type"},
                    "preferred_reasoning_type",
                    {"var": "preferred_reasoning_type"},
                ]
            }
        }

    def test_constraints_default_to_an_empty_list_and_a_callers_value_is_kept(self):
        recorded = load_fsm("orchestrator")["states"]["record_selection"]["set"]
        assert recorded[ContextKeys.CONSTRAINTS] == {"var": ["constraints", []]}


class TestExecutionTime:
    """F-XC-03: the trace carries the measured wall-clock seconds."""

    def test_solve_reports_a_float(self):
        _solution, trace_info = _engine(_ScriptedLLM(_VALID_SCRIPT)).solve_problem(
            _PROBLEM
        )
        seconds = trace_info["reasoning_trace"]["execution_time_seconds"]
        assert isinstance(seconds, float)
        assert seconds >= 0

    def test_cli_json_metadata_shows_it(self):
        _solution, trace_info = _engine(_ScriptedLLM(_VALID_SCRIPT)).solve_problem(
            _PROBLEM
        )
        data = json.loads(cli.format_solution_output("x", trace_info, "json", False))
        assert isinstance(data["metadata"]["execution_time_seconds"], float)


class TestDirectComputationIsNotASpecialCase:
    """F-RE-06: only the spelling the prompts ask for (simple_calculator) counts,
    and it picks the strategy the same way as any other spelling."""

    def test_the_classified_calculator_spelling_maps_to_the_calculator(self):
        assert _strategy_for("direct computation", None) == "simple_calculator"

    def test_validator_reads_simple_calculator_not_direct_computation(self):
        base = {
            ContextKeys.PROPOSED_SOLUTION: "4",
            ContextKeys.PROBLEM_STATEMENT: "What is 2 plus 2?",
        }
        simple = validate_solution(
            {**base, ContextKeys.REASONING_STRATEGY: "simple_calculator"}
        )
        other = validate_solution(
            {**base, ContextKeys.REASONING_STRATEGY: "direct computation"}
        )
        assert simple[ContextKeys.VALIDATION_RESULT] is True
        assert other[ContextKeys.VALIDATION_RESULT] is False


class TestMalformedUserMessage:
    """F-003, superseded by plan 944e2692 step 23: the engine sends no message.

    The engine drives every FSM with message-free core runs
    (``run_until_terminal``), so no synthetic continuation string exists to
    be malformed.
    """

    def test_the_solve_sends_no_synthetic_message(self):
        """No ``converse(`` call and no "Continue reasoning" text in the solve."""
        import inspect

        from fsm_llm.reasoning import solving

        source = inspect.getsource(solving)
        assert "converse(" not in source
        assert "Continue reasoning" not in source
        assert "Continue:" not in source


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

    def test_deductive_conclusion_found(self):
        """Deductive merge writes DEDUCTIVE_CONCLUSION, not CONCLUSION."""
        ctx = {ContextKeys.DEDUCTIVE_CONCLUSION: "Therefore X follows."}
        assert _answer(ctx) == "Therefore X follows."

    def test_inductive_hypothesis_found(self):
        ctx = {ContextKeys.INDUCTIVE_HYPOTHESIS: "Pattern suggests Y."}
        assert _answer(ctx) == "Pattern suggests Y."

    def test_critical_assessment_found(self):
        ctx = {ContextKeys.CRITICAL_ASSESSMENT: "The argument is flawed."}
        assert _answer(ctx) == "The argument is flawed."

    def test_best_explanation_found(self):
        ctx = {ContextKeys.BEST_EXPLANATION: "The best explanation is Z."}
        assert _answer(ctx) == "The best explanation is Z."

    def test_analogical_solution_found(self):
        ctx = {ContextKeys.ANALOGICAL_SOLUTION: "By analogy, the answer is W."}
        assert _answer(ctx) == "By analogy, the answer is W."

    def test_priority_order_final_solution_first(self):
        """FINAL_SOLUTION takes precedence over type-specific keys."""
        ctx = {
            ContextKeys.FINAL_SOLUTION: "final",
            ContextKeys.DEDUCTIVE_CONCLUSION: "deductive",
            ContextKeys.BEST_CREATIVE_SOLUTION: "creative",
        }
        assert _answer(ctx) == "final"

    def test_all_merge_keys_covered(self):
        """Every key a strategy returns (its ``results`` map) should be in the
        final_solution priority list (excluding confidence/metadata keys)."""
        # Collect the primary result keys from each reasoning type's merge branch
        merge_primary_keys = {
            ContextKeys.INTEGRATED_ANALYSIS,  # analytical
            ContextKeys.DEDUCTIVE_CONCLUSION,  # deductive
            ContextKeys.INDUCTIVE_HYPOTHESIS,  # inductive
            ContextKeys.BEST_CREATIVE_SOLUTION,  # creative
            ContextKeys.CRITICAL_ASSESSMENT,  # critical
            ContextKeys.CALCULATION_RESULT,  # simple_calculator
            ContextKeys.FINAL_HYBRID_SOLUTION,  # hybrid
            ContextKeys.BEST_EXPLANATION,  # abductive
            ContextKeys.ANALOGICAL_SOLUTION,  # analogical
        }

        # Get the actual priority list by calling extract with each key
        for key in merge_primary_keys:
            ctx = {key: "test_value"}
            result = _answer(ctx)
            assert result == "test_value", f"final_solution does not check {key}"


class TestDeadCodeRemoved:
    """The engine's former helpers stay deleted."""

    def test_the_module_is_gone(self, subtests):
        for name in ["handlers", "engine_handlers", "choice", "definitions"]:
            with subtests.test(name=name):
                assert importlib.util.find_spec(f"fsm_llm.reasoning.{name}") is None
