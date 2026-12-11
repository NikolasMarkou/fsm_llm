"""The budgets of a solve (plan baa37f40, step 16, D-032, roadmap E3.3).

``solve(problem, ..., max_steps=None, max_seconds=None)``: the default step budget is derived
from the ``call.max_steps`` of the orchestrator file (no second copy of the 30), an explicit
limit replaces or bounds the one run, a bad limit is refused before any model call, and the
limits of a ``RunContext`` narrow the defaults and are never widened. Every row is scripted: no
network, the clock of the seconds budget is a stand-in.
"""

from __future__ import annotations

import copy
import inspect
import itertools
import time
from pathlib import Path
from typing import Any

import pytest

import fsm_llm
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.reasoning import asolve
from fsm_llm.reasoning import constants as constants_module
from fsm_llm.reasoning import solving as solve_module
from fsm_llm.reasoning.constants import ContextKeys, Defaults
from fsm_llm.reasoning.strategy_files import load_fsm
from tests.conftest import bind_api_clock

from .test_engine_scripted import (
    _NEVER_ENDING_SCRIPT,
    _PROBLEM,
    _VALID_SCRIPT,
    _engine,
    _MovingLLM,
    _ScriptedLLM,
    _Solver,
)

REPO = Path(__file__).resolve().parents[2]
CALL_STATE = "execute_reasoning"


def test_the_module_under_test_is_this_checkout() -> None:
    assert Path(fsm_llm.__file__).resolve().is_relative_to(REPO / "src")
    assert Path(solve_module.__file__).resolve().is_relative_to(REPO / "src")


class _TickingClock:
    """The ``time`` binding of the run loop: every read of ``monotonic`` is one second later."""

    def __init__(self) -> None:
        self._ticks = itertools.count(1000.0, 1.0)

    def monotonic(self) -> float:
        return next(self._ticks)

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def _endless(**options: Any) -> _Solver:
    """A solve that never finishes and MOVES at every step (``_MovingLLM``), so only a budget stops
    it: a solve that stands still is stopped earlier by the run loop's dwell rule (plan 9ee64bbc
    D-021; ``TestAStalledSolve`` of ``test_engine_scripted.py``)."""
    return _engine(_MovingLLM(_NEVER_ENDING_SCRIPT), **options)


def _spent(result: RunResult) -> tuple[str, float, int]:
    """The ``(budget, limit, steps_done)`` of a run that spent its budget."""
    assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
    assert result.answer is None
    detail = result.detail
    return detail["budget"], detail["limit"], detail["steps_done"]


class TestTheDerivedDefault:
    def test_the_formula_gives_180_from_the_file(self) -> None:
        states = load_fsm("orchestrator")["states"]
        strategy = states[CALL_STATE]["call"]["max_steps"]
        classifier = states["classify"]["call"]["max_steps"]
        assert (strategy, classifier) == (30, 10)
        assert constants_module.solve_step_budget(strategy, classifier) == 180
        assert constants_module.solve_step_budget(strategy, classifier) == (
            Defaults.MAX_TOTAL_STEPS
            + classifier
            + (Defaults.MAX_RETRIES + 1) * strategy
        )

    def test_the_literal_is_gone(self) -> None:
        assert not hasattr(Defaults, "MAX_SOLVE_STEPS")
        assert not hasattr(constants_module, "MAX_SOLVE_STEPS")

    def test_a_file_with_another_call_budget_moves_the_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = solve_module.load_fsm

        def patched(name: str) -> dict[str, Any]:
            fsm = copy.deepcopy(original(name))
            if name == "orchestrator":
                fsm["states"][CALL_STATE]["call"]["max_steps"] = 10
            return fsm

        monkeypatch.setattr(solve_module, "load_fsm", patched)
        assert Defaults.MAX_TOTAL_STEPS + 10 + 4 * 10 == 100
        assert _spent(_endless().run()) == ("steps", 100, 100)

    def test_an_unbounded_solve_stops_at_the_derived_default(self) -> None:
        assert _spent(_endless().run()) == ("steps", 180, 180)


class TestExplicitBudgets:
    def test_max_steps_bounds_the_one_run(self) -> None:
        engine = _endless()
        result = engine.run(max_steps=7)
        assert _spent(result) == ("steps", 7, 7)
        partial = result.detail["partial_context"]
        assert partial[ContextKeys.PROBLEM_STATEMENT] == _PROBLEM
        assert engine.idle()

    def test_max_steps_may_exceed_the_default(self) -> None:
        assert _spent(_endless().run(max_steps=200))[2] == 200

    def test_max_seconds_bounds_the_one_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bind_api_clock(monkeypatch, _TickingClock())
        engine = _endless()
        budget, limit, steps_done = _spent(engine.run(max_seconds=3.5))
        assert (budget, limit) == ("seconds", 3.5) and steps_done < 180
        assert engine.idle()

    def test_generous_limits_change_nothing_about_a_finished_solve(self) -> None:
        plain = _engine(_ScriptedLLM(_VALID_SCRIPT)).solve_problem(_PROBLEM)
        bounded = _engine(_ScriptedLLM(_VALID_SCRIPT)).solve_problem(
            _PROBLEM, max_steps=180, max_seconds=600.0
        )
        assert bounded[0] == plain[0] == _VALID_SCRIPT["final_solution"]
        assert bounded[1]["all_responses"] == plain[1]["all_responses"]

    def test_everything_but_the_problem_is_keyword_only(self) -> None:
        parameters = inspect.signature(asolve).parameters
        assert list(parameters) == [
            "problem",
            "registry",
            "context",
            "model",
            "llm_interface",
            "initial_context",
            "max_steps",
            "max_seconds",
        ]
        for name, parameter in list(parameters.items())[1:]:
            assert parameter.kind is inspect.Parameter.KEYWORD_ONLY, name
            assert parameter.default is None, name


class TestABadLimitIsRefusedBeforeAnyCall:
    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("max_steps", 0),
            ("max_steps", -1),
            ("max_steps", True),
            ("max_steps", 1.5),
            ("max_steps", "5"),
            ("max_seconds", 0),
            ("max_seconds", -1.0),
            ("max_seconds", True),
            ("max_seconds", float("nan")),
            ("max_seconds", "5"),
        ],
    )
    @pytest.mark.parametrize("under_a_context", [False, True])
    def test_value_error_no_api_no_model_call(
        self, name: str, value: Any, under_a_context: bool
    ) -> None:
        llm = _ScriptedLLM(_VALID_SCRIPT)
        context = RunContext(max_steps=7) if under_a_context else None
        engine = _engine(llm, context=context)
        with pytest.raises(ValueError, match=name):
            engine.run(**{name: value})
        assert llm.requests == [] and llm.completions == []
        assert engine.orchestrator is None


class TestLimitsUnderAContext:
    """The limits of a ``RunContext`` narrow the defaults of a solve and never widen them
    (plan 7efd5cb4 D-009, the ``derive`` rule); a limit of the context is not a ledger."""

    def test_the_context_steps_bound_a_solve_with_no_limit_of_its_own(self) -> None:
        """Kills: the context limits ignored."""
        engine = _endless(context=RunContext(max_steps=7))
        result = engine.run()
        assert _spent(result) == ("steps", 7, 7)
        assert "shared_budget" not in result.detail
        assert engine.idle()

    def test_the_narrower_of_the_derived_default_and_the_context_wins(self) -> None:
        engine = _endless(context=RunContext(max_steps=500))
        assert _spent(engine.run())[1] == 180

    def test_an_explicit_limit_below_the_contexts_is_kept(self) -> None:
        engine = _endless(context=RunContext(max_steps=7))
        assert _spent(engine.run(max_steps=4))[1] == 4

    @pytest.mark.parametrize(
        ("name", "value", "context"),
        [
            ("max_steps", 8, {"max_steps": 7}),
            ("max_seconds", 9.0, {"max_seconds": 8.0}),
        ],
    )
    def test_an_explicit_limit_above_the_contexts_is_refused_before_any_call(
        self, name: str, value: Any, context: dict[str, Any]
    ) -> None:
        """Kills: the context silently widened (the `derive` rule)."""
        llm = _ScriptedLLM(_NEVER_ENDING_SCRIPT)
        engine = _engine(llm, context=RunContext(**context))
        with pytest.raises(ValueError, match=f"widen {name}"):
            engine.run(**{name: value})
        assert llm.requests == [] and llm.completions == []

    def test_the_context_seconds_bound_a_solve_with_no_limit_of_its_own(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bind_api_clock(monkeypatch, _TickingClock())
        engine = _endless(context=RunContext(max_seconds=3.5))
        budget, limit, _steps = _spent(engine.run())
        assert (budget, limit) == ("seconds", 3.5)
        assert engine.idle()
