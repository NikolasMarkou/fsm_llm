"""The reasoning strategies and ``reasoning.solve`` as executables (plan ace7a8c8 step 23.2, D-061).

``fsm_llm.reasoning`` registers one lazy source named ``reasoning`` in the ``executable_sources``
namespace. Nine ``strategy`` documents run on the engine's ``FsmBodyExecutable`` (the real core,
a scripted model, no network); ``reasoning.solve`` is the whole engine behind one code-backed
executable. Rows hold: both identities set and independent of the problem (Principle 14), the
handler seam for the two strategies that need it, a bounded hybrid loop, the error mapping of a
failed solve, one engine per run closed in a ``finally``.
"""

from __future__ import annotations

import ast
import asyncio
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import pytest

import fsm_llm
from fsm_llm.core.codes import Lifecycle, Reason, Status
from fsm_llm.core.definitions import (
    FSMDefinition,
    LLMResponseError,
    PromptTooLargeError,
    RunBudgetExceededError,
)
from fsm_llm.core.definitions.executable import Capability
from fsm_llm.core.definitions.fsm import definition_digest
from fsm_llm.engine.context import RunBudget, RunCancelledError, RunContext
from fsm_llm.engine.executables import (
    DEFAULT_EXECUTABLE_MAX_STEPS,
    EXECUTABLE_SOURCES,
    Executable,
    ExecutableRegistry,
    FsmBodyExecutable,
)
from fsm_llm.llm import ModelNotConfiguredError
from fsm_llm.reasoning import ReasoningEngine, ReasoningExecutionError
from fsm_llm.reasoning import executables as module
from fsm_llm.reasoning.constants import ContextKeys
from fsm_llm.reasoning.executables import SOLVE_ID, builtin_executables, strategy_id
from fsm_llm.reasoning.strategy_files import STRATEGY_ORDER, strategy_facts
from fsm_llm.reasoning.strategy_files import load_fsm as get_reasoning_fsm
from fsm_llm.testing import ScriptedLLM

from .test_engine_scripted import _PROBLEM, _VALID_SCRIPT, _ScriptedLLM

REPO = Path(__file__).resolve().parents[2]
# The contract of a strategy is the problem alone (D-030 of plan baa37f40, step 14): the
# orchestrator hands a pushed strategy its own `call` inputs, frame mode reads no contract.
INPUTS = {"problem_statement": "Is Socrates mortal?"}


def test_the_module_under_test_is_this_checkout() -> None:
    assert Path(fsm_llm.__file__).resolve().is_relative_to(REPO / "src")
    assert Path(module.__file__).resolve().is_relative_to(REPO / "src")


def _registry() -> ExecutableRegistry:
    registry = ExecutableRegistry()
    report = registry.load_sources()
    assert not report.failed, report.failed
    return registry


def _script(name: str, **over: Any) -> dict[str, Any]:
    """A value for every required key of the strategy FSM (a bool where the FSM wants one)."""
    keys: list[str] = []
    for state in get_reasoning_fsm(name)["states"].values():
        for key in state.get("required_context_keys") or []:
            if key not in keys:
                keys.append(key)
    data: dict[str, Any] = {
        key: False
        if key == "needs_refinement"
        else (True if key == "logical_validity" else f"value of {key}")
        for key in keys
    }
    if name == "simple_calculator":
        data["calculation_expression"] = "0.15 * 240"
    return {**data, **over}


def _llm(name: str, **over: Any) -> ScriptedLLM:
    return ScriptedLLM(extraction_data=_script(name, **over), default_response="reply")


# ---- the source --------------------------------------------------------------------------------


class TestTheSource:
    def test_the_package_registers_one_source_named_reasoning(self) -> None:
        factory = EXECUTABLE_SOURCES.resolve("reasoning")
        assert factory is fsm_llm.reasoning._builtin_executables
        assert len(factory()) == 10

    def test_the_registry_lists_nine_strategies_and_solve(self) -> None:
        registry = _registry()
        strategies = {e.id for e in registry.list(kind="strategy")}
        assert strategies == {strategy_id(name) for name in STRATEGY_ORDER}
        assert registry.get(SOLVE_ID).kind == "pattern"
        assert len(STRATEGY_ORDER) == 9

    def test_every_one_is_a_builtin_and_launchable(self) -> None:
        registry = _registry()
        ids = [strategy_id(n) for n in STRATEGY_ORDER] + [SOLVE_ID]
        launchable = {e.id for e in registry.list(launchable=True)}
        for ident in ids:
            exe = registry.get(ident)
            assert exe.lifecycle is Lifecycle.BUILTIN
            assert ident in launchable
            assert isinstance(exe, Executable)

    @pytest.mark.parametrize("name", sorted(STRATEGY_ORDER))
    def test_a_strategy_declares_its_table_row(self, name: str) -> None:
        exe = _registry().get(strategy_id(name))
        spec = strategy_facts(name)
        assert isinstance(exe, FsmBodyExecutable)
        assert Capability.STRATEGY in exe.capabilities
        decl = exe.envelope.body.strategy  # type: ignore[union-attr]
        assert (list(decl.aliases), decl.results, decl.solution_key) == (
            list(spec["aliases"]),
            spec["results"],
            spec["solution_key"],
        )
        assert exe.contract.outputs == []
        assert exe.contract.inputs == list(INPUTS)
        # the body is the engine's own FSM, not a copy that can drift
        assert exe.envelope.body.fsm == get_reasoning_fsm(name)

    def test_no_strategy_needs_a_handler_and_one_carries_a_primitive(self) -> None:
        registry = _registry()
        for name in STRATEGY_ORDER:
            exe = registry.get(strategy_id(name))
            assert isinstance(exe, FsmBodyExecutable)
            assert exe.requires.handlers == [], name
            if name == "simple_calculator":
                assert exe.requires.tools == ["reasoning_calculate"]
                assert [t.name for t in exe.tools.list_tools()] == exe.requires.tools
            else:
                assert exe.tools is None, name

    def test_importing_the_package_loads_no_executable_module(self) -> None:
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(REPO / 'src')!r})\n"
            "import fsm_llm.reasoning\n"
            "from fsm_llm.engine.executables import EXECUTABLE_SOURCES, ExecutableRegistry\n"
            "assert 'reasoning' in EXECUTABLE_SOURCES.list(), EXECUTABLE_SOURCES.list()\n"
            "assert 'fsm_llm.reasoning.executables' not in sys.modules\n"
            "assert 'fsm_llm.agents' not in sys.modules\n"
            "report = ExecutableRegistry().load_sources()\n"
            "assert not report.failed, report.failed\n"
            "assert 'fsm_llm.reasoning.executables' in sys.modules\n"
            "print('ok')\n"
        )
        done = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=REPO,
            env={
                "PATH": os.environ.get("PATH", ""),
                "OLLAMA_API_BASE": "http://127.0.0.1:9",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                **(
                    {"SYSTEMROOT": os.environ["SYSTEMROOT"]}
                    if "SYSTEMROOT" in os.environ
                    else {}
                ),
            },
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "ok"

    def test_the_source_returns_built_executables_in_table_order(self) -> None:
        ids = [e.id for e in builtin_executables()]
        assert ids == [strategy_id(n) for n in STRATEGY_ORDER] + [SOLVE_ID]


# ---- the nine strategies -----------------------------------------------------------------------


class TestStrategiesRunStandalone:
    @pytest.mark.parametrize("name", sorted(STRATEGY_ORDER))
    def test_each_strategy_ends_ok_with_its_solution_and_both_identities(
        self, name: str
    ) -> None:
        exe = _registry().get(strategy_id(name))
        llm = _llm(name)
        result = exe.run(INPUTS, context=RunContext(llm_interface=llm))
        solution_key = strategy_facts(name)["solution_key"]
        assert result.status is Status.OK, (result.reason, result.detail)
        assert solution_key in result.outputs
        assert set(result.outputs) <= set(strategy_facts(name)["results"])
        assert result.outputs[solution_key] is not None
        assert result.identity.template_identity == exe.template_identity
        assert result.identity.instance_identity  # a strategy body is static
        assert result.handle
        assert llm.unexpected == []

    def test_a_calculator_run_computes_through_its_primitive(self) -> None:
        result = (
            _registry()
            .get("reasoning.simple_calculator")
            .run(INPUTS, context=RunContext(llm_interface=_llm("simple_calculator")))
        )
        assert result.outputs == {"calculation_result": 36, "proposed_solution": 36}

    def test_a_calculator_with_no_primitive_says_so_and_computes_nothing(self) -> None:
        exe = _registry().get("reasoning.simple_calculator")
        assert isinstance(exe, FsmBodyExecutable)
        context = RunContext(
            llm_interface=_llm("simple_calculator"), registry=ExecutableRegistry()
        )
        result = FsmBodyExecutable(exe.envelope).run(INPUTS, context=context)
        assert result.status is Status.OK
        assert result.outputs == {
            "calculation_error_details": "the calculator did not run"
        }

    def test_the_instance_identity_is_the_digest_of_the_engines_own_fsm(self) -> None:
        exe = _registry().get("reasoning.deductive")
        result = exe.run(INPUTS, context=RunContext(llm_interface=_llm("deductive")))
        expected = definition_digest(FSMDefinition(**get_reasoning_fsm("deductive")))
        assert result.identity.instance_identity == expected

    def test_the_problem_is_data_and_moves_no_identity(self) -> None:
        exe = _registry().get("reasoning.deductive")
        first = exe.run(INPUTS, context=RunContext(llm_interface=_llm("deductive")))
        other = {**INPUTS, "problem_statement": "A completely different problem."}
        second = exe.run(other, context=RunContext(llm_interface=_llm("deductive")))
        assert first.identity == second.identity  # Principle 14

    def test_a_missing_input_fails_before_any_call(self) -> None:
        llm = _llm("deductive")
        result = (
            _registry()
            .get("reasoning.deductive")
            .run({}, context=RunContext(llm_interface=llm))
        )
        assert (result.status, result.reason) == (Status.FAILED, Reason.INPUTS_MISSING)
        assert llm.call_history == []

    def test_an_undeclared_input_is_a_value_error(self) -> None:
        with pytest.raises(ValueError, match="declares no input"):
            _registry().get("reasoning.deductive").run({**INPUTS, "extra": 1})

    def test_the_strategies_keep_no_state_between_runs(self) -> None:
        exe = _registry().get("reasoning.deductive")
        before = dict(vars(exe))
        for _ in range(3):
            exe.run(INPUTS, context=RunContext(llm_interface=_llm("deductive")))
        assert dict(vars(exe)) == before


class TestTheHybridLoopIsBounded:
    def test_a_run_that_always_needs_refinement_ends_within_the_files_bound(
        self,
    ) -> None:
        exe = _registry().get("reasoning.hybrid")
        llm = _llm("hybrid", needs_refinement=True)
        result = exe.run(INPUTS, context=RunContext(llm_interface=llm))
        assert result.status is Status.OK
        assert result.detail["steps"] < DEFAULT_EXECUTABLE_MAX_STEPS
        assert result.detail["final_state"] == "finalize_hybrid"

    def test_the_body_alone_bounds_the_loop(self) -> None:
        """No code binding at all: the same steps as the registered strategy."""
        exe = _registry().get("reasoning.hybrid")
        assert isinstance(exe, FsmBodyExecutable)
        runs = [
            e.run(
                INPUTS,
                context=RunContext(
                    llm_interface=_llm("hybrid", needs_refinement=True), max_steps=25
                ),
            )
            for e in (exe, FsmBodyExecutable(exe.envelope))
        ]
        assert [r.status for r in runs] == [Status.OK, Status.OK]
        assert runs[0].detail["steps"] == runs[1].detail["steps"] == 16


# ---- reasoning.solve ---------------------------------------------------------------------------


def _solve(**inputs: Any) -> dict[str, Any]:
    return {"problem": _PROBLEM, **inputs}


class _SpyEngine:
    """Stands in for ``ReasoningEngine``: records its use, answers or raises on demand."""

    instances: ClassVar[list[_SpyEngine]] = []
    outcome: ClassVar[Any] = (
        "the solution",
        {"reasoning_trace": {"steps": []}, "summary": "s"},
    )
    on_solve: ClassVar[Callable[[], None] | None] = None  # runs inside the solve

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.closed = 0
        self.solved: tuple[str, Any] | None = None
        self.limits: dict[str, Any] = {}
        self.thread: int | None = None
        type(self).instances.append(self)

    def solve_problem(
        self, problem: str, initial_context: Any = None, **limits: Any
    ) -> Any:
        self.solved = (problem, initial_context)
        self.limits = limits
        self.thread = threading.get_ident()
        if self.on_solve is not None:
            self.on_solve()
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def spy_engine(monkeypatch: pytest.MonkeyPatch) -> type[_SpyEngine]:
    _SpyEngine.instances = []
    _SpyEngine.on_solve = None
    _SpyEngine.outcome = (
        "the solution",
        {"reasoning_trace": {"steps": []}, "summary": "s"},
    )
    monkeypatch.setattr(module, "ReasoningEngine", _SpyEngine)
    return _SpyEngine


class TestSolve:
    def test_a_whole_scripted_solve_matches_solve_problem(self) -> None:
        exe = _registry().get(SOLVE_ID)
        result = exe.run(
            _solve(), context=RunContext(llm_interface=_ScriptedLLM(_VALID_SCRIPT))
        )
        with ReasoningEngine(
            model="mock", llm_interface=_ScriptedLLM(_VALID_SCRIPT)
        ) as engine:
            solution, trace = engine.solve_problem(_PROBLEM)
        assert result.status is Status.OK
        assert (result.answer, result.outputs) == (solution, {"solution": solution})
        assert result.detail["summary"] == trace["summary"]
        assert result.detail["reasoning_trace"]["steps"]
        assert result.identity.template_identity == exe.template_identity
        assert result.identity.instance_identity is None
        assert result.handle is None

    def test_solve_problem_stays_a_tuple(self) -> None:
        with ReasoningEngine(
            model="mock", llm_interface=_ScriptedLLM(_VALID_SCRIPT)
        ) as engine:
            outcome = engine.solve_problem(_PROBLEM)
        assert isinstance(outcome, tuple) and len(outcome) == 2

    def test_the_contract_inputs(self) -> None:
        exe = _registry().get(SOLVE_ID)
        assert exe.contract.inputs == ["problem"] and exe.contract.outputs == [
            "solution"
        ]
        with pytest.raises(ValueError, match="declares no input"):
            exe.run(_solve(other=1))

    def test_optional_inputs_reach_the_engine_as_the_initial_context(
        self, spy_engine: type[_SpyEngine]
    ) -> None:
        context = RunContext(llm_interface=ScriptedLLM())
        _registry().get(SOLVE_ID).run(
            _solve(context={"hint": "x"}, preferred_reasoning_type="deductive"),
            context=context,
        )
        (engine,) = spy_engine.instances
        assert engine.solved == (
            _PROBLEM,
            {"hint": "x", ContextKeys.PREFERRED_REASONING_TYPE: "deductive"},
        )
        # the executable hands the engine its CONTEXT and builds no keyword of its own (plan
        # 7efd5cb4 D-009; the interface and log reach a real engine in the row below)
        assert engine.kwargs == {"context": context}

    def test_no_optional_input_is_no_initial_context(
        self, spy_engine: type[_SpyEngine]
    ) -> None:
        _registry().get(SOLVE_ID).run(
            _solve(), context=RunContext(llm_interface=ScriptedLLM())
        )
        assert spy_engine.instances[0].solved == (_PROBLEM, None)

    def test_the_log_and_the_factory_reach_the_engine(
        self, spy_engine: type[_SpyEngine], tmp_path: Path
    ) -> None:
        made: list[ScriptedLLM] = []

        def factory() -> ScriptedLLM:
            made.append(ScriptedLLM())
            return made[-1]

        log = str(tmp_path / "logs")
        context = RunContext(llm_factory=factory, event_log=log)
        _registry().get(SOLVE_ID).run(_solve(), context=context)
        (engine,) = spy_engine.instances
        assert (
            engine.kwargs == {"context": context} and made == []
        )  # the engine resolves it
        real = ReasoningEngine(
            context=context
        )  # the real one: ONE call, both APIs share it
        try:
            assert len(made) == 1 and real.api_kwargs["llm_interface"] is made[0]
            assert real.api_kwargs["event_log"] == log
        finally:
            real.close()

    def test_one_engine_per_run_closed_in_a_finally(
        self, spy_engine: type[_SpyEngine]
    ) -> None:
        exe = _registry().get(SOLVE_ID)
        context = RunContext(llm_interface=ScriptedLLM())
        exe.run(_solve(), context=context)
        spy_engine.outcome = RuntimeError("a bug in the engine")
        with pytest.raises(RuntimeError, match="a bug"):
            exe.run(_solve(), context=context)
        assert [e.closed for e in spy_engine.instances] == [1, 1]
        assert spy_engine.instances[0] is not spy_engine.instances[1]

    def test_arun_hops_to_a_worker_and_run_stays_on_the_calling_thread(
        self, spy_engine: type[_SpyEngine]
    ) -> None:
        exe = _registry().get(SOLVE_ID)
        context = RunContext(llm_interface=ScriptedLLM())
        exe.run(_solve(), context=context)
        assert spy_engine.instances[0].thread == threading.get_ident()

        async def go() -> int:
            await exe.arun(_solve(), context=context)
            return threading.get_ident()

        loop_thread = asyncio.run(go())
        assert spy_engine.instances[1].thread != loop_thread

    def test_a_spent_budget_cause_ends_aborted_budget_spent(
        self, spy_engine: type[_SpyEngine]
    ) -> None:
        failure = ReasoningExecutionError("did not finish")
        failure.__cause__ = RunBudgetExceededError("steps", 170, 170)
        spy_engine.outcome = failure
        result = (
            _registry()
            .get(SOLVE_ID)
            .run(_solve(), context=RunContext(llm_interface=ScriptedLLM()))
        )
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["limit"] == 170 and result.detail["steps_done"] == 170
        assert result.identity.instance_identity is None
        assert spy_engine.instances[0].closed == 1

    def test_a_provider_cause_ends_failed_provider_error_with_the_type_only(
        self, spy_engine: type[_SpyEngine]
    ) -> None:
        failure = ReasoningExecutionError("failed")
        failure.__cause__ = LLMResponseError("secret text from the provider")
        spy_engine.outcome = failure
        result = (
            _registry()
            .get(SOLVE_ID)
            .run(_solve(), context=RunContext(llm_interface=ScriptedLLM()))
        )
        assert (result.status, result.reason) == (Status.FAILED, Reason.PROVIDER_ERROR)
        assert result.detail["error"] == "LLMResponseError"
        assert "secret" not in repr(result.detail)

    def test_a_prompt_cap_cause_ends_failed_prompt_too_large_with_the_type_only(
        self, spy_engine: type[_SpyEngine]
    ) -> None:
        """D-048 of plan 276ef57a: a request refused for an over-cap prompt is no provider
        failure. Kills: the solve mapping that reports every ``LLMResponseError`` as
        ``provider_error``, and one that reads the message."""
        failure = ReasoningExecutionError("failed")
        failure.__cause__ = PromptTooLargeError(
            "Prompt too large: the system prompt is 34605"
        )
        spy_engine.outcome = failure
        result = (
            _registry()
            .get(SOLVE_ID)
            .run(_solve(), context=RunContext(llm_interface=ScriptedLLM()))
        )
        assert result.status is Status.FAILED
        assert result.reason is not None and result.reason.value == "prompt_too_large"
        assert result.detail["error"] == "PromptTooLargeError"
        assert "34605" not in repr(result.detail)

    def test_a_cause_deeper_in_the_chain_is_found(
        self, spy_engine: type[_SpyEngine]
    ) -> None:
        middle = RuntimeError("handler failed")
        middle.__cause__ = LLMResponseError("down")
        failure = ReasoningExecutionError("failed")
        failure.__cause__ = middle
        spy_engine.outcome = failure
        result = (
            _registry()
            .get(SOLVE_ID)
            .run(_solve(), context=RunContext(llm_interface=ScriptedLLM()))
        )
        assert result.reason is Reason.PROVIDER_ERROR

    @pytest.mark.parametrize("how", ["sync", "async"])
    @pytest.mark.parametrize("depth", [1, 3])
    def test_a_cancel_cause_ends_aborted_cancelled_and_closes_the_engine(
        self, how: str, depth: int, spy_engine: type[_SpyEngine]
    ) -> None:
        error: BaseException = RunCancelledError()
        for _ in range(depth - 1):
            wrapper = RuntimeError("wrapped")
            wrapper.__cause__ = error
            error = wrapper
        failure = ReasoningExecutionError("the solve stopped")
        failure.__cause__ = error
        spy_engine.outcome = failure
        exe = _registry().get(SOLVE_ID)
        context = RunContext(llm_interface=ScriptedLLM())
        result = (
            exe.run(_solve(), context=context)
            if how == "sync"
            else asyncio.run(exe.arun(_solve(), context=context))
        )
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert result.identity.instance_identity is None
        assert spy_engine.instances[0].closed == 1

    def test_a_spent_shared_ledger_is_named_and_an_own_ceiling_is_not(
        self, spy_engine: type[_SpyEngine]
    ) -> None:
        failure = ReasoningExecutionError("did not finish")
        failure.__cause__ = RunBudgetExceededError("steps", 1, 1)
        spy_engine.outcome = failure
        spent = RunBudget(max_steps=1)

        # the ledger is unspent when the run starts; what the solve ran fills it and the ledger
        # REFUSES the next charge, which is the cause of the failure (D-015)
        def spend() -> None:
            spent.charge()
            with pytest.raises(RunBudgetExceededError) as refused:
                spent.charge()
            failure.__cause__ = refused.value

        spy_engine.on_solve = staticmethod(spend)  # type: ignore[assignment]
        shared = (
            _registry()
            .get(SOLVE_ID)
            .run(
                _solve(), context=RunContext(llm_interface=ScriptedLLM(), budget=spent)
            )
        )
        assert (shared.status, shared.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert shared.detail["shared_budget"] == "steps"
        spy_engine.on_solve = None
        own = (
            _registry()
            .get(SOLVE_ID)
            .run(
                _solve(),
                context=RunContext(
                    llm_interface=ScriptedLLM(), budget=RunBudget(max_steps=99)
                ),
            )
        )
        assert own.reason is Reason.BUDGET_SPENT and "shared_budget" not in own.detail
        assert set(own.detail) == {"kind", "budget", "limit", "steps_done"}

    @pytest.mark.parametrize("how", ["sync", "async"])
    def test_a_spent_ledger_refuses_the_run_before_the_engine_is_built(
        self, how: str, spy_engine: type[_SpyEngine]
    ) -> None:
        """Plan 7efd5cb4 step 3.1 (D-007). Kills: the check dropped (an engine is built and
        solves), an unspent ledger refused, a refusal that charges, a token read after it."""
        spent = RunBudget(max_steps=2)
        spent.charge()
        spent.charge()
        exe = _registry().get(SOLVE_ID)
        context = RunContext(llm_interface=ScriptedLLM(), budget=spent)
        result = (
            exe.run(_solve(), context=context)
            if how == "sync"
            else asyncio.run(exe.arun(_solve(), context=context))
        )
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["shared_budget"] == "steps"
        assert spy_engine.instances == [] and spent.steps_taken == 2
        roomy = RunContext(llm_interface=ScriptedLLM(), budget=RunBudget(max_steps=5))
        assert exe.run(_solve(), context=roomy).status is Status.OK
        context.cancel.cancel()
        both = exe.run(_solve(), context=context)
        assert (both.status, both.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert "shared_budget" not in both.detail and len(spy_engine.instances) == 1

    def test_any_other_reasoning_error_propagates(
        self, spy_engine: type[_SpyEngine]
    ) -> None:
        spy_engine.outcome = ReasoningExecutionError("a bug, not a budget")
        with pytest.raises(ReasoningExecutionError, match="a bug"):
            _registry().get(SOLVE_ID).run(
                _solve(), context=RunContext(llm_interface=ScriptedLLM())
            )

    @pytest.mark.parametrize("limit", [{"max_steps": 5}, {"max_seconds": 5.0}])
    def test_a_budget_of_the_run_context_is_mapped_not_refused(
        self, spy_engine: type[_SpyEngine], limit: dict[str, Any]
    ) -> None:
        """Plan baa37f40 step 16 (D-032): the engine takes the limits, so the executable
        hands them over (the budget rows proper are in ``test_solve_budgets.py``)."""
        _registry().get(SOLVE_ID).run(
            _solve(), context=RunContext(llm_interface=ScriptedLLM(), **limit)
        )
        (engine,) = spy_engine.instances
        assert engine.limits == {"max_steps": None, "max_seconds": None, **limit}

    def test_a_set_cancel_token_ends_aborted_cancelled_before_the_engine(
        self, spy_engine: type[_SpyEngine]
    ) -> None:
        context = RunContext(llm_interface=ScriptedLLM())
        context.cancel.cancel()
        result = _registry().get(SOLVE_ID).run(_solve(), context=context)
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert spy_engine.instances == []

    def test_no_model_anywhere_propagates_the_resolvers_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LLM_MODEL", raising=False)
        with pytest.raises(ModelNotConfiguredError):
            _registry().get(SOLVE_ID).run(_solve())

    @pytest.mark.parametrize(
        "bad",
        [
            {"problem": 3},
            {"problem": "p", "context": [1]},
            {"problem": "p", "preferred_reasoning_type": 3},
        ],
    )
    def test_a_wrongly_typed_input_is_a_value_error(
        self, bad: dict[str, Any], spy_engine: type[_SpyEngine]
    ) -> None:
        with pytest.raises(ValueError):
            _registry().get(SOLVE_ID).run(
                bad, context=RunContext(llm_interface=ScriptedLLM())
            )
        assert spy_engine.instances == []


class TestTheModule:
    def test_it_does_not_grow_the_engine_module(self) -> None:
        lines = (
            (REPO / "src/fsm_llm/reasoning/engine.py")
            .read_text(encoding="utf-8")
            .count("\n")
        )
        assert lines <= 800

    def test_it_imports_nothing_from_agents(self) -> None:
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and not node.level:
                assert not (node.module or "").startswith("fsm_llm.agents")
