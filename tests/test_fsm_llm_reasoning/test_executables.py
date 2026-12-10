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
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

import fsm_llm
from fsm_llm import API
from fsm_llm.core.codes import Lifecycle, Reason, Status
from fsm_llm.core.definitions import (
    FSMDefinition,
    LLMResponseError,
    PromptTooLargeError,
    RunBudgetExceededError,
)
from fsm_llm.core.definitions.executable import Capability
from fsm_llm.core.definitions.fsm import definition_digest
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunBudget, RunCancelledError, RunContext
from fsm_llm.engine.executables import (
    DEFAULT_EXECUTABLE_MAX_STEPS,
    EXECUTABLE_SOURCES,
    Executable,
    ExecutableRegistry,
    FsmBodyExecutable,
)
from fsm_llm.llm import ModelNotConfiguredError
from fsm_llm.reasoning import ReasoningExecutionError, solve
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
        assert registry.get(SOLVE_ID).kind == "fsm"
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

    def test_a_strategy_declares_its_table_row(self, subtests) -> None:
        for name in sorted(STRATEGY_ORDER):
            with subtests.test(name=name):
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
    def test_each_strategy_ends_ok_with_its_solution_and_both_identities(
        self, subtests
    ) -> None:
        for name in sorted(STRATEGY_ORDER):
            with subtests.test(name=name):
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


@pytest.fixture
def solves(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    """What the executable hands ``asolve``; the solve itself is the real one."""
    seen: list[tuple[str, dict[str, Any]]] = []
    real = module.asolve

    async def spy(problem: str, **options: Any) -> RunResult:
        seen.append((problem, options))
        return await real(problem, **options)

    monkeypatch.setattr(module, "asolve", spy)
    return seen


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> list[API]:
    """The ``API`` of every solve that got as far as building one."""
    made: list[API] = []
    real = API.from_definition

    def spy(*args: Any, **kwargs: Any) -> API:
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(API, "from_definition", spy)
    return made


def _fail_the_run(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    async def fail(self: Any, conversation_id: str, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(API, "arun_until_terminal", fail)


def _chain(*errors: BaseException) -> BaseException:
    for outer, cause in pairwise(errors):
        outer.__cause__ = cause
    return errors[0]


def _context(**members: Any) -> RunContext:
    return RunContext(llm_interface=_ScriptedLLM(_VALID_SCRIPT), **members)


class TestSolve:
    def test_a_whole_scripted_run_matches_solve(self) -> None:
        exe = _registry().get(SOLVE_ID)
        result = exe.run(_solve(), context=_context())
        direct = solve(_PROBLEM, llm_interface=_ScriptedLLM(_VALID_SCRIPT))
        assert result.status is Status.OK
        assert result.answer == direct.answer
        assert result.outputs == {"final_solution": direct.answer}
        assert set(result.detail) == {"kind", "reasoning_trace", "summary"}
        assert result.detail["summary"] == direct.detail["summary"]
        assert result.identity.template_identity == exe.template_identity
        assert result.identity.instance_identity

    def test_arun_is_the_same_run_inside_a_loop(self) -> None:
        exe = _registry().get(SOLVE_ID)
        result = asyncio.run(exe.arun(_solve(), context=_context()))
        assert result.status is Status.OK and result.answer

    def test_the_contract(self) -> None:
        exe = _registry().get(SOLVE_ID)
        assert exe.contract.inputs == ["problem"]
        assert exe.contract.outputs == ["final_solution"]
        assert not exe.contract.input_templates
        with pytest.raises(ValueError, match="other"):
            exe.run(_solve(other=1), context=_context())

    def test_optional_inputs_reach_the_solve_as_the_initial_context(
        self, solves: list[Any]
    ) -> None:
        context = _context()
        _registry().get(SOLVE_ID).run(
            _solve(context={"hint": "x"}, preferred_reasoning_type="deductive"),
            context=context,
        )
        ((problem, options),) = solves
        assert problem == _PROBLEM
        assert options == {
            "context": context,
            "initial_context": {
                "hint": "x",
                ContextKeys.PREFERRED_REASONING_TYPE: "deductive",
            },
            "max_steps": None,
        }

    def test_a_step_budget_of_the_run_context_is_the_solves(self) -> None:
        result = _registry().get(SOLVE_ID).run(_solve(), context=_context(max_steps=3))
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["limit"] == 3 and result.detail["steps_done"] == 3
        assert "partial_context" not in result.detail

    @pytest.mark.parametrize(
        ("error", "status", "reason"),
        [
            (LLMResponseError("secret provider text"), "failed", "provider_error"),
            (PromptTooLargeError("secret 34605"), "failed", "prompt_too_large"),
            (
                _chain(RuntimeError("w"), LLMResponseError("secret")),
                "failed",
                "provider_error",
            ),
            (RunCancelledError(), "aborted", "cancelled"),
            (
                _chain(RuntimeError("w"), RuntimeError("w"), RunCancelledError()),
                "aborted",
                "cancelled",
            ),
            (RunBudgetExceededError("steps", 7, 7), "aborted", "budget_spent"),
        ],
    )
    def test_a_known_cause_ends_the_run_with_its_reason_and_no_error_text(
        self,
        monkeypatch: pytest.MonkeyPatch,
        builds: list[API],
        error: BaseException,
        status: str,
        reason: str,
    ) -> None:
        """D-048 of plan 276ef57a: an over-cap prompt is no provider failure, and an
        executable result carries the type of an error, never its text."""
        _fail_the_run(monkeypatch, error)
        result = _registry().get(SOLVE_ID).run(_solve(), context=_context())
        assert result.reason is not None
        assert (result.status.value, result.reason.value) == (status, reason)
        assert result.answer is None
        assert "secret" not in repr(result.detail)
        assert "partial_context" not in result.detail
        assert builds[0].list_active_conversations() == []

    def test_any_other_error_propagates_and_closes_the_conversation(
        self, monkeypatch: pytest.MonkeyPatch, builds: list[API]
    ) -> None:
        _fail_the_run(monkeypatch, RuntimeError("a bug"))
        with pytest.raises(ReasoningExecutionError, match="a bug"):
            _registry().get(SOLVE_ID).run(_solve(), context=_context())
        assert builds[0].list_active_conversations() == []

    def test_a_spent_shared_ledger_is_named_and_an_own_ceiling_is_not(self) -> None:
        exe = _registry().get(SOLVE_ID)
        shared = exe.run(_solve(), context=_context(budget=RunBudget(max_steps=2)))
        assert (shared.status, shared.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert shared.detail["shared_budget"] == "steps"
        own = exe.run(
            _solve(), context=_context(max_steps=2, budget=RunBudget(max_steps=99))
        )
        assert own.reason is Reason.BUDGET_SPENT and "shared_budget" not in own.detail

    @pytest.mark.parametrize("how", ["sync", "async"])
    def test_a_spent_ledger_or_a_set_token_refuses_the_run_before_an_api_is_built(
        self, how: str, builds: list[API]
    ) -> None:
        """Plan 7efd5cb4 step 3.1 (D-007)."""
        spent = RunBudget(max_steps=1)
        spent.charge()
        exe = _registry().get(SOLVE_ID)
        context = _context(budget=spent)

        def run() -> RunResult:
            if how == "sync":
                return exe.run(_solve(), context=context)
            return asyncio.run(exe.arun(_solve(), context=context))

        result = run()
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["shared_budget"] == "steps"
        context.cancel.cancel()
        both = run()
        assert (both.status, both.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert "shared_budget" not in both.detail
        assert builds == [] and spent.steps_taken == 1

    def test_no_model_anywhere_propagates_the_resolvers_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LLM_MODEL", raising=False)
        with pytest.raises(ModelNotConfiguredError):
            _registry().get(SOLVE_ID).run(_solve())

    @pytest.mark.parametrize(
        "bad",
        [
            {"problem": [1]},
            {},
            {"problem": "p", "context": [1]},
            {"problem": "p", "preferred_reasoning_type": 3},
        ],
    )
    def test_a_wrongly_typed_or_missing_input_is_a_value_error(
        self, bad: dict[str, Any], builds: list[API]
    ) -> None:
        with pytest.raises(ValueError):
            _registry().get(SOLVE_ID).run(bad, context=_context())
        assert builds == []


class TestTheModule:
    def test_it_imports_nothing_from_agents(self) -> None:
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and not node.level:
                assert not (node.module or "").startswith("fsm_llm.agents")


def test_a_workflow_step_may_run_the_solve_and_the_prompt_line_names_its_document() -> (
    None
):
    """The one named difference of the meta-builder prompt bytes (plan e2f26d0e D-018): the
    target line of `reasoning.solve` takes `problem` and carries the description of its
    document (it had none as code)."""
    from fsm_llm.agents.meta_builders.executables import workflow_targets
    from fsm_llm.reasoning.strategy_files import load_document

    (target,) = (t for t in workflow_targets(_registry()) if t.id == SOLVE_ID)
    assert target.takes == "problem"
    assert target.description == load_document("orchestrator")["description"]
