"""RunContext adoption by every runner: the parity class.

The version is part of the identity of a code-backed executable, so the three ``template_identity`` leaves of ``PG-adapters`` (``solve_ok``, ``solve_cancelled``, ``solve_budget``) were rewritten from the tree at the bump to 0.14.0, and only those three leaves move at a bump.

A seventeenth deliberate delta (review R3): a STOP of a held run (a spent budget, a set token, a provider failure) leaves it open, so its run writes no `run/end`. One case was rewritten in place from the tree, and only that: `PG-adapters` `fsm_budget`, whose `events` lost its last event, the `run/end` `aborted/budget_spent` of the sixteenth delta. A script compared the whole matrix and found every other case equal, and every leaf outside `events` of this case is the golden's (the result is still `aborted/budget_spent`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import fsm_llm
from tests import run_context_rig as rig

REPO = Path(__file__).resolve().parents[2]


def test_the_module_under_test_is_this_checkout() -> None:
    assert Path(fsm_llm.__file__).resolve().is_relative_to(REPO / "src")


# ---- the agent row -------------------------------------------------


def _agent_tools(on_call: Any = None, *, flagged: bool = False) -> Any:
    """The scripted double's tool registry; ``on_call()`` runs inside the tool (a cancel, a clock)."""
    from fsm_llm.tools import ToolRegistry

    def search(params: dict[str, Any]) -> str:
        if on_call is not None:
            on_call()
        return "result"

    registry = ToolRegistry()
    registry.register_function(
        search,
        name="search",
        description="Tool search",
        parameter_schema={"properties": {"x": {"type": "string"}}},
        requires_approval=flagged,
    )
    return registry


class _Rig:
    """One context over a scripted double and an ``EventLog`` OBJECT, and the agents built on it."""

    def __init__(self, tmp_path: Path, **context: Any) -> None:
        from fsm_llm.engine.context import RunContext
        from fsm_llm.runtime import EventLog
        from tests import pattern_runs as pr

        self.model = pr.ScriptedModel()
        self.log = EventLog(tmp_path / "logs")
        self.ctx = RunContext(llm_interface=self.model, event_log=self.log, **context)
        self.pr = pr

    def agent(self, tools: Any = None, **kw: Any) -> Any:
        settings = {**self.pr._config(), **kw}
        return Agent("react", tools or _agent_tools(), context=self.ctx, **settings)

    def types(self) -> list[str]:
        return rig.event_types(self.log)

    def paired(self) -> bool:
        return rig.requests_paired(self.log)


@pytest.fixture
def no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)


@pytest.mark.usefixtures("no_model")
class TestAgentUnderContext:
    """ONE log, ONE cancel, ONE budget for ``Agent(context=)``; every refusal by name."""

    def test_one_ledger_counts_the_steps_of_every_run_of_one_agent(
        self, tmp_path: Path
    ) -> None:
        """Kills: the hook closure kept on the agent (the last step number leaks across runs and
        the second run charges nothing for steps 1 to 3)."""
        from fsm_llm.engine.context import RunBudget

        r = _Rig(tmp_path, budget=RunBudget(max_steps=50))
        agent = r.agent()
        with rig.HookSpy() as spy:
            agent.run(r.pr._TASK)
            agent.run(r.pr._TASK)
        counts = [len(run["steps"]) for run in spy.runs]
        # the graph react of this rig takes nine steps per run (three on the handler loop it replaced)
        assert counts == [9, 9] and r.ctx.budget.steps_taken == 18

    def test_the_context_is_refused_where_it_cannot_be_honoured(
        self, tmp_path: Path
    ) -> None:
        from fsm_llm.engine.context import RunBudget, RunContext

        r = _Rig(tmp_path)
        with pytest.raises(ValueError, match="max_iterations"):
            Agent(
                "react",
                _agent_tools(),
                **r.pr._config(),
                context=RunContext(max_steps=5),
            )
        with pytest.raises(TypeError, match="RunContext, got dict"):
            Agent("react", _agent_tools(), **r.pr._config(), context={"a": 1})
        # a ledger alone is fine: it carries no step limit of the agent
        assert r.agent() is not None and RunBudget(max_steps=1)

    def test_a_factory_is_called_once_per_agent_not_per_run(
        self, tmp_path: Path
    ) -> None:
        from fsm_llm.engine.context import RunContext
        from tests import pattern_runs as pr

        made: list[Any] = []

        def factory() -> Any:
            made.append(pr.ScriptedModel())
            return made[-1]

        agent = Agent(
            "react",
            _agent_tools(),
            **pr._config(),
            context=RunContext(llm_factory=factory),
        )
        agent.run(pr._TASK)
        agent.run(pr._TASK)
        assert len(made) == 1 and made[0].log

    def test_no_model_anywhere_is_the_usual_refusal(self) -> None:
        """Invariant 5: a context that names no interface invents none."""
        from fsm_llm.core.definitions import ModelNotConfiguredError
        from fsm_llm.engine.context import RunContext

        with pytest.raises(ModelNotConfiguredError):
            Agent("react", _agent_tools(), context=RunContext())

    def test_a_cancelled_adapt_subtask_ends_the_run(self, tmp_path: Path) -> None:
        """Kills: `RunCancelledError` missing from `RUN_ENDING_ERRORS` and from ADaPT's `except`."""
        from fsm_llm.agents.run_guards import RUN_ENDING_ERRORS, RunEndingErrorHolder
        from fsm_llm.engine.context import RunCancelledError

        assert RunCancelledError in RUN_ENDING_ERRORS
        holder = RunEndingErrorHolder()
        assert holder.capture(RunCancelledError()) and holder.is_set
        assert isinstance(holder.error, RunCancelledError)

    def test_the_reasoning_react_inner_solve_gets_the_adopted_interface_and_log(
        self, tmp_path: Path
    ) -> None:
        """The inner solve takes the adopted interface and log."""
        from tests import pattern_runs as pr

        r = _Rig(tmp_path)
        agent = Agent("reasoning_react", pr._tools(), **pr._config(), context=r.ctx)
        assert agent._interface is r.model
        assert agent._solve_context.llm_interface is r.model
        assert agent._solve_context.event_log is r.log


@pytest.mark.usefixtures("no_model")
class TestAgentContextHoldsNoGrant:
    """Invariant 1: a context carries no approval grant and no approver reaches an agent."""

    def test_the_callables_of_a_context_give_the_agent_no_approver(
        self, tmp_path: Path
    ) -> None:
        """Kills: `callables` consumed (a grant leak path)."""
        from fsm_llm.core.names import NameRegistry
        from fsm_llm.policy import HumanInTheLoop

        hitl = HumanInTheLoop(
            approval_policy=lambda c, x: True, approval_callback=lambda q: True
        )
        callables: NameRegistry[Any] = NameRegistry("test callables")
        callables.register("hitl", hitl)
        r = _Rig(tmp_path, callables=callables)
        agent = r.agent()
        assert agent.hitl is None and agent._hitl_active is False
        assert not any(v is hitl for v in vars(agent).values())

    def test_a_flagged_tool_with_no_hitl_still_refuses_at_construction(
        self, tmp_path: Path
    ) -> None:
        from fsm_llm.core.definitions import AgentError

        r = _Rig(tmp_path)
        with pytest.raises(AgentError, match="approval"):
            r.agent(_agent_tools(flagged=True))
        assert r.model.log == []


# ---- the reasoning engine ----------------------------------------

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import (
    CancelToken,
    RunBudget,
    RunCancelledError,
    RunContext,
)
from fsm_llm.reasoning import asolve, solve
from tests.test_fsm_llm_reasoning import test_engine_scripted as sc


class _Stopper(sc._ScriptedLLM):
    """The scripted solve double that runs ``on_field()`` when it is asked for ``field``."""

    def __init__(self, script: dict[str, Any], field: str | None, on_field: Any):
        super().__init__(script)
        self.field, self.on_field = field, on_field

    def extract_field(self, request: Any) -> Any:
        if request.field_name == self.field:
            self.on_field()
        return super().extract_field(request)


class _Solve:
    """One context over a scripted solve double and an ``EventLog`` OBJECT."""

    def __init__(
        self,
        tmp_path: Path,
        script: dict[str, Any] | None = None,
        *,
        stop_at: str | None = None,
        **context: Any,
    ) -> None:
        from fsm_llm.runtime import EventLog

        self.token = CancelToken()
        self.llm = _Stopper(script or sc._VALID_SCRIPT, stop_at, self.token.cancel)
        self.log = EventLog(tmp_path / "logs")
        self.ctx = RunContext(
            llm_interface=self.llm, event_log=self.log, cancel=self.token, **context
        )
        self.apis: list[Any] = []

    @property
    def calls(self) -> int:
        return len(self.llm.requests) + len(self.llm.completions)

    @property
    def taken(self) -> int:
        assert self.ctx.budget is not None
        return self.ctx.budget.steps_taken

    def types(self) -> list[str]:
        return rig.event_types(self.log)

    def paired(self) -> bool:
        return rig.requests_paired(self.log)

    def idle(self) -> bool:
        return rig.apis_idle(self.apis)

    def solve(self, how: str = "sync", **limits: Any) -> RunResult:
        with rig.solve_apis() as apis:
            try:
                if how == "sync":
                    return solve(sc._PROBLEM, context=self.ctx, **limits)
                return asyncio.run(asolve(sc._PROBLEM, context=self.ctx, **limits))
            finally:
                self.apis += apis

    def close(self) -> None:
        self.log.close()


@pytest.fixture
def solve_rig(tmp_path: Path) -> Any:
    made: list[_Solve] = []

    def make(script: dict[str, Any] | None = None, **kw: Any) -> _Solve:
        made.append(_Solve(tmp_path / f"r{len(made)}", script, **kw))
        return made[-1]

    yield make
    for r in made:
        r.close()


def _ended(result: RunResult) -> tuple[Status, Reason | None]:
    return result.status, result.reason


_CANCELLED = (Status.ABORTED, Reason.CANCELLED)
_SPENT = (Status.ABORTED, Reason.BUDGET_SPENT)


@pytest.mark.usefixtures("no_model")
class TestReasoningUnderContext:
    """ONE log, ONE cancel, ONE budget for ``solve(context=)``."""

    def test_a_seconds_ledger_is_the_shared_budget_too(
        self, solve_rig: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = rig.SettableClock()
        monkeypatch.setattr("fsm_llm.engine.fsm.budget._monotonic", clock)
        r = solve_rig(budget=RunBudget(max_seconds=5.0), stop_at="conclusion")
        r.llm.on_field = lambda: setattr(clock, "now", clock.now + 100.0)
        result = r.solve()
        detail = result.detail
        assert _ended(result) == _SPENT and detail["shared_budget"] == "seconds"
        assert (detail["budget"], detail["limit"]) == ("seconds", 5.0)
        assert r.ctx.budget_spent() == "seconds" and r.idle()

    def test_the_classifiers_own_budget_is_not_the_ledgers(
        self, solve_rig: Any
    ) -> None:
        """An unspent ledger changes nothing about the classifier call's own spent budget."""
        r = solve_rig(budget=RunBudget(max_steps=1000))
        with rig.classifier_budget(1):
            result = r.solve()
        assert _ended(result) == _SPENT
        assert "'classify': aborted/budget_spent" in result.detail["message"]
        assert "shared_budget" not in result.detail
        assert r.ctx.budget_spent() is None and r.idle()

    def test_a_cancel_reaches_the_solve_of_a_reasoning_executable(
        self, solve_rig: Any
    ) -> None:
        """The executable path: a real solve, a token set inside the classifier."""
        from fsm_llm.engine.executables import ExecutableRegistry
        from fsm_llm.reasoning.executables import SOLVE_ID

        r = solve_rig(budget=RunBudget(), stop_at="problem_domain")
        registry = ExecutableRegistry()
        registry.load_sources()
        result = registry.get(SOLVE_ID).run({"problem": sc._PROBLEM}, context=r.ctx)
        assert _ended(result) == _CANCELLED
        assert (r.taken, r.calls) == (3, 15) and r.paired()
        again = registry.get(SOLVE_ID).run({"problem": sc._PROBLEM}, context=r.ctx)
        assert _ended(again) == _CANCELLED
        assert r.calls == 15

    def test_a_ledger_reaches_the_solve_of_a_reasoning_executable(
        self, solve_rig: Any
    ) -> None:
        from fsm_llm.engine.executables import ExecutableRegistry
        from fsm_llm.reasoning.executables import SOLVE_ID

        r = solve_rig(budget=RunBudget(max_steps=6))
        registry = ExecutableRegistry()
        registry.load_sources()
        result = registry.get(SOLVE_ID).run({"problem": sc._PROBLEM}, context=r.ctx)
        assert _ended(result) == _SPENT
        assert result.detail["shared_budget"] == "steps" and r.taken == 6

    def test_a_factory_is_called_once_per_solve_and_serves_every_frame(self) -> None:
        """Kills: the factory resolved per frame (two interfaces, two meters)."""
        made: list[sc._ScriptedLLM] = []

        def factory() -> sc._ScriptedLLM:
            made.append(sc._ScriptedLLM(sc._VALID_SCRIPT))
            return made[-1]

        result = solve(sc._PROBLEM, context=RunContext(llm_factory=factory))
        assert result.status is Status.OK
        assert len(made) == 1 and made[0].requests and made[0].completions

    def test_a_context_that_is_no_run_context_is_a_type_error(self) -> None:
        with pytest.raises(TypeError, match="RunContext"):
            solve("p", model="mock", context=object())  # type: ignore[arg-type]

    def test_the_solve_reads_no_callables_and_no_grant_reaches_it(
        self, solve_rig: Any
    ) -> None:
        """Invariant 1. Kills: `callables` consumed by the solve (no approval path exists)."""
        from fsm_llm.core.names import NameRegistry

        marker = object()
        callables: NameRegistry[Any] = NameRegistry("test callables")
        callables.register("hitl", marker)
        r = solve_rig(callables=callables)
        data = r.solve().detail["final_context"]
        for key in ("context", "_approval_granted", "approval_granted"):
            assert key not in data, key
        assert not any(v is r.ctx or v is marker for v in data.values())


class TestReasoningReactUnderContext:
    """The inner solve of ``reasoning_react agent`` is under the SAME context as the agent."""

    @staticmethod
    def _models() -> Any:
        from tests import pattern_runs as pr

        class Both(pr.ScriptedModel):
            """One interface for the agent (it picks `reason`) and for the inner solve."""

            def __init__(self, on_field: Any = None, field: str | None = None) -> None:
                super().__init__(tool="reason", tool_input={"problem": "2 + 2"})
                self.inner = sc._ScriptedLLM(sc._VALID_SCRIPT)
                self.on_field, self.field = on_field, field
                self.inner_calls = 0

            def extract_field(self, request: Any) -> Any:
                if request.field_name in sc._VALID_SCRIPT:
                    self.inner_calls += 1
                    if request.field_name == self.field:
                        self.on_field()
                    return self.inner.extract_field(request)
                return super().extract_field(request)

            def extract_bulk_data(self, request: Any) -> Any:
                names = pr._BULK_NAME.findall(request.system_prompt)
                if any(n in sc._VALID_SCRIPT for n in names):
                    self.inner_calls += 1
                    return self.inner.extract_bulk_data(request)
                return super().extract_bulk_data(request)

            def complete(self, request: Any) -> Any:
                self.inner_calls += 1
                return self.inner.complete(request)

        return Both

    def _agent(self, ctx: Any) -> Any:
        from tests import pattern_runs as pr

        return Agent("reasoning_react", pr._tools(), **pr._config(), context=ctx)

    def test_one_ledger_counts_the_agent_and_the_inner_solve_exactly(self) -> None:
        from tests import pattern_runs as pr

        ctx = RunContext(llm_interface=self._models()(), budget=RunBudget())
        with rig.HookSpy() as spy:
            result = self._agent(ctx).run(pr._TASK)
        assert result.detail["stop_reason"] == "answered"
        runs = [(run["max_steps"], run["steps"]) for run in spy.runs]
        assert [len(steps) for _limit, steps in runs] == [
            9,
            26,
        ]  # agent (the graph react), solve (its classifier is a frame)
        assert ctx.budget is not None and ctx.budget.steps_taken == 35

    def test_a_ledger_shared_by_both_names_the_shared_budget(self) -> None:
        from tests import pattern_runs as pr

        ctx = RunContext(llm_interface=self._models()(), budget=RunBudget(max_steps=6))
        result = self._agent(ctx).run(pr._TASK)
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["shared_budget"] == "steps"
        assert ctx.budget is not None and ctx.budget.steps_taken == 6


# ---- the sweep: every run loop of a runner passes ``before_step`` (invariant 2) ----------------

import ast

_RUN_LOOPS = frozenset(
    {
        "run_until_terminal",
        "arun_until_terminal",
        "run_until_terminal_stream",
        "arun_until_terminal_stream",
    }
)
_SWEPT = ("agents", "reasoning")
#: a call site that may run a loop with no hook, as ``"<path under fsm_llm>:<line>": reason``;
#: empty on purpose: a runner that skips the hook is silently outside the cancel and the ledger
_ALLOWED_UNHOOKED: dict[str, str] = {}


def _loop_calls(source: str) -> list[tuple[int, bool]]:
    """Every call that runs a run loop, as ``(line, passes before_step)``.

    Two forms: the direct one (``api.run_until_terminal(...)``, a name or an attribute) and the
    string-named one the agents use (``acall(api, "run_until_terminal", ...)``: the loop name is a
    string constant among the arguments).
    """
    sites: list[tuple[int, bool]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        named = any(
            isinstance(arg, ast.Constant) and arg.value in _RUN_LOOPS
            for arg in node.args
        )
        if name in _RUN_LOOPS or named:
            hooked = any(
                kw.arg == "before_step"
                and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                for kw in node.keywords
            )  # a literal `before_step=None` is no hook
            sites.append((node.lineno, hooked))
    return sorted(sites)


class TestEveryRunLoopPassesTheHook:
    def test_no_run_loop_of_the_two_packages_runs_unhooked(self) -> None:
        found: dict[str, list[tuple[int, bool]]] = {}
        for package in _SWEPT:
            for path in sorted((REPO / "src" / "fsm_llm" / package).rglob("*.py")):
                sites = _loop_calls(path.read_text(encoding="utf-8"))
                if sites:
                    found[path.relative_to(REPO / "src" / "fsm_llm").as_posix()] = sites
        bare = [
            f"{where}:{line}"
            for where, sites in found.items()
            for line, hooked in sites
            if not hooked and f"{where}:{line}" not in _ALLOWED_UNHOOKED
        ]
        assert bare == [], (
            f"a run loop with no before_step (cancel and ledger skipped): {bare}"
        )
        # the walk must SEE the known sites, or a rename would blind it
        assert sorted(found) == [
            "reasoning/solving.py",
        ]
        assert [len(found[k]) for k in sorted(found)] == [1]

    def test_the_walk_sees_both_forms_and_flags_the_missing_keyword(self) -> None:
        """Negative control: a planted module with each form, once without the hook."""
        source = (
            "def f(api, acall, hook):\n"
            "    api.run_until_terminal(c, max_steps=1)\n"  # line 2: direct, unhooked
            "    api.arun_until_terminal(c, before_step=hook)\n"  # 3: direct, hooked
            "    acall(api, 'run_until_terminal', c)\n"  # 4: string-named, unhooked
            "    acall(api, 'run_until_terminal_stream', c, before_step=hook)\n"  # 5
            "    other(api, 'run_until_terminal_x', c)\n"  # 6: not a loop
            "    api.run_until_terminal(c, before_step=None)\n"  # 7: a literal None is no hook
        )
        assert _loop_calls(source) == [
            (2, False),
            (3, True),
            (4, False),
            (5, True),
            (7, False),
        ]


# ---- the cross-runner acceptance: the done-when, literally -----------------
#
# ONE context, three runners: an agent run, a reasoning solve and an FSM executable. They write to ONE log (an `EventLog`
# OBJECT), stop on ONE cancellation and share ONE ledger. Every count is exact: a scripted double,
# no clock, no sleep; a thread waits only on an `Event` or a `Barrier` with a timeout.

import asyncio

from fsm_llm.agents import Agent

#: the steps of each runner under the rig below (agent: react; solve: the deductive solve, its
#: classifier frame included; flow: the FSM `a -> b -> c`)
# the agent is the graph react (nine steps: start, think, select, the call state twice, tool_ran, recorded,
# think, conclude); the handler loop it replaced took three
_AGENT_STEPS, _SOLVE_STEPS, _FLOW_STEPS = 9, 14, 2
_TOTAL = _AGENT_STEPS + _SOLVE_STEPS + _FLOW_STEPS


def _everyone() -> type:
    """The ONE interface of the acceptance rig: the agent's, the solve's and the FSM executable's."""
    from tests import pattern_runs as pr

    class Everyone(pr.ScriptedModel):
        """``ScriptedModel`` answers the agent and the FSM executable; the scripted solve answers the
        fields of the reasoning script. ``triggers`` maps a field name to a callable that runs when
        that field is asked (a cancel, a clock): the way a double acts INSIDE a runner."""

        def __init__(self, triggers: dict[str, Any] | None = None) -> None:
            super().__init__()
            self.inner = sc._ScriptedLLM(sc._VALID_SCRIPT)
            self.triggers = triggers or {}

        @property
        def calls(self) -> int:
            return (
                len(self.log) + len(self.inner.requests) + len(self.inner.completions)
            )

        def _fire(self, names: Any) -> None:
            for name in names:
                if name in self.triggers:
                    self.triggers[name]()

        def extract_field(self, request: Any) -> Any:
            self._fire([request.field_name])
            if request.field_name in sc._VALID_SCRIPT:
                return self.inner.extract_field(request)
            return super().extract_field(request)

        def extract_bulk_data(self, request: Any) -> Any:
            names = pr._BULK_NAME.findall(request.system_prompt)
            self._fire(names)
            if any(n in sc._VALID_SCRIPT for n in names):
                return self.inner.extract_bulk_data(request)
            return super().extract_bulk_data(request)

        def complete(self, request: Any) -> Any:
            return self.inner.complete(request)

    return Everyone


class _Three:
    """One context over three runners: the agent, the reasoning engine and an FSM executable."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        triggers: dict[str, Any] | None = None,
        on_tool: Any = None,
        hitl: Any = None,
        path_log: bool = False,
        **context: Any,
    ) -> None:
        from fsm_llm.core.names import NameRegistry
        from fsm_llm.engine.executables import ExecutableRegistry
        from fsm_llm.runtime import EventLog
        from tests import pattern_runs as pr

        self.model = _everyone()(triggers)
        self.path = tmp_path
        self.log = EventLog(tmp_path / "logs")
        shared = tmp_path if path_log else self.log
        self.token = context.pop("cancel", None) or CancelToken()
        names: NameRegistry[Any] = NameRegistry("callables")
        if hitl is not None:
            names.register("hitl", hitl)
        registry = ExecutableRegistry()
        self.chain = registry.add_document(rig.chain_document())
        self.registry = registry
        self.ctx = RunContext(
            llm_interface=self.model,
            event_log=shared,
            cancel=self.token,
            callables=names,
            registry=registry,
            **context,
        )
        self.agent = Agent(
            "react", _agent_tools(on_call=on_tool), **pr._config(), context=self.ctx
        )
        self.apis: list[Any] = []

    @property
    def taken(self) -> int:
        assert self.ctx.budget is not None
        return self.ctx.budget.steps_taken

    async def agent_run(self, how: str) -> Any:
        from tests import pattern_runs as pr

        if how == "sync":
            return await asyncio.to_thread(self.agent.run, pr._TASK)
        return await self.agent.arun(pr._TASK)

    def solve_now(self) -> RunResult:
        with rig.solve_apis() as apis:
            try:
                return solve(sc._PROBLEM, context=self.ctx)
            finally:
                self.apis += apis

    async def solve(self, how: str) -> Any:
        if how == "sync":
            return await asyncio.to_thread(self.solve_now)
        with rig.solve_apis() as apis:
            try:
                return await asolve(sc._PROBLEM, context=self.ctx)
            finally:
                self.apis += apis

    async def flow(self, how: str) -> Any:
        inputs = {"topic": "t"}
        if how == "sync":
            return await asyncio.to_thread(self.chain.run, inputs, context=self.ctx)
        return await self.chain.arun(inputs, context=self.ctx)

    async def attempt(self, run: Any, how: str) -> tuple[Any, BaseException | None]:
        try:
            return await run(how), None
        except Exception as exc:
            return None, exc

    def types(self) -> list[str]:
        return rig.event_types(self.log)

    def paired(self) -> bool:
        return rig.requests_paired(self.log)

    def idle(self) -> bool:
        return rig.apis_idle(self.apis)

    def close(self) -> None:
        self.log.close()


@pytest.fixture
def three(tmp_path: Path) -> Any:
    made: list[_Three] = []

    def make(**kw: Any) -> _Three:
        made.append(_Three(tmp_path / f"t{len(made)}", **kw))
        return made[-1]

    yield make
    for t in made:
        t.close()


HOW = pytest.mark.parametrize("how", ["sync", "async"])


def _cancelled(who: str, result: Any, error: BaseException | None) -> bool:
    """Did runner ``who`` end because the token of the context was set?"""
    if who == "agent_run":
        return isinstance(error, RunCancelledError)
    return error is None and (result.status, result.reason) == (
        Status.ABORTED,
        Reason.CANCELLED,
    )


def _roots(t: _Three) -> dict[str, list[str]]:
    """The event types of every conversation tree of the log, by the state it started in."""
    roots: dict[str, list[str]] = {}
    for cid in t.log.conversation_ids():
        events = list(t.log.read(cid))
        first = next(e["state"] for e in events if e.get("state"))
        roots[first] = [e["type"] for e in events]
    return roots

    # an agent that is the last runner ends as the value ``aborted/budget_spent`` on ``Agent`` (D-004 of plan
    # f2de25c6) where the removed classes raised: its legs are held by ``test_agent.py``


class TestNoGrant:
    """Invariant 1 across the three runners: a context carries no grant and no approver."""

    @staticmethod
    def _spy(monkeypatch: pytest.MonkeyPatch) -> list[set[str]]:
        """Every key set any ``API.update_context`` of the process was asked to write."""
        from fsm_llm import API

        writes: list[set[str]] = []
        original = API.update_context

        def spy(self: Any, conversation_id: str, update: dict[str, Any]) -> Any:
            writes.append(set(update))
            return original(self, conversation_id, update)

        monkeypatch.setattr(API, "update_context", spy)
        return writes

    def test_the_approver_spy_fires_for_an_agent_that_holds_the_approver(self) -> None:
        """The negative control: the detector of the row below is able to FAIL (the same two
        spies on an agent's OWN ``hitl`` are consulted)."""
        from fsm_llm.policy import HumanInTheLoop
        from tests import pattern_runs as pr

        asked: list[str] = []
        agent = Agent(
            "react",
            _agent_tools(flagged=True),
            **pr._config(),
            llm_interface=pr.ScriptedModel(),
            hitl=HumanInTheLoop(
                approval_policy=lambda c, x: asked.append("policy") or True,
                approval_callback=lambda q: asked.append("callback") or True,
            ),
        )
        agent.run(pr._TASK)
        assert {"policy", "callback"} <= set(asked)


# ---- API(context=) ------------------------------------------------


def _api_pieces() -> Any:
    """The offline FSM helpers of ``test_advance`` and the context classes (imported late: the
    module is large and the other classes need none of them)."""
    from fsm_llm.engine.context import CancelToken, RunBudget, RunContext
    from tests.test_fsm_llm import test_advance as adv

    return adv, CancelToken, RunBudget, RunContext


def _asked(llm: Any) -> int:
    """Model requests a ``_ScriptedLLM`` of ``test_advance`` was asked since its last reset."""
    return len(llm.field_requests) + len(llm.bulk_requests) + len(llm.response_requests)


def _ctx_api(
    llm: Any | None = None, *, fsm: dict[str, Any] | None = None, **context: Any
) -> tuple[Any, str, Any, Any]:
    """``(api, conversation_id, llm, context)``: an ``API`` built with ``context=`` over a scripted
    double, a conversation started and the double's request lists cleared."""
    from fsm_llm import API

    adv, _, _, RunContext = _api_pieces()
    llm = llm or adv._ScriptedLLM({"city": "Paris"})
    ctx = RunContext(llm_interface=llm, **context)
    api = API.from_definition(fsm or adv._trip_fsm(), context=ctx)
    cid, _ = api.start_conversation()
    llm.reset()
    return api, cid, llm, ctx


def _run_loop(api: Any, cid: str, how: str, **kw: Any) -> Any:
    """One bounded run through the sync name, the async twin, or either stream; chunks or results."""
    import asyncio

    kw.setdefault("max_steps", 10)
    if how == "run":
        return api.run_until_terminal(cid, **kw)
    if how == "arun":
        return asyncio.run(api.arun_until_terminal(cid, **kw))
    if how == "stream":
        return list(api.run_until_terminal_stream(cid, **kw))

    async def collect() -> list[str]:
        return [c async for c in api.arun_until_terminal_stream(cid, **kw)]

    return asyncio.run(collect())


_LOOPS = ("run", "arun", "stream", "astream")


@pytest.mark.usefixtures("no_model")
class TestApiTakesAContext:
    """The keyword, the duck check and the merge: what an ``API`` adopts and what it refuses."""

    def test_the_registry_is_the_targets(self) -> None:
        class Resolver:
            def resolve_target(self, target_id: str, *, conversation_id: Any = None):
                raise KeyError(target_id)

        resolver = Resolver()
        api, _, _, _ = _ctx_api(registry=resolver)
        assert api._targets is resolver
        assert _ctx_api()[0]._targets is None

    def test_a_factory_is_called_once_for_the_api(self) -> None:
        from fsm_llm import API

        adv, _, _, RunContext = _api_pieces()
        made: list[Any] = []

        def factory() -> Any:
            made.append(adv._ScriptedLLM({"city": "Paris"}))
            return made[-1]

        api = API.from_definition(
            adv._trip_fsm(), context=RunContext(llm_factory=factory)
        )
        cid, _ = api.start_conversation()
        api.run_until_terminal(cid, max_steps=5)
        api.run_until_terminal(cid, max_steps=5)
        assert len(made) == 1 and api.llm_interface is made[0]

    def test_a_factory_context_beside_an_explicit_interface_is_refused(self) -> None:
        from fsm_llm import API

        adv, _, _, RunContext = _api_pieces()
        with pytest.raises(ValueError, match="llm_interface"):
            API.from_definition(
                adv._trip_fsm(),
                llm_interface=adv._ScriptedLLM(),
                context=RunContext(llm_factory=adv._ScriptedLLM),
            )

    def test_a_context_that_is_not_one_is_refused_naming_what_is_missing(self) -> None:
        from unittest.mock import Mock

        from fsm_llm import API

        adv, _, _, _ = _api_pieces()
        llm = adv._ScriptedLLM()
        with pytest.raises(TypeError, match="resolve_llm"):
            API.from_definition(
                adv._trip_fsm(), llm_interface=llm, context=Mock(spec=[])
            )
        with pytest.raises(TypeError, match="step_hook"):
            API.from_definition(
                adv._trip_fsm(), llm_interface=llm, context=Mock(spec=["resolve_llm"])
            )
        with pytest.raises(TypeError, match="context"):
            API.from_definition(adv._trip_fsm(), llm_interface=llm, context="ctx")

    def test_context_none_is_no_context(self) -> None:
        from fsm_llm import API

        adv, _, _, _ = _api_pieces()
        llm = adv._ScriptedLLM({"city": "Paris"})
        api = API.from_definition(adv._trip_fsm(), llm_interface=llm, context=None)
        cid, _ = api.start_conversation()
        assert len(api.run_until_terminal(cid, max_steps=5)) == 2


@pytest.mark.usefixtures("no_model")
class TestApiRunLoopsComposeTheContextHook:
    """``run_until_terminal``, ``arun_until_terminal`` and both streams run ONE fresh context hook
    per call, before the caller's own ``before_step``, at each step and not at the ended-frame
    offer; the ledger counts the steps and a set token stops the run before the step."""

    @pytest.mark.parametrize("how", _LOOPS)
    def test_a_spent_ledger_stops_the_run_before_the_step_it_forbids(
        self, how: str
    ) -> None:
        from fsm_llm import RunBudgetExceededError

        _, _, RunBudget, _ = _api_pieces()
        ledger = RunBudget(max_steps=1)
        api, cid, _, _ = _ctx_api(budget=ledger)
        with pytest.raises(RunBudgetExceededError) as info:
            _run_loop(api, cid, how)
        assert (info.value.budget, info.value.limit) == ("steps", 1)
        assert api.get_current_state(cid) == "plan" and ledger.steps_taken == 1

    def test_one_ledger_over_two_conversations_of_two_apis(self) -> None:
        """Exact sharing: 2 + 1 steps are allowed by a ledger of 3 and the 4th is refused."""
        from fsm_llm import API, RunBudgetExceededError

        adv, _, RunBudget, RunContext = _api_pieces()
        ledger = RunBudget(max_steps=3)
        llm_a, llm_b = (adv._ScriptedLLM({"city": "Paris"}) for _ in range(2))
        first = API.from_definition(
            adv._trip_fsm(), context=RunContext(llm_interface=llm_a, budget=ledger)
        )
        second = API.from_definition(
            adv._trip_fsm(), context=RunContext(llm_interface=llm_b, budget=ledger)
        )
        cid_a, _ = first.start_conversation()
        cid_b, _ = second.start_conversation()
        assert len(first.run_until_terminal(cid_a, max_steps=10)) == 2
        with pytest.raises(RunBudgetExceededError):
            second.run_until_terminal(cid_b, max_steps=10)
        assert ledger.steps_taken == 3 and second.get_current_state(cid_b) == "plan"

    def test_with_no_ledger_and_no_caller_hook_the_loop_still_checks_the_token(
        self,
    ) -> None:
        from fsm_llm.engine.context import RunCancelledError

        api, cid, llm, ctx = _ctx_api()
        ctx.cancel.cancel()
        with pytest.raises(RunCancelledError):
            api.run_until_terminal(cid, max_steps=3)
        assert _asked(llm) == 0

    def test_each_run_takes_a_fresh_closure(self) -> None:
        """Kills a closure kept on the API: the second run would not be charged from step 1."""
        from fsm_llm import RunBudgetExceededError

        _, _, RunBudget, _ = _api_pieces()
        ledger = RunBudget(max_steps=10)
        api, cid, _, _ = _ctx_api(budget=ledger)
        with pytest.raises(RunBudgetExceededError):  # the call's own limit of one step
            api.run_until_terminal(cid, max_steps=1)
        api.run_until_terminal(cid, max_steps=1)
        assert ledger.steps_taken == 2


@pytest.mark.usefixtures("no_model")
class TestApiNarrowsEachRunNotTheLifetime:
    """O-4 of D-002: the limits of the context narrow each run-loop CALL; the lifetime turn budget
    of the conversation is the constructor's and is never read from the context.
    """

    def test_a_context_with_no_limit_changes_nothing(self) -> None:
        api, cid, _, _ = _ctx_api()
        assert len(api.run_until_terminal(cid, max_steps=10, max_seconds=100.0)) == 2

    def test_the_lifetime_turn_budget_is_never_read_from_the_context(self) -> None:
        """Kills M32: the context limit merged into the lifetime ``TurnBudget`` (the second
        ``converse`` below would raise, and ``_turn_budget`` would not be ``(None, None)``)."""
        from tests.test_fsm_llm.test_run_until_terminal import _loop_fsm

        api, cid, _, _ = _ctx_api(fsm=_loop_fsm(), max_steps=1, max_seconds=5.0)
        assert api._turn_budget == (None, None)
        for text in ("Paris", "again", "and again"):
            api.converse(text, cid)

    def test_an_explicit_lifetime_budget_of_the_api_still_applies(self) -> None:
        from fsm_llm import API, RunBudgetExceededError

        adv, _, _, RunContext = _api_pieces()
        llm = adv._ScriptedLLM({"city": "Paris"})
        api = API.from_definition(
            adv._trip_fsm(),
            context=RunContext(llm_interface=llm, max_steps=10),
            max_steps=1,
        )
        cid, _ = api.start_conversation()
        api.converse("Paris", cid)
        with pytest.raises(RunBudgetExceededError):
            api.converse("again", cid)


def _speaking_start_fsm() -> dict[str, Any]:
    """One state that speaks at its start: the greeting is one model call."""
    adv, _, _, _ = _api_pieces()
    return {
        "name": "hello",
        "description": "Greets",
        "initial_state": "hello",
        "states": {"hello": adv._state("hello", speaks=True)},
    }


@pytest.mark.usefixtures("no_model")
class TestApiRefusesAStoppedContextBeforeTheGreeting:
    """A cancelled or spent context spends no model call, not even the greeting."""

    def test_a_restore_of_a_snapshot_makes_no_model_call_and_is_not_refused(
        self,
    ) -> None:
        """A suppressed start (restore, resume) has no greeting: the check is the greeting's."""
        adv, _, _, RunContext = _api_pieces()
        from fsm_llm import API

        llm = adv._ScriptedLLM()
        ctx = RunContext(llm_interface=llm)
        api = API.from_definition(_speaking_start_fsm(), context=ctx)
        cid, _ = api.start_conversation()
        llm.reset()
        ctx.cancel.cancel()
        cid2, text = api.start_conversation(_suppress_start=True)
        assert cid2 != cid and text == "" and _asked(llm) == 0


class TestAdoptRunContextChecksTheClashFirst:
    """``adopt_run_context`` refuses a keyword that clashes with the context BEFORE it calls
    ``resolve_llm()`` (a user ``llm_factory`` may run, or raise, there). Plan 8525c797 step 11.
    """

    @staticmethod
    def _context(resolve: Any, *, event_log: Any = None, registry: Any = None) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(
            resolve_llm=resolve,
            step_hook=lambda: None,
            event_log=event_log,
            registry=registry,
            cancel=None,
            budget=None,
            max_steps=None,
            max_seconds=None,
        )

    def test_a_clash_on_the_log_is_refused_without_calling_the_factory(self) -> None:
        from fsm_llm.engine.api.helpers import adopt_run_context

        calls: list[int] = []
        ctx = self._context(lambda: calls.append(1), event_log=object())
        with pytest.raises(ValueError, match="event_log"):
            adopt_run_context(ctx, llm_interface=None, event_log=object(), targets=None)
        assert calls == []

    def test_a_factory_that_raises_does_not_mask_the_clash(self) -> None:
        from fsm_llm.engine.api.helpers import adopt_run_context

        def broken() -> Any:
            raise RuntimeError("factory down")

        ctx = self._context(broken, registry=object())
        with pytest.raises(ValueError, match="targets"):
            adopt_run_context(ctx, llm_interface=None, event_log=None, targets=object())

    def test_a_clash_on_the_interface_is_still_refused(self) -> None:
        from fsm_llm.engine.api.helpers import adopt_run_context

        ctx = self._context(lambda: object())
        with pytest.raises(ValueError, match="llm_interface"):
            adopt_run_context(ctx, llm_interface=object(), event_log=None, targets=None)
