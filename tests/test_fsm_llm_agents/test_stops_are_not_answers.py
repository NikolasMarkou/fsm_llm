"""A stopped run is not an answer (plan f2de25c6 step 9.2, D-051, concerns 2, 4, 5 and 6 of the review).

At the ``Agent`` boundary a stop is a VALUE (D-004): ``aborted/cancelled``, ``aborted/budget_spent`` (a spent
clock, step ledger or ceiling) and ``failed/provider_error``. On the parent a stop RAISED, so the code that reads a
run's result after it never ran on a stop. Four consumers of the value took it for an answer:

- ``agents.verify_retry`` (``verified_react``) ran the host verifier on it, retried with a fresh clock and
  rewrote it to ``failed/verification_failed``;
- ``agents.memory_remember`` (``auto_memory``) stored nothing when the run stopped (it stored the raw task only
  when the run raised);
- ``SwarmAgent`` and ``adapt_subtasks`` (through ``run_guards.ending_error_of``) read a ``max_iterations`` FORCED
  stop, which ships an answer and maps to the same ``aborted/budget_spent``, as a spent budget and stopped;
- ``orchestrator`` kept delegating after a worker stopped.

The tell between a forced stop and a spent budget is ``detail``: a spent budget names ``budget`` (the engine's
stop); a forced stop has the ``stop_reason`` ``max_iterations`` and no ``budget``.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from fsm_llm.agents import Agent, run_guards
from fsm_llm.agents.adapt_subtasks import adapt_subtasks
from fsm_llm.agents.run_guards import RunEndingErrorHolder, ending_error_of
from fsm_llm.agents.swarm import SwarmAgent
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import CancelToken, RunContext
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.conftest import bind_api_clock
from tests.pattern_runs import FieldExtractionResponse, ScriptedModel

_FACT = "My name is Ada. Remember it."


class _FakeClock:
    """The ``time`` of ``fsm_llm.engine.api``: every extraction of the model costs ``step`` seconds."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


class _Slow(ScriptedModel):
    """A model that never ends the loop and whose every extraction costs one fake second."""

    def __init__(self, clock: _FakeClock) -> None:
        super().__init__(terminate_at=None)
        self.clock = clock

    def extract_field(self, request: Any) -> Any:
        self.clock.now += 1.0
        return super().extract_field(request)


def _slow(monkeypatch: pytest.MonkeyPatch) -> _Slow:
    clock = _FakeClock()
    bind_api_clock(monkeypatch, clock)
    return _Slow(clock)


def _cancelled() -> RunContext:
    token = CancelToken()
    token.cancel()
    return RunContext(cancel=token)


def _forced(**outputs: Any) -> RunResult:
    """What an ``Agent`` run returns when ``max_iterations`` forced the stop: the answer ships."""
    return RunResult(
        status=Status.ABORTED,
        reason=Reason.BUDGET_SPENT,
        answer="partial",
        outputs=outputs,
        detail={"stop_reason": "max_iterations"},
    )


def _spent(budget: str = "steps") -> RunResult:
    return RunResult(
        status=Status.ABORTED,
        reason=Reason.BUDGET_SPENT,
        detail={"budget": budget, "limit": 3},
    )


def _cancel_value() -> RunResult:
    return RunResult(status=Status.ABORTED, reason=Reason.CANCELLED)


def _outage() -> RunResult:
    return RunResult(status=Status.FAILED, reason=Reason.PROVIDER_ERROR)


class TestTheTwoPredicates:
    """``is_forced_stop`` and ``run_stopped`` of ``run_guards``: the one rule the consumers share."""

    @pytest.mark.parametrize(
        "result", [_spent(), _spent("seconds"), _cancel_value(), _outage()]
    )
    def test_the_engines_stops_are_stops(self, result: RunResult) -> None:
        assert run_guards.run_stopped(result) is True
        assert run_guards.is_forced_stop(result) is False

    def test_a_forced_max_iterations_stop_is_an_answer_not_a_stop(self) -> None:
        assert run_guards.is_forced_stop(_forced()) is True
        assert run_guards.run_stopped(_forced()) is False
        assert ending_error_of(_forced()) is None

    def test_a_stop_that_names_a_budget_is_a_stop_whatever_its_stop_reason(
        self,
    ) -> None:
        both = RunResult(
            status=Status.ABORTED,
            reason=Reason.BUDGET_SPENT,
            detail={"budget": "seconds", "limit": 1.0, "stop_reason": "max_iterations"},
        )
        assert run_guards.is_forced_stop(both) is False
        assert run_guards.run_stopped(both) is True
        assert ending_error_of(both) is not None

    def test_an_ordinary_verdict_is_no_stop(self, subtests) -> None:
        for result in [
            RunResult(status=Status.OK, answer="x"),
            RunResult(status=Status.FAILED, detail={"stop_reason": "no_result"}),
            RunResult(status=Status.FAILED, detail={"stop_reason": "stalled"}),
        ]:
            with subtests.test(result=result):
                assert run_guards.run_stopped(result) is False

    def test_a_shared_ledger_stop_is_a_stop(self) -> None:
        result = RunResult(
            status=Status.ABORTED,
            reason=Reason.BUDGET_SPENT,
            detail={"shared_budget": "steps"},
        )
        assert run_guards.run_stopped(result) is True


class TestVerifyRetryLeavesAStopAlone:
    """Concern 2: the verifier never runs on a stop, a stop is never retried or rewritten."""

    @staticmethod
    def _agent(verified: list[str], model: ScriptedModel, **kw: Any) -> Agent:
        def verifier(answer: str, context: Any) -> bool:
            verified.append(answer)
            return False  # rejects whatever it is shown

        return Agent(
            "verified_react",
            runs._tools(),
            llm_interface=model,
            verification_fn=verifier,
            **kw,
        )

    def test_a_cancelled_run_is_returned_as_cancelled(self) -> None:
        verified: list[str] = []
        model = ScriptedModel()
        result = self._agent(verified, model, context=_cancelled()).run(runs._TASK)
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert verified == [] and model.log == []

    def test_a_spent_clock_ends_the_run_once_with_the_budget_left_in_place(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        verified: list[str] = []
        model = _slow(monkeypatch)
        result = self._agent(
            verified, model, timeout_seconds=3.0, max_iterations=50
        ).run(runs._TASK)
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["budget"] == "seconds"
        assert "verification_failed" not in str(result.detail)
        assert verified == []
        # one attempt: a second one would start with a full new clock and ask the model again
        requests = len(model.log)
        assert 0 < requests <= 12

    def test_a_cancel_in_the_middle_of_the_run_is_not_verified_or_retried(
        self,
    ) -> None:
        token = CancelToken()
        verified: list[str] = []
        ran: list[str] = []
        tools = ToolRegistry()

        def search(**kwargs: Any) -> str:
            ran.append("search")
            token.cancel()
            return "found"

        tools.register_function(
            search,
            name="search",
            description="Search",
            parameter_schema={"properties": {"x": {"type": "string"}}},
        )
        agent = Agent(
            "verified_react",
            tools,
            llm_interface=ScriptedModel(terminate_at=None),
            verification_fn=lambda a, c: (verified.append(a), False)[1],
            max_iterations=4,
            context=RunContext(cancel=token),
        )
        result = agent.run(runs._TASK)
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert verified == [] and ran == ["search"]

    def test_a_provider_stop_is_returned_as_it_is(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        verified: list[str] = []
        attempts: list[str] = []

        async def attempt(
            self: Any, task: str, initial_context: Any, scope: Any
        ) -> Any:
            attempts.append(task)
            return _outage()

        monkeypatch.setattr(Agent, "_arun_once", attempt)
        result = self._agent(verified, ScriptedModel()).run(runs._TASK)
        assert (result.status, result.reason) == (Status.FAILED, Reason.PROVIDER_ERROR)
        assert verified == [] and len(attempts) == 1

    def test_a_forced_stop_ships_an_answer_and_the_verifier_still_judges_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        verified: list[str] = []

        async def attempt(
            self: Any, task: str, initial_context: Any, scope: Any
        ) -> Any:
            return _forced()

        monkeypatch.setattr(Agent, "_arun_once", attempt)
        result = self._agent(verified, ScriptedModel()).run(runs._TASK)
        assert verified == ["partial", "partial"]  # an attempt and its one retry
        assert result.detail["stop_reason"] == "verification_failed"


class _Memory:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, text: str, metadata: Any = None) -> None:
        self.items.append(text)

    def search(self, query: str, k: int = 3) -> list[Any]:
        return []


class TestMemoryRemembersWhatTheUserSaidWhenARunStops:
    """Concern 6: the raw task is stored for a run that stopped (it was, when the run raised)."""

    def _agent(self, memory: _Memory, model: ScriptedModel, **kw: Any) -> Agent:
        return Agent(
            "auto_memory",
            runs._tools(),
            memory=memory,
            llm_interface=model,
            **kw,
        )

    def test_core_time_budget_ending_the_run_still_stores_the_raw_task(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        memory = _Memory()
        model = _slow(monkeypatch)
        result = self._agent(memory, model, timeout_seconds=2.0, max_iterations=50).run(
            _FACT
        )
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.answer is None
        assert memory.items == [_FACT]

    def test_a_cancelled_run_stores_the_raw_task(self) -> None:
        memory = _Memory()
        result = self._agent(memory, ScriptedModel(), context=_cancelled()).run(_FACT)
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert memory.items == [_FACT]

    def test_a_stop_that_still_has_an_answer_stores_the_interaction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        memory = _Memory()

        async def attempt(
            self: Any, task: str, initial_context: Any, scope: Any
        ) -> Any:
            return _forced()  # a forced stop ships its answer

        monkeypatch.setattr(Agent, "_arun_once", attempt)
        self._agent(memory, ScriptedModel()).run(_FACT)
        assert memory.items == [f"Q: {_FACT}\nA: partial"]

    def test_a_normal_run_still_stores_the_interaction(self) -> None:
        memory = _Memory()
        result = self._agent(memory, ScriptedModel()).run(_FACT)
        assert result.answer
        assert memory.items == [f"Q: {_FACT}\nA: {result.answer}"]


class _Member:
    """A swarm member: a fixed result, counted."""

    def __init__(self, result: RunResult) -> None:
        self.result = result
        self.calls = 0

    def run(self, task: str, initial_context: Any = None) -> RunResult:
        self.calls += 1
        return self.result


class TestSwarmTellsAForcedStopFromASpentBudget:
    """Concern 4, swarm: a forced stop hands off as the parent's member did; a real stop ends the swarm."""

    def test_a_member_that_hit_max_iterations_still_hands_off(self) -> None:
        a = _Member(_forced(next_agent="b"))
        b = _Member(RunResult(status=Status.OK, answer="b done"))
        result = SwarmAgent({"a": a, "b": b}, entry_agent="a").run("task")
        assert (a.calls, b.calls) == (1, 1)
        assert result.status is Status.OK and result.answer == "b done"
        assert result.outputs["_swarm_handoff_count"] == 1

    @pytest.mark.parametrize("stop", [_spent(), _spent("seconds"), _cancel_value()])
    def test_a_member_that_stopped_ends_the_swarm_with_its_own_value(
        self, stop: RunResult
    ) -> None:
        a = _Member(stop.model_copy(update={"outputs": {"next_agent": "b"}}))
        b = _Member(RunResult(status=Status.OK, answer="b done"))
        result = SwarmAgent({"a": a, "b": b}, entry_agent="a").run("task")
        assert b.calls == 0
        assert (result.status, result.reason) == (stop.status, stop.reason)

    def test_a_real_member_that_is_cancelled_ends_the_swarm_as_cancelled(self) -> None:
        member = Agent(
            "react", runs._tools(), llm_interface=ScriptedModel(), context=_cancelled()
        )
        b = _Member(RunResult(status=Status.OK, answer="b"))
        result = SwarmAgent({"a": member, "b": b}, entry_agent="a").run(runs._TASK)
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert b.calls == 0


class TestAdaptTellsAForcedStopFromASpentBudget:
    def _run(self, first: RunResult) -> tuple[list[str], RunEndingErrorHolder]:
        ran: list[str] = []

        def run_subtask(text: str, depth: int) -> RunResult:
            ran.append(text)
            if text == "a":
                return first
            return RunResult(status=Status.OK, answer="done " + text)

        holder = RunEndingErrorHolder()
        adapt_subtasks(
            {"subtasks": ["a", "b", "c"], "operator": "AND"}, run_subtask, 3, holder
        )
        return ran, holder

    def test_a_forced_stop_of_a_subtask_does_not_stop_the_others(self) -> None:
        ran, holder = self._run(_forced())
        assert ran == ["a", "b", "c"] and holder.error is None

    @pytest.mark.parametrize("stop", [_spent(), _cancel_value()])
    def test_a_spent_budget_or_a_cancel_stops_the_others(self, stop: RunResult) -> None:
        ran, holder = self._run(stop)
        assert ran == ["a"] and holder.error is not None


class _Three(ScriptedModel):
    """An orchestrator model that plans three subtasks."""

    def extract_field(self, request: Any) -> Any:
        if request.field_name == "subtasks":
            self._note("extract_field", request)
            return FieldExtractionResponse(
                field_name="subtasks",
                value=["a", "b", "c"],
                confidence=0.9,
                reasoning="m",
                is_valid=True,
            )
        return super().extract_field(request)


class TestOrchestratorStopsDelegatingWhenAWorkerStops:
    """Concern 5: a worker built the documented way (``Agent(...).run``) returns its stop as a value."""

    @staticmethod
    def _run(stop: RunResult) -> tuple[list[str], RunResult]:
        started: list[str] = []

        def worker(subtask: str) -> RunResult:
            started.append(subtask)
            return stop

        agent = Agent(
            "orchestrator",
            worker_factory=worker,
            llm_interface=_Three(),
            max_iterations=3,
        )
        return started, agent.run(runs._TASK)

    @pytest.mark.parametrize(
        "stop, status, reason",
        [
            (_spent(), Status.ABORTED, Reason.BUDGET_SPENT),
            (_spent("seconds"), Status.ABORTED, Reason.BUDGET_SPENT),
            (_cancel_value(), Status.ABORTED, Reason.CANCELLED),
        ],
    )
    def test_the_first_stopped_worker_ends_the_round_and_the_run(
        self, stop: RunResult, status: Status, reason: Reason
    ) -> None:
        started, result = self._run(stop)
        assert started == ["a"]
        assert (result.status, result.reason) == (status, reason)

    def test_a_forced_stop_of_a_worker_is_a_worker_answer(self) -> None:
        started, _ = self._run(_forced())
        assert started == ["a", "b", "c"]

    def test_a_real_agent_worker_with_a_set_token_stops_the_round(self) -> None:
        started: list[str] = []
        context = _cancelled()

        def worker(subtask: str) -> RunResult:
            started.append(subtask)
            return Agent(
                "react", runs._tools(), llm_interface=ScriptedModel(), context=context
            ).run(subtask)

        result = Agent(
            "orchestrator",
            worker_factory=worker,
            llm_interface=_Three(),
            max_iterations=3,
        ).run(runs._TASK)
        assert started == ["a"]
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)

    def test_the_orchestrators_own_cancel_starts_no_worker(self) -> None:
        started: list[str] = []

        def worker(subtask: str) -> RunResult:
            started.append(subtask)
            return RunResult(status=Status.OK, answer="ok")

        result = Agent(
            "orchestrator",
            worker_factory=worker,
            llm_interface=_Three(),
            context=_cancelled(),
        ).run(runs._TASK)
        assert started == []
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)

    def test_the_orchestrators_own_spent_clock_is_a_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _FakeClock()
        bind_api_clock(monkeypatch, clock)

        class _SlowThree(_Three):
            def extract_field(self, request: Any) -> Any:
                clock.now += 1.0
                return super().extract_field(request)

        result = Agent(
            "orchestrator",
            worker_factory=lambda s: RunResult(status=Status.OK, answer=s),
            llm_interface=_SlowThree(),
            timeout_seconds=2.0,
            max_iterations=5,
        ).run(runs._TASK)
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["budget"] == "seconds"


class TestSwarmMemberTimeout:
    def test_a_member_whose_clock_is_spent_ends_the_swarm_with_its_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        member = Agent(
            "react",
            runs._tools(),
            llm_interface=_slow(monkeypatch),
            timeout_seconds=2.0,
            max_iterations=50,
        )
        b = _Member(RunResult(status=Status.OK, answer="b"))
        result = SwarmAgent({"a": member, "b": b}, entry_agent="a").run(runs._TASK)
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["budget"] == "seconds" and b.calls == 0
