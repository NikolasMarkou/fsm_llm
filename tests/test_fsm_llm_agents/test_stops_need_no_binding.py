"""A run-ending error needs no hook binding: the holder of a run is read whenever a private primitive filled it.

A worker or sub-run of ``orchestrator``, ``adapt`` or ``self_consistency`` that stops (a spent budget or clock, a
cancel) leaves the stop in the holder of the attempt's scope; ``Agent._held_stop`` ends the run with it as the
value ``aborted/budget_spent`` (``detail["budget"]``, ``detail["limit"]``) or ``aborted/cancelled``. The shipped
files bind no hook, and a copy that binds none gets the same value. A ``max_iterations`` FORCED stop shares status
and reason with a spent budget, so each row that has a worker result is paired with one: it names no budget and
has the ``stop_reason`` ``max_iterations``.

``self_consistency`` has no pair: its samples are single greetings, never a run that can be forced.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from fsm_llm.agents import Agent, pattern_primitives, self_consistency_steps
from fsm_llm.agents import agent as agent_module
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.exceptions import AgentTimeoutError
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.executable import (
    ExecutableEnvelope,
    parse_executable,
)
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunCancelledError
from tests import pattern_runs as runs
from tests.conftest import EveryReadLater, bind_api_clock
from tests.pattern_runs import FieldExtractionResponse, ScriptedModel

from .test_adapt import _AdaptLLM


def _unbound(name: str) -> ExecutableEnvelope:
    """The shipped file *name*, which names no handler."""
    envelope = parse_executable(pf.load_document(name))
    assert isinstance(envelope, ExecutableEnvelope)
    return envelope


class _Clock:
    """The ``time`` of ``fsm_llm.engine.api``: every extraction of the model costs ``step`` seconds."""

    def __init__(self, step: float = 0.0) -> None:
        self.now, self.step = 1000.0, step

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


class _Slow(ScriptedModel):
    """A model that never ends the loop and whose every extraction costs one fake second."""

    def __init__(self, clock: _Clock) -> None:
        super().__init__(terminate_at=None)
        self.clock = clock

    def extract_field(self, request: Any) -> Any:
        self.clock.now += 1.0
        return super().extract_field(request)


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


def _forced_worker() -> RunResult:
    """A REAL react run that ``max_iterations`` forced to stop: the answer ships."""
    result = Agent(
        "react",
        runs._tools(),
        llm_interface=ScriptedModel(terminate_at=None),
        max_iterations=2,
    ).run("w")
    assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
    assert result.detail["stop_reason"] == "max_iterations"
    assert "budget" not in result.detail
    return result


def _spent_worker(monkeypatch: pytest.MonkeyPatch) -> RunResult:
    """A REAL react run whose own clock ran out: no answer, the budget named."""
    result = Agent(
        "react",
        runs._tools(),
        llm_interface=_Slow(_bound_clock(monkeypatch)),
        timeout_seconds=2.0,
        max_iterations=50,
    ).run("w")
    assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
    assert result.detail["budget"] == "seconds"
    return result


def _bound_clock(monkeypatch: pytest.MonkeyPatch, step: float = 0.0) -> _Clock:
    clock = _Clock(step)
    bind_api_clock(monkeypatch, clock)
    return clock


def _orchestrator(worker: Any, **kw: Any) -> tuple[Agent, list[str]]:
    started: list[str] = []

    def counted(subtask: str) -> Any:
        started.append(subtask)
        return worker(subtask)

    agent = Agent(
        _unbound("orchestrator"),
        worker_factory=counted,
        llm_interface=_Three(),
        max_iterations=3,
        **kw,
    )
    return agent, started


class TestAnOrchestratorWithNoBindingStillEndsWithTheWorkersStop:
    @pytest.mark.parametrize(
        "error, status, reason, budget",
        [
            (AgentTimeoutError(7.0), Status.ABORTED, Reason.BUDGET_SPENT, "seconds"),
            (RunCancelledError(), Status.ABORTED, Reason.CANCELLED, None),
        ],
    )
    def test_a_workers_raised_stop_is_the_value_of_the_run(
        self, error: Exception, status: Status, reason: Reason, budget: str | None
    ) -> None:
        def worker(subtask: str) -> Any:
            raise error

        agent, started = _orchestrator(worker)
        result = agent.run(runs._TASK)

        assert started == ["a"]
        assert (result.status, result.reason) == (status, reason)
        if budget is not None:
            assert result.detail["budget"] == budget
            assert result.detail["limit"] == 7.0

    def test_the_spent_clock_of_a_real_worker_and_a_forced_stop_are_told_apart(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        forced, spent = _forced_worker(), _spent_worker(monkeypatch)
        # the pair shares status and reason and differs in `stop_reason` and the budget it names
        assert (forced.status, forced.reason) == (spent.status, spent.reason)
        assert forced.detail["stop_reason"] == "max_iterations"
        assert "budget" not in forced.detail and spent.detail["budget"] == "seconds"

        agent, started = _orchestrator(lambda s: forced)
        by_forced = agent.run(runs._TASK)
        assert started == ["a", "b", "c"]
        assert "budget" not in by_forced.detail

        agent, started = _orchestrator(lambda s: spent)
        by_spent = agent.run(runs._TASK)
        assert started == ["a"]
        assert (by_spent.status, by_spent.reason) == (
            Status.ABORTED,
            Reason.BUDGET_SPENT,
        )
        assert by_spent.detail["budget"] == "seconds"
        assert by_spent.detail["limit"] == spent.detail["limit"]


class _Subtasks:
    """Replaces ``sub_run`` of the adapt primitive: every subtask returns the one *outcome*."""

    def __init__(self, outcome: RunResult) -> None:
        self.outcome, self.ran = outcome, []

    def __call__(self, agent: Any, subtask: str, depth: int) -> RunResult:
        self.ran.append(subtask)
        return self.outcome


def _adapt(monkeypatch: pytest.MonkeyPatch, outcome: RunResult) -> tuple[Any, list]:
    subtasks = _Subtasks(outcome)
    monkeypatch.setattr(pattern_primitives, "sub_run", subtasks)
    agent = Agent(
        _unbound("adapt"),
        model="mock-model",
        max_iterations=6,
        max_depth=1,
        llm_interface=_AdaptLLM(),
    )
    return agent.run("root task"), subtasks.ran


class TestAdaptWithNoBindingStillEndsWithTheSubRunsStop:
    def test_a_spent_budget_of_a_sub_run_ends_the_run_with_its_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spent = _spent_worker(monkeypatch)

        result, ran = _adapt(monkeypatch, spent)

        assert ran == ["good sub"]
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["budget"] == "seconds"
        assert result.detail["limit"] == spent.detail["limit"]

    def test_a_cancel_of_a_sub_run_ends_the_run_cancelled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cancelled = RunResult(status=Status.ABORTED, reason=Reason.CANCELLED)

        result, ran = _adapt(monkeypatch, cancelled)

        assert ran == ["good sub"]
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)

    def test_a_forced_stop_of_a_sub_run_is_an_answer_and_the_others_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, ran = _adapt(monkeypatch, _forced_worker())

        assert ran == ["good sub", "bad sub"]
        assert "budget" not in result.detail

    def test_the_real_sub_run_with_no_time_left_ends_the_run_with_its_clock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # the engine's own clock is frozen, so only the deadline `sub_run` reads (the real clock) is spent
        _bound_clock(monkeypatch)

        class _Late(_AdaptLLM):
            def extract_field(self, request: Any) -> Any:
                if request.field_name == "subtasks":
                    time.sleep(0.15)
                return super().extract_field(request)

        result = Agent(
            _unbound("adapt"),
            model="mock-model",
            max_iterations=6,
            max_depth=1,
            timeout_seconds=0.1,
            llm_interface=_Late(),
        ).run("root task")

        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["budget"] == "seconds" and result.detail["limit"] == 0.1


class TestSelfConsistencyWithNoBindingStillEndsWithTheSamplesStop:
    def test_a_spent_deadline_before_a_sample_ends_the_run_with_its_clock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The engine's clock is frozen: only the sample's deadline can expire.
        _bound_clock(monkeypatch)
        # The deadline and its reader take a clock that moves on every read, so a
        # coarse platform tick (15.6 ms on Windows) cannot leave it unspent.
        later = EveryReadLater()
        monkeypatch.setattr(agent_module, "time", later)
        monkeypatch.setattr(self_consistency_steps, "time", later)

        result = Agent(
            _unbound("self_consistency"),
            model="mock-model",
            num_samples=3,
            max_workers=1,
            timeout_seconds=0.001,
            llm_interface=ScriptedModel(),
        ).run("q")

        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["budget"] == "seconds" and result.detail["limit"] == 0.001


class TestTheConsumersOfAHeldStopTakeItForAStop:
    """The value a held stop gives is read by a swarm: it never takes it for an answer."""

    @staticmethod
    def _stopping_worker(subtask: str) -> Any:
        raise AgentTimeoutError(7.0)

    def test_a_swarm_member_with_no_binding_ends_the_swarm_with_the_held_stop(
        self,
    ) -> None:
        from fsm_llm.agents.swarm import SwarmAgent

        member = Agent(
            _unbound("orchestrator"),
            worker_factory=self._stopping_worker,
            llm_interface=_Three(),
            max_iterations=3,
        )

        class _Next:
            calls = 0

            def run(self, task: str, initial_context: Any = None) -> RunResult:
                self.calls += 1
                return RunResult(status=Status.OK, answer="b")

        b = _Next()
        result = SwarmAgent({"a": member, "b": b}, entry_agent="a").run(runs._TASK)

        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["budget"] == "seconds" and b.calls == 0
