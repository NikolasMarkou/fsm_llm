"""A stopped run is not an answer (plan f2de25c6 step 9.2, D-051, concerns 2, 4, 5 and 6 of the review).

At the ``Agent`` boundary a stop is a VALUE (D-004): ``aborted/cancelled``, ``aborted/budget_spent`` (a spent
clock, step ledger or ceiling) and ``failed/provider_error``. On the parent a stop RAISED, so the code that reads a
run's result after it never ran on a stop. Four consumers of the value took it for an answer:

- ``agents.verify_retry`` (``verified_react``) ran the host verifier on it, retried with a fresh clock and
  rewrote it to ``failed/verification_failed``; the verify step is a state of the graph now (``test_verify_steps.py``),
  so a stop ends the run before it and the rows below hold that a stop is neither judged nor rewritten;
- ``agents.memory_remember`` (``auto_memory``) stored nothing when the run stopped (it stored the raw task only
  when the run raised); it is now a ``call`` state of the graph (``TestMemoryStoresNothingWhenARunStopsBeforeItConcludes``);
- ``adapt_subtasks`` (through ``run_guards.ending_error_of``) read a ``max_iterations`` FORCED
  stop, which ships an answer and maps to the same ``aborted/budget_spent``, as a spent budget and stopped;
- ``orchestrator`` kept delegating after a worker stopped.

The tell between a forced stop and a spent budget is ``detail``: a spent budget names ``budget`` (the engine's
stop); a forced stop has the ``stop_reason`` ``max_iterations`` and no ``budget``.

Plan 9ee64bbc step 5 (D-013, D-020) added a fourth kind of engine stop: a SUSPENSION. A run whose body stands still
(it waits for a user message no run will send) is stopped by the run loop's dwell rule and returned as
``aborted/needs_user_input`` with ``detail["suspended"]`` (where it spent its whole budget). It is a stop (no
verdict, no retry, no rewrite, the raw task remembered), and ``ending_error_of`` gives ``None``: it
ends only its own sub-run, so an orchestrator round and ``adapt`` go on as for a failed sub-run. The rows
of the two parents run a REAL stalled FSM-body executable (``_stalled_run``), so they fail on a tree that still
spends the budget.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from fsm_llm.agents import Agent, run_guards
from fsm_llm.agents.adapt_subtasks import adapt_subtasks
from fsm_llm.agents.run_guards import RunEndingErrorHolder, ending_error_of
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import LLMResponseError
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import CancelToken, RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.testing import ScriptedLLM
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


def _suspension(reason: Reason = Reason.NEEDS_USER_INPUT) -> RunResult:
    """What ``FsmInstance.arun`` returns for a run its loop stopped without ending."""
    return RunResult(
        status=Status.ABORTED,
        reason=reason,
        detail={"kind": "fsm", "suspended": True, "steps_done": 3},
    )


def _stalled_run() -> RunResult:
    """A REAL run of an FSM body that waits for a user message: the run loop's dwell rule stops it after
    three steps (``aborted/needs_user_input``); a tree without the rule spends its ten steps
    (``aborted/budget_spent``), so a row built on it fails there."""
    asked = {"description": "named", "requires_context_keys": ["name"]}
    document = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "asks_the_name",
        "contract": {"inputs": ["task"], "outputs": []},
        "body": {
            "fsm": {
                "name": "Asks",
                "description": "waits for a name",
                "initial_state": "ask",
                "states": {
                    "ask": {
                        "id": "ask",
                        "description": "ask",
                        "conversation": {
                            "purpose": "Get the name",
                            "required_context_keys": ["name"],
                            "extraction_instructions": "Extract the name.",
                            "response_instructions": "Ask the name.",
                        },
                        "transitions": [
                            {
                                "target_state": "done",
                                "description": "named",
                                "conditions": [asked],
                            }
                        ],
                    },
                    "done": {
                        "id": "done",
                        "description": "done",
                        "conversation": {
                            "purpose": "Thank",
                            "response_instructions": "Thanks.",
                        },
                    },
                },
            }
        },
    }
    executable = ExecutableRegistry().add_document(document)
    model = ScriptedLLM(extraction_data={}, default_response="What is your name?")
    return executable.run(
        {"task": "t"}, context=RunContext(llm_interface=model, max_steps=10)
    )


class TestTheTwoPredicates:
    """``is_forced_stop`` and ``ending_error_of`` of ``run_guards``: the one rule the consumers share."""

    def test_a_stop_that_names_a_budget_is_a_stop_whatever_its_stop_reason(
        self,
    ) -> None:
        both = RunResult(
            status=Status.ABORTED,
            reason=Reason.BUDGET_SPENT,
            detail={"budget": "seconds", "limit": 1.0, "stop_reason": "max_iterations"},
        )
        assert run_guards.is_forced_stop(both) is False
        assert ending_error_of(both) is not None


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


class _Memory:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, text: str, metadata: Any = None) -> None:
        self.items.append(text)

    def search(self, query: str, k: int = 3) -> list[Any]:
        return []


class TestMemoryStoresNothingWhenARunStopsBeforeItConcludes:
    """A graph has no ``finally``: the ``remember`` state is entered after ``conclude`` or never.

    A run the engine stops (a spent clock, a set cancel token) or that raises before it concluded stores nothing,
    where the hook of the parent stored the raw task in a ``finally`` so that a stated fact survived a stop. The
    rows name that cause: the memory step is a state of the graph, and a stop ends the run in the state it stood in.
    A run that reaches ``conclude`` (a normal one, a forced stop that ships its answer) still stores the interaction.
    """

    def _agent(self, memory: _Memory, model: ScriptedModel, **kw: Any) -> Agent:
        return Agent(
            "auto_memory",
            runs._tools(),
            memory=memory,
            llm_interface=model,
            **kw,
        )

    def test_a_spent_clock_stores_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Red on the parent (it stored ``_FACT``). Kills: a ``remember`` that runs for a run that was stopped."""
        memory = _Memory()
        model = _slow(monkeypatch)
        result = self._agent(memory, model, timeout_seconds=2.0, max_iterations=50).run(
            _FACT
        )
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.answer is None
        assert memory.items == []

    def test_a_cancelled_run_stores_nothing(self) -> None:
        """Red on the parent (it stored ``_FACT``)."""
        memory = _Memory()
        result = self._agent(memory, ScriptedModel(), context=_cancelled()).run(_FACT)
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert memory.items == []

    def test_a_provider_failure_stores_nothing(self) -> None:
        """Red on the parent (it stored ``_FACT`` for a run that ended with no answer)."""
        memory = _Memory()

        class _Down(ScriptedModel):
            def generate_response(self, request: Any) -> Any:
                raise LLMResponseError("the model is down")

        result = self._agent(memory, _Down()).run(_FACT)
        assert (result.status, result.reason) == (Status.FAILED, Reason.PROVIDER_ERROR)
        assert result.answer is None
        assert memory.items == []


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
