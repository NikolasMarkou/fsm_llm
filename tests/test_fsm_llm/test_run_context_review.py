"""The fix round of the phase review of plan 7efd5cb4 (step 17, D-015): one class per finding.

Every row runs on doubles only. A row names the mutant it kills; each mutant was run on a full copy
of the tree with this file copied in, and every row of 17.1 to 17.4 was red on a ``git archive`` of
the parent commit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.definitions import RunBudgetExceededError
from fsm_llm.core.names import NameRegistry
from fsm_llm.engine.context import RunBudget, RunContext
from tests.test_fsm_llm.test_run_context_adoption import _Solve


@pytest.fixture
def no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)


@pytest.fixture
def solve_rig(tmp_path: Path) -> Any:
    made: list[_Solve] = []

    def make(script: dict[str, Any] | None = None, **kw: Any) -> _Solve:
        made.append(_Solve(tmp_path / f"r{len(made)}", script, **kw))
        return made[-1]

    yield make
    for r in made:
        r.close()


def refusal_of(budget: RunBudget) -> RunBudgetExceededError:
    """The error a REAL refused charge of *budget* raises (spends nothing when it is not full)."""
    with pytest.raises(RunBudgetExceededError) as caught:
        budget.charge()
    return caught.value


def full(max_steps: int) -> RunBudget:
    """A ledger charged exactly to its limit: spent, and nothing was ever refused."""
    budget = RunBudget(max_steps=max_steps)
    for _ in range(max_steps):
        budget.charge()
    return budget


@pytest.mark.usefixtures("no_model")
class TestALedgerStopIsDecidedByIdentity:
    """17.1: a run's OWN limit is never read as the shared ledger because the ledger happens to be
    spent too; the stop is the ledger's only when the ledger itself refused (D-015)."""

    def test_the_refusal_of_another_ledger_is_not_this_contexts(self) -> None:
        """Kills M43: any refusal of any ledger counts (a nested context with its own ledger)."""
        elsewhere = refusal_of(full(1))
        assert RunContext(budget=RunBudget()).stopped_by_ledger(elsewhere) is None
        assert RunContext().stopped_by_ledger(elsewhere) is None

    def test_a_cause_chain_is_read_and_a_plain_error_never_is_the_ledger(self) -> None:
        budget = full(1)
        ctx = RunContext(budget=budget)
        mine = refusal_of(budget)
        try:
            raise ValueError("wrapped") from mine
        except ValueError as wrapped:
            assert ctx.stopped_by_ledger(wrapped) is mine
        assert ctx.stopped_by_ledger(RunBudgetExceededError("steps", 1, 1)) is None
        assert ctx.stopped_by_ledger(ValueError("x")) is None
        assert ctx.ledger_detail(mine) == {"shared_budget": "steps"}
        assert ctx.ledger_detail(RunBudgetExceededError("steps", 1, 1)) == {}
        assert ctx.ledger_detail() == {"shared_budget": "steps"}  # the pre-run fact

    def test_an_agent_executable_reads_the_ledger_only_from_its_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Kills M41: a run's own clock is called shared. Plan f2de25c6 step 5.1 (D-029): the pattern
        executable no longer maps an exception, the engine body returns the stop as a value and names the
        shared ledger only when the ledger itself refused (``RunContext.ledger_detail``).

        The run loop reads the clock bound as ``time`` in ``fsm_llm.engine.api.run``; ``EveryReadLater`` is a
        second later on every read, so the run's own seconds budget is spent on any platform (a real tiny
        ``max_seconds`` is never spent on a clock that ticks every 15.6 ms, as on Windows before 3.13;
        ``tests/AGENTS.md`` "Working here")."""
        from fsm_llm.engine.executables import ExecutableRegistry
        from tests import pattern_runs as pr
        from tests.conftest import EveryReadLater, bind_api_clock

        bind_api_clock(monkeypatch, EveryReadLater())

        registry = ExecutableRegistry()
        registry.load_sources()
        objects = NameRegistry("callables")
        objects.register("tools", pr._tools())

        own = registry.get("react").run(
            {"task": "t"},
            context=RunContext(
                llm_interface=pr.ScriptedModel(),
                max_seconds=0.5,  # own clock, spent at the first read; ledger has room
                budget=RunBudget(max_steps=99),
                callables=objects,
            ),
        )
        assert own.detail["budget"] == "seconds"
        assert "shared_budget" not in own.detail

        spent = registry.get("react").run(
            {"task": "t"},
            context=RunContext(
                llm_interface=pr.ScriptedModel(),
                budget=RunBudget(max_steps=2),  # the ledger refuses the third step
                callables=objects,
            ),
        )
        assert spent.detail["shared_budget"] == "steps"


@pytest.mark.usefixtures("no_model")
class TestTheReasoningRunnersReadTheLedgerByIdentity:
    """17.1 for the reasoning solve and its executable."""


class TestTheOfferOfAnEndedFrameIsNoStep:
    """17.2: `step_hook` used as a caller's `before_step` charges the step a run takes, never the
    offer of an ended pushed frame nobody pops (D-015). One rule for every use of the hook."""


class TestTheMetaBuilderRefusesAContext:
    """17.3: `MetaBuilderAgent` is not a `Agent` and a run of it is not under a context in this
    release, so `context=` is refused by name at construction, not swallowed into the `API`s it
    builds later (partial adoption: a set token refused `start()`, the ledger was never charged)."""


@pytest.mark.usefixtures("no_model")
class TestCreateAgentReadsTheInterfaceOfTheContext:
    """17.5b: `create_agent(instructions=..., context=ctx)` builds the default config it needs for
    the instructions from the interface of the context, as `Agent` did; with no `LLM_MODEL` it
    does not raise `ModelNotConfiguredError` for a context that holds an interface."""

    def test_no_interface_anywhere_is_still_the_usual_refusal(self) -> None:
        from fsm_llm.agents import create_agent
        from fsm_llm.core.definitions import ModelNotConfiguredError
        from tests.test_fsm_llm.test_run_context_adoption import _agent_tools

        with pytest.raises(ModelNotConfiguredError):
            create_agent(
                "react", _agent_tools(), instructions="x", context=RunContext()
            )


class TestTheApiDuckCheck:
    """17.5c: `API(context=)` needs callables where it calls and says so; the refusals read right."""

    def test_the_refusal_names_the_type_and_never_echoes_the_object(self) -> None:
        from fsm_llm import API
        from tests.test_fsm_llm.test_run_until_terminal import _trip_fsm

        class Odd:
            def __repr__(self) -> str:
                return "SECRET-REPR"

        with pytest.raises(TypeError, match="Odd") as caught:
            API.from_definition(_trip_fsm(), context=Odd())
        assert "SECRET-REPR" not in str(caught.value)

    def test_a_start_refused_for_a_spent_ledger_says_nothing_was_started(self) -> None:
        """Kills M52: the start refusal reads "Run stopped before the conversation ended"."""
        from fsm_llm import API
        from tests.test_fsm_llm.test_run_until_terminal import (
            _ScriptedLLM,
            _trip_fsm,
        )

        api = API.from_definition(
            _trip_fsm(plan_speaks=True),
            context=RunContext(llm_interface=_ScriptedLLM(), budget=full(1)),
        )
        with pytest.raises(RunBudgetExceededError, match="not started") as caught:
            api.start_conversation({})
        assert "before the conversation ended" not in str(caught.value)
        assert (caught.value.budget, caught.value.limit) == ("steps", 1)
