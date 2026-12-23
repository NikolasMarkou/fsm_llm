"""The dwell rule of the bounded run loops (plan 9ee64bbc step 3; decisions D-014 to D-017, D-019).

With ``dwell_steps=N``, ``run_until_terminal``, ``arun_until_terminal`` and the two streams
return, without ending, once N steps in a row changed nothing at the top of the stack: the same
frame, state, depth, public data and, when the definition reads ``visits``, ``_visits`` (step 5,
D-019: a counter nothing reads is no progress). The last ``AdvanceResult`` then carries
``suspended=Reason.NEEDS_USER_INPUT``; a stream just ends. The rule is on by default
(``DEFAULT_DWELL_STEPS``, 3, since step 5); ``dwell_steps=None`` turns it off. It is
asked after both budget checks and before the hooks, so a budget spent in the same round still
raises and the stopping round is no step and charges no ledger; a pending cancel, a spent ledger
and a spent lifetime budget of the top win over it. A step taken at a budgeted child that settle
pops restarts the count (the owner's scope, D-015). Each row names the mutant it kills.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from fsm_llm import API, AdvanceResult, RunBudgetExceededError
from fsm_llm.core.codes import Reason
from fsm_llm.engine.context import RunBudget, RunCancelledError, RunContext
from fsm_llm.testing import MockLLM2Interface
from tests.conftest import bind_api_clock
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.test_advance import _ScriptedLLM, _start, _trip_fsm
from tests.test_fsm_llm.test_call_settle import _TARGET, _final, _flow
from tests.test_fsm_llm.test_call_state import _call
from tests.test_fsm_llm.test_fsm_lock_order import (
    _RecLock,
    _Recording,
    _short,
    order_problems,
)
from tests.test_fsm_llm.test_run_until_terminal import _FakeClock, _loop_fsm

_NEEDS = Reason.NEEDS_USER_INPUT
_RUNS = ("run_until_terminal", "arun_until_terminal")
_STREAMS = ("run_until_terminal_stream", "arun_until_terminal_stream")


def _run(api: API, cid: str, entry: str, **kwargs: Any) -> tuple[AdvanceResult, ...]:
    """One bounded run through *entry*: the sync loop, or its async twin under ``asyncio.run``."""
    if entry == "run_until_terminal":
        return api.run_until_terminal(cid, **kwargs)
    return asyncio.run(api.arun_until_terminal(cid, **kwargs))


def _stream(api: API, cid: str, entry: str, **kwargs: Any) -> list[str]:
    """The chunks of one streamed run through *entry* (sync, or async under ``asyncio.run``)."""
    if entry == "run_until_terminal_stream":
        return list(api.run_until_terminal_stream(cid, **kwargs))

    async def drain() -> list[str]:
        return [chunk async for chunk in api.arun_until_terminal_stream(cid, **kwargs)]

    return asyncio.run(drain())


class _Late(MockLLM2Interface):
    """Extracts nothing for the first ``stays`` steps, then the answer (never with ``None``).

    One reply per step after the greeting, so step k sees k replies."""

    def __init__(self, stays: int | None) -> None:
        super().__init__({})
        self.stays = stays

    def extract_field(self, request: Any) -> Any:
        replies = sum(1 for name, _ in self.call_history if name == "generate_response")
        late = self.stays is not None and replies > self.stays
        self.extraction_data = {"answer": "42"} if late else {}
        return super().extract_field(request)


class _JumpLLM(_ScriptedLLM):
    """``_ScriptedLLM`` whose next field extraction moves the fake clock 100 s once armed."""

    def __init__(self, clock: _FakeClock) -> None:
        super().__init__()
        self.clock = clock
        self.armed = False

    def extract_field(self, request: Any) -> Any:
        if self.armed:
            self.armed = False
            self.clock.advance(100)
        return super().extract_field(request)


def _ask_fsm() -> dict[str, Any]:
    """``ask`` speaks at every step and leaves for ``done`` once ``answer`` is extracted."""
    answered = [{"description": "answered", "requires_context_keys": ["answer"]}]
    return kc._fsm(
        "Ask",
        "ask",
        kc._state(
            "ask",
            response_instructions="Ask for the answer",
            field_extractions=[
                {
                    "field_name": "answer",
                    "field_type": "str",
                    "extraction_instructions": "the answer",
                }
            ],
            transitions=[kc._go("done", priority=1, conditions=answered)],
        ),
        kc._state("done", response_instructions=""),
    )


def _visits_loop_fsm() -> dict[str, Any]:
    """A silent self-loop that leaves on its fourth visit: before that only ``_visits`` moves."""
    fourth = [
        {
            "description": "fourth visit",
            "logic": {">=": [{"var": "visits.loop"}, 4]},
        }
    ]
    return kc._fsm(
        "VisitsLoop",
        "loop",
        kc._state(
            "loop",
            response_instructions="",
            transitions=[
                kc._go("done", priority=1, conditions=fourth),
                kc._go("loop", priority=2),
            ],
        ),
        kc._state("done", response_instructions=""),
    )


def _say_loop_fsm(exit_logic: dict[str, Any]) -> dict[str, Any]:
    """``loop`` speaks with ``say`` (no model call) and transitions to itself until
    *exit_logic* passes; ``say`` keeps the visit counter whether or not a gate reads it."""
    leave = [{"description": "leave", "logic": exit_logic}]
    loop = {
        "id": "loop",
        "description": "loop",
        "conversation": {
            "purpose": "loop",
            "say": "Still here.",
        },
        "transitions": [
            kc._go("done", priority=1, conditions=leave),
            kc._go("loop", priority=2),
        ],
    }
    return kc._fsm("SayLoop", "loop", loop, kc._state("done", response_instructions=""))


def _waits_for(key: str, name: str = "Stuck", first: str = "c1") -> dict[str, Any]:
    """A silent state that leaves only once the public key *key* is set."""
    return kc._fsm(
        name,
        first,
        kc._state(
            first,
            response_instructions="",
            transitions=[
                kc._go("c2", conditions=kc._when(key, {"!!": [{"var": key}]}))
            ],
        ),
        kc._state("c2", response_instructions=""),
    )


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    fake = _FakeClock()
    bind_api_clock(monkeypatch, fake)
    return fake


class TestTheScopeOfTheOwner:
    async def test_a_stuck_budgeted_call_child_is_no_stall(self):
        """The shape of ``TestForcedPop``: a ``call`` child with its own ``max_steps`` stands
        still for its whole budget; settle pops it ``aborted/budget_spent`` and the parent takes
        its failure edge. Its steps never count (the engine moves the child). Kills: no scope
        (the run would stop three steps into the child)."""
        flow = await _flow(
            config=_call(max_steps=5),
            known={_TARGET: _waits_for("ready")},
            answers=False,
        )
        results = await flow.api.arun_until_terminal(
            flow.cid, max_steps=20, dwell_steps=3
        )
        assert flow.record() == _final("aborted", "budget_spent")
        assert flow.parent_state() == "apology" and flow.depth() == 1
        assert len(results) == 7  # the request, five child steps, the failure edge
        assert results[-1].suspended is None
        assert flow.api.has_conversation_ended(flow.cid)


class TestOtherStopsComeFirst:
    def test_a_steps_budget_spent_in_the_same_round_still_raises(self, subtests):
        """``max_steps == N``: the budget is checked before the rule in round N + 1; one more
        step of budget and the rule stops the run. Kills: the rule asked before the budgets."""
        for entry in _RUNS:
            with subtests.test(entry=entry):
                api, cid = _start(_trip_fsm(), _ScriptedLLM())
                with pytest.raises(RunBudgetExceededError) as spent:
                    _run(api, cid, entry, max_steps=3, dwell_steps=3)
                assert (spent.value.budget, spent.value.steps_done) == ("steps", 3)
                api, cid = _start(_trip_fsm(), _ScriptedLLM())
                results = _run(api, cid, entry, max_steps=4, dwell_steps=3)
                assert len(results) == 3 and results[-1].suspended is _NEEDS

    def test_a_seconds_budget_spent_in_the_same_round_still_raises(self, clock):
        """Step 3 spends the clock; round 4 raises for the seconds budget, not the rule. Kills:
        the rule asked before the seconds check."""
        llm = _JumpLLM(clock)
        api, cid = _start(_trip_fsm(), llm)

        def arm(step: int) -> None:
            llm.armed = step == 3

        with pytest.raises(RunBudgetExceededError) as spent:
            api.run_until_terminal(
                cid, max_steps=10, max_seconds=50, before_step=arm, dwell_steps=3
            )
        assert (spent.value.budget, spent.value.steps_done) == ("seconds", 3)

    def test_a_spent_lifetime_budget_of_the_top_still_raises(self):
        """The census row of ``test_turn_budgets.py``: the lifetime budget is charged inside the
        step, so the rule reads ``turn_budget_spent`` before it returns. Kills: a return in
        round 4 with the budget spent."""
        api, cid = _start(_trip_fsm(), _ScriptedLLM(), max_steps=3)
        with pytest.raises(RunBudgetExceededError) as spent:
            api.run_until_terminal(cid, max_steps=10, dwell_steps=3)
        assert (spent.value.limit, spent.value.steps_done) == (3, 3)

    def test_a_set_cancel_token_still_raises(self):
        """The token of ``API(context=)`` is set during round 3; round 4 raises
        ``RunCancelledError`` from the context hook, before any charge. Kills: the rule
        returning over a set token."""
        context = RunContext(budget=RunBudget())
        api, cid = _start(_trip_fsm(), _ScriptedLLM(), context=context)

        def cancel_in_three(step: int) -> None:
            if step == 3:
                context.cancel.cancel()

        with pytest.raises(RunCancelledError):
            api.run_until_terminal(
                cid, max_steps=10, before_step=cancel_in_three, dwell_steps=3
            )
        assert context.budget.steps_taken == 3
        assert not api.has_conversation_ended(cid)

    def test_a_spent_ledger_still_raises(self):
        """A shared ledger of three steps under ``API(context=)``: round 4 raises the ledger's
        own refusal, as with no rule. Kills: the rule returning over a spent ledger."""
        context = RunContext(budget=RunBudget(max_steps=3))
        api, cid = _start(_trip_fsm(), _ScriptedLLM(), context=context)
        with pytest.raises(RunBudgetExceededError) as refused:
            api.run_until_terminal(cid, max_steps=10, dwell_steps=3)
        assert context.stopped_by_ledger(refused.value) is not None
        assert context.budget.steps_taken == 3


class TestTheStreamJustEnds:
    def test_a_stream_stopped_by_the_rule_ends_with_no_error(self, subtests):
        """The stream yields one reply per step and ends; the caller tells a stop from an end
        by ``has_conversation_ended`` (D-016). A stream that names no ``dwell_steps`` stops the
        same way (the default, step 5); with the rule off (``None``) the same stall raises.
        Kills: a stream that ignores ``dwell_steps`` or raises at the stop."""
        for entry in _STREAMS:
            with subtests.test(entry=entry):
                llm = _Late(None)
                api = API.from_definition(_ask_fsm(), llm_interface=llm)
                cid, _ = api.start_conversation()
                chunks = _stream(api, cid, entry, max_steps=10, dwell_steps=3)
                assert chunks == [llm.response_text] * 3
                assert not api.has_conversation_ended(cid)
                assert _stream(api, cid, entry, max_steps=10) == [llm.response_text] * 3
                with pytest.raises(RunBudgetExceededError):
                    _stream(api, cid, entry, max_steps=4, dwell_steps=None)


class TestThePureRead:
    def test_the_rule_takes_no_conversation_lock(self):
        """The same moving run with the rule on and off takes the same conversation locks in
        the same order, and only more ``_lock`` reads: the view goes through ``peek_turn`` and
        ``copy_raw_context_data``, never a reader that waits for a turn. Kills: a view read
        through ``get_data`` or ``get_current_state``."""

        def locks(dwell_steps: int | None) -> tuple[list[str], list[str]]:
            api, cid = _start(_loop_fsm(), _ScriptedLLM())
            manager = api.fsm_manager
            events: list[tuple[str, str, int]] = []
            manager._lock = _RecLock("lock", manager._lock, events)  # type: ignore[assignment]
            manager._conversation_locks = _Recording(  # type: ignore[assignment]
                manager._conversation_locks, events
            )
            with pytest.raises(RunBudgetExceededError):
                api.run_until_terminal(cid, max_steps=6, dwell_steps=dwell_steps)
            assert order_problems(events) == []
            return _short(events, names=("conv",)), _short(events, names=("lock",))

        conv_off, lock_off = locks(None)
        conv_on, lock_on = locks(2)
        assert conv_on == conv_off and len(lock_on) > len(lock_off)
