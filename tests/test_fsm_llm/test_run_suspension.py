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
import inspect
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API, AdvanceResult, RunBudgetExceededError
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import TransitionEvaluationResult
from fsm_llm.engine.context import RunBudget, RunCancelledError, RunContext
from fsm_llm.handlers import HandlerTiming, create_handler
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

    One reply per step after the greeting, so step k sees k replies (the ``_Late`` double of
    ``tests/test_fsm_llm_synthesis/test_tools_stall.py``)."""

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
        "purpose": "loop",
        "say": "Still here.",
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


class TestTheRuleIsOnByDefault:
    def test_every_run_loop_defaults_to_the_constant(self, subtests):
        """Step 5 (D-013, D-020) turned the rule on: every loop takes ``dwell_steps`` keyword-only
        with the default ``DEFAULT_DWELL_STEPS``, a stalled run that names no ``dwell_steps``
        returns after three steps stamped, and ``dwell_steps=None`` keeps the old loop (the stall
        spends its budget and raises). Red on the parent (default ``None``). Kills: the default
        left off, a positional parameter, ``None`` not turning the rule off."""
        from fsm_llm.constants import DEFAULT_DWELL_STEPS

        for name in (*_RUNS, *_STREAMS):
            with subtests.test(name=name):
                parameter = inspect.signature(getattr(API, name)).parameters[
                    "dwell_steps"
                ]
                assert parameter.default == DEFAULT_DWELL_STEPS == 3
                assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        for entry in _RUNS:
            with subtests.test(entry=entry):
                api, cid = _start(_trip_fsm(), _ScriptedLLM())
                results = _run(api, cid, entry, max_steps=6)
                assert len(results) == 3 and results[-1].suspended is _NEEDS
                assert not api.has_conversation_ended(cid)
                api, cid = _start(_trip_fsm(), _ScriptedLLM())
                with pytest.raises(RunBudgetExceededError):
                    _run(api, cid, entry, max_steps=6, dwell_steps=None)

    def test_dwell_steps_is_checked_at_call_time(self, subtests):
        """``None`` or an int of at least 2; the streams refuse before their first ``next()``.
        Kills: a missing check, a bool or float taken as a count."""
        from fsm_llm.constants import DEFAULT_DWELL_STEPS

        assert DEFAULT_DWELL_STEPS == 3
        api, cid = _start(_trip_fsm(), _ScriptedLLM())
        calls = {
            "run_until_terminal": lambda n: api.run_until_terminal(
                cid, max_steps=5, dwell_steps=n
            ),
            "arun_until_terminal": lambda n: asyncio.run(
                api.arun_until_terminal(cid, max_steps=5, dwell_steps=n)
            ),
            "run_until_terminal_stream": lambda n: api.run_until_terminal_stream(
                cid, max_steps=5, dwell_steps=n
            ),
            "arun_until_terminal_stream": lambda n: api.arun_until_terminal_stream(
                cid, max_steps=5, dwell_steps=n
            ),
        }
        for name, call in calls.items():
            for bad in (1, 0, -3, True, False, 2.0, "3"):
                with subtests.test(name=name, bad=bad):
                    with pytest.raises(ValueError, match="dwell_steps"):
                        call(bad)
        assert api.get_conversation_history(cid) == []  # no step ran


class TestAStalledRunReturns:
    def test_it_returns_after_n_steps_with_the_stamp(self, subtests):
        """A state that waits for a key nobody sets: N steps, the last one stamped, not ended,
        and the conversation goes on once the input exists. Kills: no stop, a stop one round
        early or late, a stamp on another result, a stamp that ends the conversation."""
        for entry in _RUNS:
            for n in (2, 3, 5):
                with subtests.test(entry=entry, dwell_steps=n):
                    llm = _ScriptedLLM()
                    api, cid = _start(_trip_fsm(), llm)
                    results = _run(api, cid, entry, max_steps=20, dwell_steps=n)
                    assert [r.suspended for r in results] == [None] * (n - 1) + [_NEEDS]
                    assert not results[-1].ended and not api.has_conversation_ended(cid)
                    assert api.get_current_state(cid) == "collect"
                    llm.fields["city"] = "Paris"  # what it waited for
                    again = _run(api, cid, entry, max_steps=20, dwell_steps=n)
                    assert again[-1].ended and again[-1].suspended is None
                    assert [r.state_after for r in again] == ["plan", "done"]

    def test_a_state_that_only_speaks_stands_still(self, subtests):
        """The history is not compared: a reply at every step is no progress. Kills: the
        history (or the reply) in the view."""
        for entry in _RUNS:
            with subtests.test(entry=entry):
                llm = _Late(None)
                api = API.from_definition(_ask_fsm(), llm_interface=llm)
                cid, _ = api.start_conversation()
                results = _run(api, cid, entry, max_steps=10, dwell_steps=3)
                assert [r.response for r in results] == [llm.response_text] * 3
                assert results[-1].suspended is _NEEDS

    def test_a_self_loop_whose_counter_nothing_reads_stands_still(self, subtests):
        """D-019: ``say`` keeps the visit counter but no gate, ``set`` or input reads it, so a
        self-transition that only bumps it changes no later decision: the run stops after N
        steps where it used to spend its budget. Kills: the counter compared whatever the
        definition reads (the step-3 view)."""
        for entry in _RUNS:
            with subtests.test(entry=entry):
                fsm = _say_loop_fsm({"!!": [{"var": "ready"}]})
                api = API.from_definition(fsm, llm_interface=MockLLM2Interface())
                cid, _ = api.start_conversation()
                results = _run(api, cid, entry, max_steps=10, dwell_steps=3)
                assert [r.response for r in results] == ["Still here."] * 3
                assert [r.state_after for r in results] == ["loop"] * 3
                assert results[-1].suspended is _NEEDS
                assert not api.has_conversation_ended(cid)
                api.update_context(cid, {"ready": True})  # what it waited for
                again = _run(api, cid, entry, max_steps=10, dwell_steps=3)
                assert again[-1].ended and again[-1].state_after == "done"

    def test_progress_only_in_an_internal_key_is_no_progress(self):
        """The view holds the public data and ``_visits`` only (D-002): a handler that counts in
        ``_attempts`` and sets ``ready`` on its fourth call is stopped after three steps; with
        the rule off the same run ends. Kills: the raw context (internal keys) in the view."""

        def bump(context: dict[str, Any]) -> dict[str, Any]:
            attempts = int(context.get("_attempts", 0)) + 1
            return {"_attempts": attempts, **({"ready": True} if attempts >= 4 else {})}

        def run(dwell_steps: int | None) -> tuple[API, str, tuple[AdvanceResult, ...]]:
            handler = (
                create_handler("attempts").at(HandlerTiming.PRE_PROCESSING).do(bump)
            )
            api = API.from_definition(
                _waits_for("ready", "Gate", "wait"),
                llm_interface=MockLLM2Interface(),
                handlers=[handler],
            )
            cid, _ = api.start_conversation()
            return (
                api,
                cid,
                api.run_until_terminal(cid, max_steps=10, dwell_steps=dwell_steps),
            )

        api, cid, results = run(3)
        assert len(results) == 3 and results[-1].suspended is _NEEDS
        assert not api.has_conversation_ended(cid)
        api, cid, results = run(None)
        assert len(results) == 4 and api.has_conversation_ended(cid)


class TestProgressIsNoStall:
    def test_a_self_loop_that_bumps_visits_is_progress(self, subtests):
        """Only ``_visits`` moves for three steps (the gate reads it); with ``dwell_steps=2`` the
        loop still reaches its fourth visit. Kills: ``_visits`` left out of the view."""
        for entry in _RUNS:
            with subtests.test(entry=entry):
                api = API.from_definition(
                    _visits_loop_fsm(), llm_interface=MockLLM2Interface()
                )
                cid, _ = api.start_conversation()
                results = _run(api, cid, entry, max_steps=10, dwell_steps=2)
                assert [r.state_after for r in results] == ["loop"] * 3 + ["done"]
                assert results[-1].suspended is None
                assert api.has_conversation_ended(cid)

    def test_a_late_extraction_at_step_n_is_no_stall(self, subtests):
        """The answer at step N ends the run (N - 1 still steps before it); at step N + 1 it
        comes too late. Kills: a count that is one off either way."""
        for entry in _RUNS:
            for stays, ended in ((2, True), (3, False)):
                with subtests.test(entry=entry, stays=stays):
                    api = API.from_definition(_ask_fsm(), llm_interface=_Late(stays))
                    cid, _ = api.start_conversation()
                    results = _run(api, cid, entry, max_steps=10, dwell_steps=3)
                    assert len(results) == 3
                    assert api.has_conversation_ended(cid) is ended
                    assert results[-1].suspended is (None if ended else _NEEDS)

    def test_a_self_loop_whose_gate_reads_visits_reaches_its_exit(self, subtests):
        """D-019: with ``say`` keeping the counter and a gate that READS it (``visits.loop >=
        5``), each self-transition is progress and the run reaches ``done`` on step 5. Kills:
        the counter dropped from the view (the run would stop after three steps)."""
        for entry in _RUNS:
            with subtests.test(entry=entry):
                fsm = _say_loop_fsm({">=": [{"var": "visits.loop"}, 5]})
                api = API.from_definition(fsm, llm_interface=MockLLM2Interface())
                cid, _ = api.start_conversation()
                results = _run(api, cid, entry, max_steps=10, dwell_steps=3)
                assert [r.state_after for r in results] == ["loop"] * 4 + ["done"]
                assert results[-1].suspended is None and api.has_conversation_ended(cid)

    def test_a_push_is_progress(self):
        """A hook pushes, before step 2, a frame in the same state with the same data: only the
        frame id and the depth differ, and the count starts again. Kills: a view without the
        frame id and the depth."""
        api, cid = _start(_trip_fsm(), _ScriptedLLM())

        def push_before_two(step: int) -> None:
            if step == 2:
                api.push_fsm(cid, _trip_fsm())

        results = api.run_until_terminal(
            cid, max_steps=20, before_step=push_before_two, dwell_steps=2
        )
        assert len(results) == 4 and results[-1].suspended is _NEEDS
        assert api.get_stack_depth(cid) == 2


class TestTheScopeOfTheOwner:
    async def test_a_stuck_budgeted_call_child_is_no_stall(self):
        """The shape of ``TestForcedPop``: a ``call`` child with its own ``max_steps`` stands
        still for its whole budget; settle pops it ``aborted/budget_spent`` and the parent takes
        its failure edge. Its steps never count (the engine moves the child). Kills: no scope
        (the run would stop three steps into the child)."""
        flow = await _flow(
            config=_call(max_steps=5),
            known={_TARGET: _waits_for("ready")},
            handlers=False,
        )
        results = await flow.api.arun_until_terminal(
            flow.cid, max_steps=20, dwell_steps=3
        )
        assert flow.record() == _final("aborted", "budget_spent")
        assert flow.parent_state() == "apology" and flow.depth() == 1
        assert len(results) == 7  # the request, five child steps, the failure edge
        assert results[-1].suspended is None
        assert flow.api.has_conversation_ended(flow.cid)

    def test_a_frame_pushed_outside_a_call_is_counted(self):
        """A frame of ``push_fsm`` with a budget of its own is never popped by the engine, so
        its stall waits for outside input and counts. Kills: a scope by budget alone, or by
        depth (the run would go on until the frame's budget raises)."""
        api, cid = _start(_trip_fsm(), _ScriptedLLM())
        api.push_fsm(cid, _waits_for("ready"), max_steps=10)
        results = api.run_until_terminal(cid, max_steps=20, dwell_steps=3)
        assert len(results) == 3 and results[-1].suspended is _NEEDS
        assert api.get_stack_depth(cid) == 2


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

    def test_a_token_carried_only_by_before_step_is_not_read(self):
        """Known limit: the loop reads the token of ``API(context=)`` only. A caller whose token
        lives inside its own ``before_step`` reads its token after the return itself: since step
        5 the executables and ``reasoning.solve``, which pass ``context.step_hook()`` that way,
        do it through ``RunContext.raise_if_stopped`` (D-020; their rows are in
        ``test_executable_adapters.py`` and ``test_engine_scripted.py``). Fails when the loop
        learns to read such a token: then remove this row and its doc sentence."""
        context = RunContext()
        check = context.step_hook()
        api, cid = _start(_trip_fsm(), _ScriptedLLM())

        def hook(step: int) -> None:
            check(step)
            if step == 3:
                context.cancel.cancel()

        results = api.run_until_terminal(
            cid, max_steps=10, before_step=hook, dwell_steps=3
        )
        assert results[-1].suspended is _NEEDS and context.cancel.cancelled


class TestTheStoppingRoundIsNoStep:
    def test_it_runs_no_hook_and_charges_no_ledger(self, subtests):
        """Three steps, three hook calls, three charges: the round that stops runs neither the
        context hook nor ``before_step``. Kills: the rule asked after the hooks (a charge and a
        hook call for a step that never runs)."""
        for entry in _RUNS:
            with subtests.test(entry=entry):
                context = RunContext(budget=RunBudget())
                api, cid = _start(_trip_fsm(), _ScriptedLLM(), context=context)
                seen: list[int] = []
                results = _run(
                    api,
                    cid,
                    entry,
                    max_steps=10,
                    before_step=seen.append,
                    dwell_steps=3,
                )
                assert len(results) == 3 and results[-1].suspended is _NEEDS
                assert seen == [1, 2, 3] and context.budget.steps_taken == 3

    def test_the_stamp_is_built_through_validation(self):
        """``model_copy(update=)`` skips the validator of ``AdvanceResult``; the stamp does not:
        a reason that is no suspension, or a result that ended, is refused. Kills: a stamp
        through ``model_copy``."""
        from fsm_llm.engine.api.run import _stamped

        fields: dict[str, Any] = {
            "state_before": "a",
            "state_after": "a",
            "transition_outcome": TransitionEvaluationResult.BLOCKED,
            "response": "r",
            "ended": False,
        }
        assert _stamped(AdvanceResult(**fields), _NEEDS) == AdvanceResult(
            **fields, suspended=_NEEDS
        )
        with pytest.raises(ValidationError):
            _stamped(AdvanceResult(**fields), Reason.CANCELLED)
        with pytest.raises(ValidationError):
            _stamped(AdvanceResult(**{**fields, "ended": True}), _NEEDS)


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
