"""The ``wait`` form in the engine and ``API.notify`` (plan 9ee64bbc step 9; D-029).

A ``wait`` state only DECIDES, on arrival or in Pass 1: the handler-only ``running`` record
``{status, state, mode: wait}``. A notice sent with ``API.notify`` waits in the conversation's
inbox until a waiting state takes it in ``settle``, after the turn committed: the record becomes
``ok`` with the payload as ``value`` and the declared ``returns`` merge, and the next step routes
on it. The run loops ask the top's record every round BEFORE the budgets: a waiting top gets one
settle and the run returns with ``awaiting_notice`` (``get_suspension`` tells it, also for a run
that returned ``()``). Every row runs the real core with scripted doubles; each names the mutant
it kills. The lock-order, turn-gate and cancel rows of the form are in ``test_fsm_lock_order.py``,
``test_turn_gate.py`` and ``test_async_cancel.py``. The names new in this step are imported inside the rows that need
them, so on a tree without the form each row fails on its own.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from fsm_llm import API
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMError
from fsm_llm.engine.context import RunBudget, RunCancelledError, RunContext
from fsm_llm.engine.executables import ExecutableRegistry, FsmBodyExecutable
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.test_executable_adapters import _doc, _needs_user

_AWAITING = Reason.AWAITING_NOTICE
_STATUS = {"var": "wait_result.status"}


def _edge(target: str, priority: int, logic: Any) -> dict[str, Any]:
    return kc._go(target, priority=priority, conditions=kc._when("wait_result", logic))


def _definition(
    initial: str = "start", hold: dict[str, Any] | None = None, **wait: Any
) -> dict[str, Any]:
    """``start`` -> ``hold`` (waits for ``paid``) -> ``done`` on ``ok``, ``sorry`` on a failure;
    *wait* adds fields to the wait config, *hold* to the state; with ``initial="hold"`` there is
    no ``start``. Every state speaks (the scripted reply)."""
    state = kc._state(
        "hold",
        wait={"notice": "paid", "on_failure": "sorry", **wait},
        transitions=[
            _edge("done", 1, {"==": [_STATUS, "ok"]}),
            _edge("sorry", 2, {"in": [_STATUS, ["failed", "aborted"]]}),
        ],
    )
    state.update(hold or {})
    start = [kc._state("start", transitions=[kc._go("hold")])]
    fsm = kc._fsm(
        "Hold",
        initial,
        *(start if initial == "start" else []),
        state,
        kc._state("done"),
        kc._state("sorry"),
    )
    if (
        "correlation_key" in wait
    ):  # the key is host-owned: listed, so no extraction writes it
        fsm["handler_only_keys"] = [wait["correlation_key"]]
    return fsm


def _llm() -> ScriptedLLM:
    return ScriptedLLM(default_response="r")


def _api(definition: dict[str, Any] | None = None, **kw: Any) -> API:
    kw.setdefault("llm_interface", _llm())
    return API.from_definition(definition or _definition(), **kw)


def _waiting(
    definition: dict[str, Any] | None = None, seed: Any = None, **kw: Any
) -> tuple[API, str]:
    """An API and a conversation whose run stopped at ``hold``, waiting for ``paid``."""
    api = _api(definition, **kw)
    cid, _ = api.start_conversation(seed)
    results = api.run_until_terminal(cid, max_steps=10)
    assert results[-1].suspended is _AWAITING
    return api, cid


def _record(api: API, cid: str, key: str = "wait_result") -> Any:
    frame = api.conversation_stacks[cid][-1].conversation_id
    return api.fsm_manager.copy_raw_context_data(frame).get(key)


def _inbox(api: API, cid: str) -> list[dict[str, Any]]:
    return list(api._inbox.get(cid) or ())


class TestTheRecord:
    def test_the_arrival_writes_the_running_record_and_the_run_returns_awaiting_notice(
        self,
    ):
        """Kills: no arrival decision (no record: the dwell rule would stop after 3 steps with
        ``needs_user_input``), no stamp, a record that is not handler-only-shaped."""
        for entry in ("run_until_terminal", "arun_until_terminal"):
            api = _api()
            cid, _ = api.start_conversation()
            run = getattr(api, entry)(cid, max_steps=10)
            results = asyncio.run(run) if entry.startswith("a") else run
            assert [(r.state_before, r.state_after) for r in results] == [
                ("start", "hold")
            ]
            assert results[-1].suspended is _AWAITING and not results[-1].ended
            assert _record(api, cid) == {
                "status": "running",
                "state": "hold",
                "mode": "wait",
            }
            assert api.get_suspension(cid) is _AWAITING
            assert not api.has_conversation_ended(cid)
            assert all("user" not in turn for turn in api.get_conversation_history(cid))

    def test_a_conversation_that_begins_at_the_wait_writes_it_in_pass_1(self):
        """No transition enters the initial state: Pass 1 of the first step decides."""
        api = _api(_definition("hold"))
        cid, _ = api.start_conversation()
        assert _record(api, cid) is None and api.get_suspension(cid) is None
        results = api.run_until_terminal(cid, max_steps=10)
        assert len(results) == 1 and results[0].state_after == "hold"
        assert results[0].suspended is _AWAITING
        assert _record(api, cid)["status"] == "running"

    def test_a_run_that_starts_waiting_returns_nothing_and_get_suspension_tells_it(
        self,
    ):
        """``()`` is also what an ended run returns: ``get_suspension`` tells them apart.
        Kills: a probe that steps a waiting top (BLOCKED steps, then the dwell rule)."""
        api, cid = _waiting()
        assert api.run_until_terminal(cid, max_steps=10) == ()
        assert api.get_suspension(cid) is _AWAITING
        api.notify(cid, "paid")
        assert api.run_until_terminal(cid, max_steps=10)[-1].state_after == "done"
        assert api.run_until_terminal(cid, max_steps=10) == ()
        assert api.get_suspension(cid) is None and api.has_conversation_ended(cid)

    def test_a_waiting_run_spends_no_budget(self):
        """The probe is asked before both budgets: with one step allowed, the round after it
        returns instead of raising. Kills: the probe asked after the budgets."""
        api = _api()
        cid, _ = api.start_conversation()
        results = api.run_until_terminal(cid, max_steps=1)
        assert results[-1].suspended is _AWAITING
        assert api.run_until_terminal(cid, max_steps=1) == ()  # again: nothing spent

    def test_the_stopping_round_runs_no_hook_and_charges_no_ledger(self):
        context = RunContext(budget=RunBudget())
        api = _api(context=context)
        cid, _ = api.start_conversation()
        seen: list[int] = []
        results = api.run_until_terminal(cid, max_steps=10, before_step=seen.append)
        assert results[-1].suspended is _AWAITING
        assert seen == [1] and context.budget.steps_taken == 1

    def test_a_stream_just_ends_and_get_suspension_names_why(self):
        api = _api(_definition(hold={"response_instructions": "Waiting."}))
        cid, _ = api.start_conversation()
        chunks = list(api.run_until_terminal_stream(cid, max_steps=10))
        assert "".join(chunks) == "r"
        assert not api.has_conversation_ended(cid)
        assert api.get_suspension(cid) is _AWAITING

    def test_advance_stamps_the_step_that_leaves_the_conversation_waiting(self):
        """Kills: ``aadvance`` without the stamp."""
        api = _api()
        cid, _ = api.start_conversation()
        step = api.advance(cid)
        assert (step.state_after, step.suspended) == ("hold", _AWAITING)
        api.notify(cid, "paid")
        assert api.advance(cid).suspended is None


class TestNotify:
    def test_a_notice_to_a_waiting_conversation_is_taken_at_once(self):
        """Kills: a notify that only queues (the record stays ``running``)."""
        api, cid = _waiting(_definition(returns={"receipt": "value.receipt"}))
        assert api.notify(cid, "paid", {"receipt": "R-1"}) is None
        assert _record(api, cid) == {
            "status": "ok",
            "state": "hold",
            "value": {"receipt": "R-1"},
            "mode": "wait",
        }
        assert api.get_data(cid)["receipt"] == "R-1"
        assert api.get_suspension(cid) is None and _inbox(api, cid) == []
        assert api.run_until_terminal(cid, max_steps=10)[-1].state_after == "done"

    def test_the_inbox_keeps_a_copy_of_the_payload(self):
        api = _api(_definition(returns={"got": "value"}))
        cid, _ = api.start_conversation()
        payload = {"items": [1, 2]}
        api.notify(cid, "paid", payload)  # nothing waits yet: queued
        payload["items"].append(3)
        api.run_until_terminal(cid, max_steps=10)
        assert api.get_data(cid)["got"] == {"items": [1, 2]}

    def test_a_return_the_payload_cannot_give_fails_the_wait_and_merges_nothing(self):
        api, cid = _waiting(_definition(returns={"receipt": "value.receipt"}))
        api.notify(cid, "paid", {"other": 1})
        record = _record(api, cid)
        assert (record["status"], record["reason"]) == ("failed", "return_keys_missing")
        assert "receipt" not in api.get_data(cid) and "value" not in record
        assert api.run_until_terminal(cid, max_steps=10)[-1].state_after == "sorry"

    def test_what_notify_refuses_and_queues_nothing(self, subtests):
        from fsm_llm.constants import MAX_NOTICE_PAYLOAD_CHARS

        api, cid = _waiting()
        deep: Any = 0
        for _ in range(40):
            deep = [deep]
        cases: dict[str, tuple[Any, ...]] = {
            "blank name": ("",),
            "name with a dash": ("pay-ment",),
            "name of 65 characters": ("n" * 65,),
            "name that is no text": (5,),
            "a set": ("paid", {1}),
            "nan": ("paid", {"x": float("nan")}),
            "a tuple": ("paid", (1, 2)),
            "a key that is no text": ("paid", {1: "a"}),
            "an object": ("paid", object()),
            "too deep": ("paid", deep),
            "too large": ("paid", "x" * (MAX_NOTICE_PAYLOAD_CHARS + 1)),
        }
        for label, args in cases.items():
            with subtests.test(label):
                with pytest.raises(ValueError):
                    api.notify(cid, *args)
        for label, correlation in {
            "a bool": True,
            "blank": "",
            "a float": 1.5,
            "a list": [],
            "257 characters": "c" * 257,
        }.items():
            with subtests.test(f"correlation {label}"):
                with pytest.raises(ValueError, match="correlation"):
                    api.notify(cid, "paid", correlation=correlation)
        with subtests.test("unknown conversation"):
            with pytest.raises(ValueError, match="Unknown conversation"):
                api.notify("nobody", "paid")
        assert _inbox(api, cid) == [] and _record(api, cid)["status"] == "running"
        assert "nobody" not in api._inbox

    def test_a_full_inbox_refuses_the_new_notice_and_drops_none(self):
        from fsm_llm.constants import MAX_NOTICE_INBOX

        api, cid = _waiting()
        for index in range(MAX_NOTICE_INBOX):
            api.notify(
                cid, "other", index
            )  # the state waits for `paid`: all stay queued
        with pytest.raises(FSMError, match="full"):
            api.notify(cid, "paid")
        assert [e["payload"] for e in _inbox(api, cid)] == list(range(MAX_NOTICE_INBOX))
        assert _record(api, cid)["status"] == "running"

    def test_a_notice_never_becomes_a_user_message(self):
        """A conversation that stands still for a user message (``needs_user_input``, never a
        stored state): the notice is queued, the history gets no user turn and the next run
        stands still again. Kills: a notice sent as a message (``converse``)."""
        api = _api(_needs_user(), llm_interface=ScriptedLLM(default_response="Name?"))
        cid, _ = api.start_conversation()
        assert api.run_until_terminal(cid, max_steps=10)[-1].suspended is (
            Reason.NEEDS_USER_INPUT
        )
        history = api.get_conversation_history(cid)
        api.notify(cid, "name", {"name": "Ann"})
        assert api.get_suspension(cid) is None  # needs_user_input is no stored state
        assert [e["notice"] for e in _inbox(api, cid)] == ["name"]
        assert api.get_conversation_history(cid) == history
        assert "name" not in api.get_data(cid)
        results = api.run_until_terminal(cid, max_steps=10)
        assert results[-1].suspended is Reason.NEEDS_USER_INPUT
        assert all("user" not in turn for turn in api.get_conversation_history(cid))

    def test_an_error_while_taking_it_is_a_warning_and_the_notice_stays_queued(self):
        """Taking the notice is best effort: an ``FSMError`` there (the frame got busy) is no
        error of ``notify``, which would make a caller send it twice."""
        api, cid = _waiting()
        with patch.object(api, "update_context", side_effect=FSMError("busy")):
            api.notify(cid, "paid")
        assert [e["notice"] for e in _inbox(api, cid)] == ["paid"]
        assert _record(api, cid)["status"] == "running"
        assert api.advance(cid).state_after == "done"  # the next entry takes it
        assert _inbox(api, cid) == []

    def test_the_inbox_goes_with_the_conversation(self, tmp_path: Path):
        api, cid = _waiting()
        api.notify(cid, "other")
        api.end_conversation(cid)
        assert cid not in api._inbox
        logged = _api(event_log=EventLog(tmp_path))
        cid, _ = logged.start_conversation()
        logged.notify(cid, "other")
        logged.detach(cid)
        assert cid not in logged._inbox


class TestANoticeSentEarly:
    def test_it_is_taken_by_the_end_settle_of_the_turn_that_arrives(self):
        """Phase 3 exit bullet 3 (its in-process half). Kills: no decision on arrival (the
        record would be written in the NEXT turn's Pass 1), no settle at the turn's end."""
        api = _api(_definition(returns={"receipt": "value.receipt"}))
        cid, _ = api.start_conversation()
        api.notify(cid, "paid", {"receipt": "R-0"})
        assert _record(api, cid) is None and len(_inbox(api, cid)) == 1
        step = api.advance(cid)  # start -> hold: the end settle takes the queued notice
        assert (step.state_after, step.suspended) == ("hold", None)
        assert _record(api, cid)["status"] == "ok" and _inbox(api, cid) == []
        assert api.advance(cid).state_after == "done"
        assert api.get_data(cid)["receipt"] == "R-0"

    def test_the_first_matching_notice_in_arrival_order_is_taken(self):
        api = _api(_definition(returns={"got": "value"}))
        cid, _ = api.start_conversation()
        for notice, payload in (("other", 0), ("paid", 1), ("paid", 2)):
            api.notify(cid, notice, payload)
        api.run_until_terminal(cid, max_steps=10)
        assert api.get_data(cid)["got"] == 1
        assert [(e["notice"], e["payload"]) for e in _inbox(api, cid)] == [
            ("other", 0),
            ("paid", 2),
        ]


class TestCorrelation:
    def test_a_correlated_wait_takes_only_its_own_notice(self):
        """Kills: the correlation ignored, a correlation compared without its type."""
        definition = _definition(correlation_key="order", returns={"got": "value"})
        api, cid = _waiting(definition, {"order": "A-1"})
        for correlation in ("A-2", None, 7):
            api.notify(cid, "paid", correlation, correlation=correlation)
        assert _record(api, cid)["status"] == "running" and len(_inbox(api, cid)) == 3
        api.notify(cid, "paid", "mine", correlation="A-1")
        assert _record(api, cid)["status"] == "ok"
        assert api.get_data(cid)["got"] == "mine"
        assert [e["correlation"] for e in _inbox(api, cid)] == ["A-2", None, 7]

    def test_an_int_correlation_is_not_its_text(self):
        definition = _definition(correlation_key="order")
        api, cid = _waiting(definition, {"order": 7})
        api.notify(cid, "paid", correlation="7")
        assert _record(api, cid)["status"] == "running"
        api.notify(cid, "paid", correlation=7)
        assert _record(api, cid)["status"] == "ok"

    def test_a_wait_with_no_correlation_key_takes_any_correlation(self):
        api, cid = _waiting()
        api.notify(cid, "paid", correlation="whatever")
        assert _record(api, cid)["status"] == "ok"


def _loop() -> dict[str, Any]:
    """``hold`` takes one notice per visit and records it under ``last``; ``work`` goes back to
    ``hold`` until ``hold`` was visited three times, then ``done``."""
    hold = kc._state(
        "hold",
        wait={"notice": "paid", "on_failure": "sorry", "returns": {"last": "value"}},
        transitions=[
            _edge("work", 1, {"==": [_STATUS, "ok"]}),
            _edge("sorry", 2, {"in": [_STATUS, ["failed", "aborted"]]}),
        ],
    )
    thrice = kc._when("last", {">=": [{"var": "visits.hold"}, 3]}, "third visit")
    work = kc._state(
        "work",
        transitions=[
            kc._go("done", priority=1, conditions=thrice),
            kc._go("hold", priority=2),
        ],
    )
    return kc._fsm(
        "Loop", "start", kc._state("start", transitions=[kc._go("hold")]),
        hold, work, kc._state("done"), kc._state("sorry"),
    )  # fmt: skip


class TestALoopingWait:
    def test_visits_two_and_three_wait_again_and_take_one_notice_each(self):
        """The revisit rule blanks the record of the earlier visit, so the state decides again.
        Kills: ``wait`` missing from ``blank_stale_record`` (the second visit passes through on
        the first ``ok``), a notice taken twice (it never leaves the inbox)."""
        api = _api(_loop())
        cid, _ = api.start_conversation()
        api.notify(cid, "paid", 1)
        results = api.run_until_terminal(cid, max_steps=20)
        assert results[-1].suspended is _AWAITING  # visit 2 waits again
        assert (
            api.get_data(cid)["last"] == 1 and _record(api, cid)["status"] == "running"
        )
        for payload in (2, 3):
            api.notify(cid, "paid", payload)
        results = api.run_until_terminal(cid, max_steps=20)
        assert results[-1].state_after == "done"
        assert api.get_data(cid)["last"] == 3 and _inbox(api, cid) == []

    def test_three_notices_queued_at_once_are_taken_one_per_visit(self):
        api = _api(_loop())
        cid, _ = api.start_conversation()
        for payload in (1, 2, 3):
            api.notify(cid, "paid", payload)
        results = api.run_until_terminal(cid, max_steps=20)
        assert results[-1].state_after == "done"
        assert api.get_data(cid)["last"] == 3 and _inbox(api, cid) == []


class TestTheCancelToken:
    def test_a_token_set_while_waiting_ends_the_wait_aborted_cancelled(self):
        """The run context of the API is cancelled: the next settle ends the wait (a queued
        notice stays queued) and the next run raises from the context hook. Kills: a settle that
        takes the notice over a set token."""
        context = RunContext()
        api, cid = _waiting(context=context)
        context.cancel.cancel()
        api.notify(cid, "paid")
        record = _record(api, cid)
        assert (record["status"], record["reason"]) == ("aborted", "cancelled")
        assert [e["notice"] for e in _inbox(api, cid)] == ["paid"]
        with pytest.raises(RunCancelledError):
            api.run_until_terminal(cid, max_steps=10)

    def test_a_token_set_while_a_held_leg_waits_leaves_the_wait_running(self):
        """Review P1 (D-049): the API of a HELD leg reads the token through its view and writes no
        final record for it: the wait stays running, the notice queued, and the loop raises.
        Kills: a settle that ends the wait of a held leg ``cancelled`` (the next leg would take
        its failure edge)."""
        from fsm_llm.engine.executables.run_outcome import _cancel_view

        context = RunContext()
        api, cid = _waiting(context=_cancel_view(context, True))
        context.cancel.cancel()
        api.notify(cid, "paid")
        assert _record(api, cid)["status"] == "running"
        assert [e["notice"] for e in _inbox(api, cid)] == ["paid"]
        with pytest.raises(RunCancelledError):
            api.run_until_terminal(cid, max_steps=10)
        assert _record(api, cid)["status"] == "running"

    def test_the_loop_raises_for_a_token_when_its_settle_cannot_end_the_wait(self):
        """Another driver holds the settle mark: the probe's settle only wakes it, the top still
        waits, and the set token outranks the suspension. Kills: a suspension returned over a
        set token."""
        context = RunContext()
        api, cid = _waiting(context=context)
        api._call_marks.settling.add(cid)
        context.cancel.cancel()
        with pytest.raises(RunCancelledError):
            api.run_until_terminal(cid, max_steps=10)
        assert cid in api._call_marks.wake  # the holder is told to look again
        assert _record(api, cid)["status"] == "running"


class TestSettleWaitWritesOnlyAtTheIdleTop:
    def test_a_frame_that_is_no_longer_the_top_gets_nothing(self):
        """A frame was pushed on the waiting one: ``settle_wait`` called with the old frames
        writes nothing (``update_context`` writes to the TOP frame, so the record would land in
        the child) and the notice stays queued. Kills: a write that skips ``frame_is_top``."""
        from fsm_llm.engine.api.notices import settle_wait

        api, cid = _waiting()
        frames = list(api.conversation_stacks[cid])
        data = dict(api.fsm_manager.copy_raw_context_data(frames[-1].conversation_id))
        api.push_fsm(cid, kc._fsm("Child", "c", kc._state("c")), inherit_context=False)
        api.notify(
            cid, "paid", 1
        )  # the top is the child: nothing waits there, it is queued
        state = frames[-1].fsm_definition.states["hold"]
        assert state.wait is not None
        done = asyncio.run(settle_wait(api, cid, frames, state, state.wait, data))
        assert done is False
        assert "wait_result" not in api.get_data(cid)  # the child got nothing
        child = api.conversation_stacks[cid][-1].conversation_id
        assert child != frames[-1].conversation_id
        assert (
            api.fsm_manager.copy_raw_context_data(frames[-1].conversation_id)[
                "wait_result"
            ]["status"]
            == "running"
        )
        assert len(_inbox(api, cid)) == 1


def _executable(fsm: dict[str, Any]) -> FsmBodyExecutable:
    exe = ExecutableRegistry().add_document(
        _doc(fsm=fsm, inputs=(), outputs=("receipt",))
    )
    assert isinstance(exe, FsmBodyExecutable)
    return exe


class TestAnExecutableRunAtAWait:
    def test_log_off_the_run_is_aborted_awaiting_notice(self):
        """D-004: with no log a suspension cannot outlive the run."""
        exe = _executable(_definition(returns={"receipt": "value.receipt"}))
        result = exe.run({}, context=RunContext(llm_interface=_llm()))
        assert (result.status, result.reason, result.handle) == (
            Status.ABORTED,
            _AWAITING,
            None,
        )
        assert result.detail["suspended"] is True

    def test_log_on_it_is_running_detached_and_a_leg_with_no_notice_waits_again(
        self, tmp_path: Path
    ):
        """The leg resumes a run that already waits, so its loop returns ``()``: the outcome
        reads ``get_suspension``. Kills: a ``()`` loop mapped as an ended run (``ok`` or
        ``failed/return_keys_missing``) and a run then closed with ``run/end``."""
        exe = _executable(_definition(returns={"receipt": "value.receipt"}))
        with EventLog(tmp_path) as log:
            first = exe.run({}, context=RunContext(llm_interface=_llm(), event_log=log))
        assert (first.status, first.reason) == (Status.RUNNING, _AWAITING)
        assert first.handle is not None
        with EventLog(tmp_path) as log:
            leg = exe.resume(
                first.handle,
                context=RunContext(llm_interface=_llm(), event_log=log),
            )
            assert (leg.status, leg.reason, leg.handle) == (
                Status.RUNNING,
                _AWAITING,
                first.handle,
            )
            assert leg.detail == {"kind": "fsm", "suspended": True, "steps_done": 0}
            start, end = run_marks(log.read(first.handle))
            assert start is not None and end is None  # still open
            assert not log.has_writer(first.handle)

    def test_a_budget_that_ends_at_the_wait_is_no_budget_stop(self):
        """The run reaches the wait with its last step allowed: the next round probes before the
        budget. Kills: the probe after the budgets (``aborted/budget_spent``)."""
        exe = _executable(_definition(returns={"receipt": "value.receipt"}))
        result = exe.run({}, context=RunContext(llm_interface=_llm(), max_steps=1))
        assert (result.status, result.reason) == (Status.ABORTED, _AWAITING)
