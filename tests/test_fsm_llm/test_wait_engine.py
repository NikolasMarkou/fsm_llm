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

from typing import Any
from unittest.mock import patch

import pytest

from fsm_llm import API
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMError
from fsm_llm.engine.context import RunCancelledError, RunContext
from fsm_llm.engine.executables import ExecutableRegistry, GraphExecutable
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.test_executable_adapters import _doc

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
    def test_a_waiting_run_spends_no_budget(self):
        """The probe is asked before both budgets: with one step allowed, the round after it
        returns instead of raising. Kills: the probe asked after the budgets."""
        api = _api()
        cid, _ = api.start_conversation()
        results = api.run_until_terminal(cid, max_steps=1)
        assert results[-1].suspended is _AWAITING
        assert api.run_until_terminal(cid, max_steps=1) == ()  # again: nothing spent

    def test_a_stream_just_ends_and_get_suspension_names_why(self):
        api = _api(_definition(hold={"response_instructions": "Waiting."}))
        cid, _ = api.start_conversation()
        chunks = list(api.run_until_terminal_stream(cid, max_steps=10))
        assert "".join(chunks) == "r"
        assert not api.has_conversation_ended(cid)
        assert api.get_suspension(cid) is _AWAITING


class TestNotify:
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


def _executable(fsm: dict[str, Any]) -> GraphExecutable:
    exe = ExecutableRegistry().add_document(
        _doc(fsm=fsm, inputs=(), outputs=("receipt",))
    )
    assert isinstance(exe, GraphExecutable)
    return exe


class TestAnExecutableRunAtAWait:
    def test_a_budget_that_ends_at_the_wait_is_no_budget_stop(self):
        """The run reaches the wait with its last step allowed: the next round probes before the
        budget. Kills: the probe after the budgets (``aborted/budget_spent``)."""
        exe = _executable(_definition(returns={"receipt": "value.receipt"}))
        result = exe.run({}, context=RunContext(llm_interface=_llm(), max_steps=1))
        assert (result.status, result.reason) == (Status.ABORTED, _AWAITING)
