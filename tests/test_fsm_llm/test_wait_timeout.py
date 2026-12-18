"""The deadline of a ``wait`` state (plan b437dce8 step 7, D-003, D-013): ``timeout_seconds`` and
``on_timeout``.

A wait with a timeout writes a wall-clock ``deadline`` into its ``running`` record on arrival and
nothing watches it: ``settle_wait`` checks it FIRST (before any queued notice) whenever the run is
touched (a run loop, ``notify``, ``Runner.load`` / ``publish`` / ``notify``) and ``Runner.expire``
sweeps the indexed runs. A spent deadline ends the wait ``failed/budget_spent`` with the arrivals
so far as ``value`` and the ``on_timeout`` edge, which the loader requires to WIN on that record,
routes it. Every row runs the real core under a stand-in clock (the one seam is ``time`` of
``fsm_llm.engine.kinds.wait``) and names the mutant it kills; each fails on the parent commit,
where the fields do not exist.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMDefinition, WaitStateConfig
from fsm_llm.core.definitions.fsm import definition_canonical
from fsm_llm.core.definitions.limits import WAIT_MAX_TIMEOUT_SECONDS
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry, Runner
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm.workflows.builder import END, Workflow
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.test_executable_adapters import _doc

_AWAITING = Reason.AWAITING_NOTICE
_STATUS = {"var": "wait_result.status"}
_REASON = {"var": "wait_result.reason"}
_SPENT = {"==": [_REASON, "budget_spent"]}
_T0 = 1_000_000.0


class _Clock:
    """The wall clock of a wait deadline, moved by hand: bound as ``time`` of the one seam."""

    def __init__(self) -> None:
        self.now = _T0

    def time(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    from fsm_llm.engine.kinds import wait

    fake = _Clock()
    monkeypatch.setattr(wait, "time", fake)
    return fake


def _edges(*, late: int = 1) -> list[dict[str, Any]]:
    """``late`` (priority *late*) on a spent deadline, ``done`` on ``ok``, ``sorry`` on any other
    failure: the pair the loader asks for."""
    return [
        kc._go("late", priority=late, conditions=kc._when("wait_result", _SPENT)),
        kc._go(
            "done",
            priority=2,
            conditions=kc._when("wait_result", {"==": [_STATUS, "ok"]}),
        ),
        kc._go(
            "sorry",
            priority=3,
            conditions=kc._when(
                "wait_result", {"in": [_STATUS, ["failed", "aborted"]]}
            ),
        ),
    ]


def _definition(
    edges: list[dict[str, Any]] | None = None, **wait: Any
) -> dict[str, Any]:
    """``start`` -> ``hold`` (waits 30 seconds for ``a``) -> ``done`` / ``late`` / ``sorry``."""
    config = {
        "notice": "a",
        "on_failure": "sorry",
        "timeout_seconds": 30,
        "on_timeout": "late",
        **wait,
    }
    config = {k: v for k, v in config.items() if v is not None}
    return kc._fsm(
        "Timed",
        "start",
        kc._state("start", transitions=[kc._go("hold")]),
        kc._state("hold", wait=config, transitions=edges or _edges()),
        kc._state("done", set={"receipt": {"var": "receipt"}}),
        kc._state("sorry", set={"receipt": "failed"}),
        kc._state("late", set={"receipt": "late"}),
    )


def _waiting(definition: dict[str, Any] | None = None) -> tuple[API, str]:
    api = API.from_definition(
        definition or _definition(), llm_interface=ScriptedLLM(default_response="r")
    )
    cid, _ = api.start_conversation()
    results = api.run_until_terminal(cid, max_steps=10)
    assert results[-1].suspended is _AWAITING
    return api, cid


def _record(api: API, cid: str) -> Any:
    frame = api.conversation_stacks[cid][-1].conversation_id
    return api.fsm_manager.copy_raw_context_data(frame).get("wait_result")


def _queued(api: API, cid: str) -> list[str]:
    return [e["notice"] for e in api._inbox.get(cid) or ()]


class TestTheModel:
    def test_the_fields_load(self) -> None:
        """Kills: a field that is not read, a timeout kept as given (an int is a float)."""
        config = WaitStateConfig(
            notice="a", on_failure="x", timeout_seconds=30, on_timeout="late"
        )
        assert (config.timeout_seconds, config.on_timeout) == (30.0, "late")
        plain = WaitStateConfig(notice="a", on_failure="x")
        assert (plain.timeout_seconds, plain.on_timeout) == (None, None)

    @pytest.mark.parametrize(
        ("fields", "why"),
        [
            ({"timeout_seconds": 5}, "go together"),
            ({"on_timeout": "late"}, "go together"),
            ({"timeout_seconds": 0, "on_timeout": "late"}, "greater than 0"),
            ({"timeout_seconds": -1, "on_timeout": "late"}, "greater than 0"),
            (
                {"timeout_seconds": WAIT_MAX_TIMEOUT_SECONDS + 1, "on_timeout": "late"},
                "less than or equal",
            ),
            ({"timeout_seconds": float("inf"), "on_timeout": "late"}, "finite"),
            ({"timeout_seconds": float("nan"), "on_timeout": "late"}, "finite"),
            ({"timeout_seconds": True, "on_timeout": "late"}, "valid number"),
            ({"timeout_seconds": "5", "on_timeout": "late"}, "valid number"),
            ({"timeout_seconds": 5, "on_timeout": "not a state"}, "should match"),
            ({"timeout_seconds": 5, "on_timeout": ""}, "at least 1"),
        ],
        ids=lambda v: str(sorted(v)) if isinstance(v, dict) else None,
    )
    def test_a_bad_shape_is_refused_for_its_own_reason(
        self, fields: dict[str, Any], why: str
    ) -> None:
        """Kills: a missing rule of the model (each row names the rule in its message)."""
        with pytest.raises(ValidationError, match=why):
            WaitStateConfig(notice="a", on_failure="x", **fields)

    def test_the_largest_timeout_loads(self) -> None:
        config = WaitStateConfig(
            notice="a",
            on_failure="x",
            timeout_seconds=WAIT_MAX_TIMEOUT_SECONDS,
            on_timeout="late",
        )
        assert config.timeout_seconds == WAIT_MAX_TIMEOUT_SECONDS == 30 * 86400

    def test_a_wait_with_no_timeout_keeps_its_identity_and_its_record(
        self, clock: _Clock
    ) -> None:
        """The new fields are None when omitted, so the canonical text (the ``fsm_id``) is the
        old one, and the record of such a wait carries no ``deadline``. Kills: a default that is
        not ``None`` (every wait definition would move), a deadline written for no timeout."""
        fsm = kc._fsm(
            "One",
            "hold",
            kc._state(
                "hold",
                wait={"notice": "paid", "on_failure": "sorry"},
                transitions=_edges()[1:],
            ),
            kc._state("done"),
            kc._state("sorry"),
        )
        _, text = definition_canonical(FSMDefinition.model_validate(fsm))
        assert "timeout_seconds" not in text and "on_timeout" not in text
        api, cid = _waiting(fsm)
        assert _record(api, cid) == {
            "status": "running",
            "state": "hold",
            "mode": "wait",
        }
        clock.advance(10**9)  # no timeout: it waits however long
        assert api.get_suspension(cid) is _AWAITING
        api.run_until_terminal(cid, max_steps=2)
        assert api.get_suspension(cid) is _AWAITING


class TestTheLoaderRule:
    def test_a_good_pair_loads(self) -> None:
        FSMDefinition.model_validate(_definition())

    def test_on_timeout_must_be_a_transition_target(self) -> None:
        """Kills: a ``check_state`` that reads ``on_failure`` only (a timeout to nowhere)."""
        fsm = _definition(_edges()[1:])  # no edge to ``late`` at all
        with pytest.raises(ValueError, match="on_timeout 'late' must be one of"):
            FSMDefinition.model_validate(fsm)

    def test_a_tie_with_the_failure_edge_is_refused(self) -> None:
        """Both edges at one priority pass on the timeout record: a tie goes to the classifier
        model. Kills: samples with no timeout record, a rule that only asks "passes"."""
        fsm = _definition(
            [
                kc._go(
                    "late",
                    priority=3,
                    conditions=kc._when("wait_result", _SPENT),
                ),
                *_edges()[1:],
            ]
        )
        with pytest.raises(ValueError, match="'late' ties with the transition to"):
            FSMDefinition.model_validate(fsm)

    def test_the_timeout_edge_must_win_over_the_failure_edge(self) -> None:
        """The failure edge passes on ``budget_spent`` too: it must lose to ``on_timeout``.
        Kills: the timeout record routed through ``on_failure``."""
        fsm = _definition(_edges(late=4))
        with pytest.raises(ValueError, match="wins over the failure edge to 'late'"):
            FSMDefinition.model_validate(fsm)

    def test_an_edge_to_on_timeout_that_does_not_pass_a_timeout_is_refused(
        self,
    ) -> None:
        """Kills: samples with no timeout record (only ``failed`` and ``aborted``)."""
        never = kc._go(
            "late",
            priority=1,
            conditions=kc._when("wait_result", {"==": [_STATUS, "x"]}),
        )
        fsm = _definition([never, *_edges()[1:]])
        with pytest.raises(ValueError, match="no transition to 'late' fires"):
            FSMDefinition.model_validate(fsm)

    def test_the_failure_edge_must_still_win_on_the_other_failures(self) -> None:
        """An ``on_timeout`` edge with no gate on the reason beats ``on_failure`` on every
        failure. Kills: samples that route every failed record to ``on_timeout``."""
        fsm = _definition(
            [
                kc._go(
                    "late",
                    priority=1,
                    conditions=kc._when(
                        "wait_result", {"in": [_STATUS, ["failed", "aborted"]]}
                    ),
                ),
                *_edges()[1:],
            ]
        )
        with pytest.raises(ValueError, match="wins over the failure edge to 'sorry'"):
            FSMDefinition.model_validate(fsm)

    def test_the_several_notice_timeout_record_is_judged_too(self) -> None:
        """Kills: a ``value`` missing from the timeout sample of the several-notice form."""
        fsm = _definition(notice=None, notices=["a", "b"])
        fsm["states"]["hold"]["transitions"][0] = kc._go(
            "late",
            priority=1,
            conditions=kc._when(
                "wait_result",
                {"and": [_SPENT, {"!!": [{"var": "wait_result.value"}]}]},
            ),
        )
        FSMDefinition.model_validate(fsm)


class TestExpiry:
    def test_the_record_holds_the_deadline_from_the_arrival(
        self, clock: _Clock
    ) -> None:
        api, cid = _waiting()
        assert _record(api, cid) == {
            "status": "running",
            "state": "hold",
            "mode": "wait",
            "deadline": _T0 + 30,
        }

    def test_a_run_loop_ends_a_spent_wait_and_takes_the_timeout_edge(
        self, clock: _Clock
    ) -> None:
        """Just before the deadline it still waits; at it, the loop's probe settles it
        ``failed/budget_spent`` and the next step takes ``late``. Kills: no check in the loop
        probe, a check that reads ``>`` (the instant itself is spent), a route to ``sorry``."""
        api, cid = _waiting()
        clock.advance(29.9)
        api.run_until_terminal(cid, max_steps=3)
        assert api.get_suspension(cid) is _AWAITING
        clock.advance(0.1)
        results = api.run_until_terminal(cid, max_steps=3)
        assert [r.state_after for r in results][-1] == "late"
        assert _record(api, cid) == {
            "status": "failed",
            "state": "hold",
            "reason": "budget_spent",
            "mode": "wait",
        }
        assert api.get_data(cid)["receipt"] == "late"

    def test_a_notice_inside_the_time_is_taken_as_before(self, clock: _Clock) -> None:
        api, cid = _waiting()
        clock.advance(10)
        api.notify(cid, "a", {"n": 1})
        assert _record(api, cid)["status"] == "ok"
        assert api.run_until_terminal(cid, max_steps=3)[-1].state_after == "done"

    def test_a_late_notice_never_revives_the_wait(self, clock: _Clock) -> None:
        """The deadline is read before the inbox: the notice that arrives after it is queued, the
        wait ends spent, no ``returns`` merge. Kills: a settle that takes the notice first."""
        api, cid = _waiting(_definition(returns={"got": "value"}))
        clock.advance(31)
        api.notify(cid, "a", {"n": 1})
        record = _record(api, cid)
        assert (record["status"], record["reason"]) == ("failed", "budget_spent")
        assert "value" not in record and "got" not in api.get_data(cid)
        assert _queued(api, cid) == ["a"]
        assert api.run_until_terminal(cid, max_steps=3)[-1].state_after == "late"

    def test_a_several_notice_wait_keeps_its_partial_list(self, clock: _Clock) -> None:
        """The arrivals so far are the ``value`` of the timeout record and the rewrite of the
        partial record keeps the deadline. Kills: a partial rewrite that drops ``deadline`` (the
        wait would then never expire), a timeout record that loses the arrivals."""
        api, cid = _waiting(_definition(notice=None, notices=["a", "b"]))
        clock.advance(10)
        api.notify(cid, "a", {"n": 1})
        assert _record(api, cid)["deadline"] == _T0 + 30
        clock.advance(25)
        api.notify(cid, "b", {"n": 2})  # too late: it stays queued
        record = _record(api, cid)
        assert (record["status"], record["reason"]) == ("failed", "budget_spent")
        assert record["value"] == [{"notice": "a", "payload": {"n": 1}}]
        assert _queued(api, cid) == ["b"]
        assert api.run_until_terminal(cid, max_steps=3)[-1].state_after == "late"

    def test_a_failure_that_is_no_timeout_takes_on_failure(self, clock: _Clock) -> None:
        """``on_failure`` keeps its meaning for the other failures. Kills: a timeout edge that
        takes every failed record."""
        api, cid = _waiting(_definition(returns={"got": "value.missing"}))
        api.notify(cid, "a", {"n": 1})
        assert _record(api, cid)["reason"] == "return_keys_missing"
        assert api.run_until_terminal(cid, max_steps=3)[-1].state_after == "sorry"

    def test_a_deadline_in_the_record_of_a_wait_without_timeout_is_ignored(
        self, clock: _Clock
    ) -> None:
        """The state's own config decides, never the record. Kills: a settle that reads the
        record's deadline alone."""
        fsm = _definition(timeout_seconds=None, on_timeout=None)
        fsm["states"]["hold"]["transitions"] = _edges()[1:]
        del fsm["states"]["late"]  # no edge reaches it now
        api, cid = _waiting(fsm)
        frame = api.conversation_stacks[cid][-1].conversation_id
        api.update_context(frame, {"wait_result": {**_record(api, cid), "deadline": 1}})
        api.run_until_terminal(cid, max_steps=2)
        assert api.get_suspension(cid) is _AWAITING


def _executable(**wait: Any) -> dict[str, Any]:
    return _doc(
        fsm=_definition(returns={"receipt": "value.receipt"}, **wait),
        ident="timed",
        inputs=(),
        outputs=("receipt",),
    )


def _runner(root: Path, llm: ScriptedLLM | None = None) -> tuple[Runner, EventLog]:
    registry = ExecutableRegistry()
    registry.add_document(_executable())
    log = EventLog(root)
    context = RunContext(
        llm_interface=llm or ScriptedLLM(default_response="r"), event_log=log
    )
    return Runner(registry, context=context), log


class TestASweepAfterARestart:
    """The wait timed out while no process ran. ``load`` ends the wait at its take-back (no leg,
    no model call); the host's sweep must still give the run its leg onto ``on_timeout``."""

    def test_expire_drives_a_run_whose_wait_load_settled(
        self, tmp_path: Path, clock: _Clock
    ) -> None:
        """Kills: a settled run indexed with no deadline (``expire`` skipped it for ever)."""
        runner, log = _runner(tmp_path)
        with log:
            run = runner.start("timed")
            runner.close()
        clock.advance(3600)
        llm = ScriptedLLM(default_response="r")
        runner, log = _runner(tmp_path, llm)
        with log:
            assert runner.load()["loaded"] == [run.handle]
            assert llm.call_history == []
            done = runner.expire()
            assert list(done) == [run.handle]
            assert (done[run.handle].status, done[run.handle].outputs) == (
                Status.OK,
                {"receipt": "late"},
            )
            assert runner.list_waiting() == {}
            assert runner.expire() == {}

    def test_a_second_restart_before_the_sweep_changes_nothing(
        self, tmp_path: Path, clock: _Clock
    ) -> None:
        """Kills: a due mark kept in memory only (the second ``load`` finds the final record)."""
        runner, log = _runner(tmp_path)
        with log:
            run = runner.start("timed")
            runner.close()
        clock.advance(3600)
        for _ in range(2):
            runner, log = _runner(tmp_path)
            with log:
                assert runner.load()["loaded"] == [run.handle]
                runner.close()
        runner, log = _runner(tmp_path)
        with log:
            runner.load()
            assert runner.expire()[run.handle].outputs == {"receipt": "late"}


class TestTheRunner:
    def test_expire_settles_only_the_spent_runs(
        self, tmp_path: Path, clock: _Clock
    ) -> None:
        """Two runs started 20 seconds apart: at +35 only the first is spent. The sweep takes it
        back, ends its wait, routes it to ``late`` and gives it one leg. Kills: a sweep that
        settles every run, one that settles none, a run left out of the index."""
        runner, log = _runner(tmp_path)
        with log:
            first = runner.start("timed")
            clock.advance(20)
            second = runner.start("timed")
            assert runner.expire() == {}  # nothing spent yet
            clock.advance(15)
            done = runner.expire()
            assert list(done) == [first.handle]
            assert (done[first.handle].status, done[first.handle].outputs) == (
                Status.OK,
                {"receipt": "late"},
            )
            assert set(runner.list_waiting()) == {second.handle}
            assert runner.expire() == {}
            clock.advance(15)
            assert list(runner.expire()) == [second.handle]
            assert runner.list_waiting() == {}

    def test_one_failure_never_blocks_the_other_runs(
        self, tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Kills: a sweep without a ``try`` per run."""
        runner, log = _runner(tmp_path)
        with log:
            first, second = runner.start("timed"), runner.start("timed")
            real = Runner._expire

            async def flaky(self: Runner, handle: str, run: Any) -> Any:
                if handle == first.handle:
                    raise RuntimeError("boom")
                return await real(self, handle, run)

            monkeypatch.setattr(Runner, "_expire", flaky)
            clock.advance(31)
            done = runner.expire()
            assert isinstance(done[first.handle], RuntimeError)
            assert done[second.handle].outputs == {"receipt": "late"}
            assert first.handle in runner.list_waiting()  # still indexed: retry later

    def test_a_restart_keeps_the_deadline_and_load_settles_a_spent_wait(
        self, tmp_path: Path, clock: _Clock
    ) -> None:
        """The deadline lives in the log: a new ``Runner`` over it sweeps at the same instant, and
        one that finds the wait spent settles it at ``load`` with no model call and no leg (the
        run then waits to be resumed). Kills: a deadline kept in the index only, a load that
        leaves a spent wait suspended, a load that steps the run."""
        runner, log = _runner(tmp_path)
        with log:
            run = runner.start("timed")
            runner.close()
        clock.advance(20)
        llm = ScriptedLLM(default_response="r")
        runner, log = _runner(tmp_path, llm)
        with log:
            assert runner.load()["loaded"] == [run.handle]
            assert runner.expire() == {}  # 10 seconds left: the deadline survived
            runner.close()
        clock.advance(15)
        llm = ScriptedLLM(default_response="r")
        runner, log = _runner(tmp_path, llm)
        with log:
            assert runner.load()["loaded"] == [run.handle]
            assert llm.calls("generate_response") == [] and llm.calls("complete") == []
            (listed,) = runner.list_waiting().values()
            assert (
                listed["reason"] is None
            )  # settled at load: no longer waits for a notice
            result = runner.resume(run.handle)
            assert (result.status, result.outputs) == (Status.OK, {"receipt": "late"})

    def test_a_late_notice_to_a_run_ends_its_wait_and_stays_queued(
        self, tmp_path: Path, clock: _Clock
    ) -> None:
        """``notify`` touches the run: the deadline is read first, so the run goes to ``late``
        and the notice is never delivered (its send has no deliver). Kills: a notify that takes
        the notice first."""
        runner, log = _runner(tmp_path)
        with log:
            run = runner.start("timed")
            clock.advance(31)
            result = runner.notify(run.handle, "a", {"receipt": "R-1"})
            assert result is not None and result.outputs == {"receipt": "late"}
            kinds = [e["type"] for e in log.read(run.handle)]
            assert kinds.count("notice/send") == 1 and "notice/deliver" not in kinds

    def test_a_published_notice_after_the_deadline_does_not_revive_the_wait(
        self, tmp_path: Path, clock: _Clock
    ) -> None:
        runner, log = _runner(tmp_path)
        with log:
            run = runner.start("timed")
            clock.advance(31)
            woke = runner.publish("a", {"receipt": "R-1"})
            assert woke[run.handle].outputs == {"receipt": "late"}


class TestTheBuilder:
    def _flow(self) -> Workflow:
        return (
            Workflow("approval")
            .wait(
                "ask",
                "approved",
                correlation_key="order_id",
                gives={"by": "value.by"},
                next="note",
                timeout_seconds=60,
                on_timeout="gave_up",
            )
            .assign("note", {"outcome": {"var": "by"}}, next=END)
            .assign("gave_up", {"outcome": "timed out"}, next=END)
        )

    def test_a_wait_with_a_timeout_goes_to_its_step_when_the_time_is_spent(
        self, clock: _Clock
    ) -> None:
        """Kills: a builder that drops the fields, one that routes the timeout to ``on_error``."""
        api = self._flow().api()
        cid, _ = api.start_conversation({"order_id": "A"})
        api.run_until_terminal(cid, max_steps=10)
        assert api.get_suspension(cid) is _AWAITING
        clock.advance(61)
        results = api.run_until_terminal(cid, max_steps=10)
        assert results[-1].state_after == END
        assert api.get_data(cid)["outcome"] == "timed out"

    def test_a_notice_in_time_goes_onward(self, clock: _Clock) -> None:
        api = self._flow().api()
        cid, _ = api.start_conversation({"order_id": "A"})
        api.run_until_terminal(cid, max_steps=10)
        clock.advance(30)
        api.notify(cid, "approved", {"by": "ann"}, correlation="A")
        api.run_until_terminal(cid, max_steps=10)
        assert api.get_data(cid)["outcome"] == "ann"

    def test_a_wait_without_a_timeout_writes_no_timeout_edge(self) -> None:
        flow = Workflow("w").wait("ask", "approved", correlation_key="k", next=END)
        definition, _ = flow.build()
        state = definition["states"]["ask"]
        assert (
            "timeout_seconds" not in state["wait"] and "on_timeout" not in state["wait"]
        )
        assert len(state["transitions"]) == 2  # onward and failure

    def test_one_of_the_two_fields_is_refused(self) -> None:
        flow = Workflow("w").wait(
            "ask", "approved", correlation_key="k", timeout_seconds=5
        )
        with pytest.raises(Exception, match="go together"):
            flow.build()


class TestTheDeadlineOnlyWait:
    """Gospel 2.3: a wait suspends until a notice OR a deadline. A wait with no notice is a pure
    deadline: it takes no notice and ends `failed/budget_spent` at `on_timeout`."""

    def test_it_loads(self) -> None:
        config = WaitStateConfig(on_failure="x", timeout_seconds=5, on_timeout="late")
        assert config.notice is None and config.notice_names == ()

    def test_a_notice_less_wait_needs_a_deadline(self) -> None:
        with pytest.raises(ValidationError, match="until a deadline"):
            WaitStateConfig(on_failure="x")

    def test_a_notice_less_wait_takes_no_payload(self) -> None:
        with pytest.raises(ValidationError, match="no payload"):
            WaitStateConfig(
                on_failure="x",
                timeout_seconds=5,
                on_timeout="late",
                returns={"k": "value"},
            )
        with pytest.raises(ValidationError, match="no payload"):
            WaitStateConfig(
                on_failure="x",
                timeout_seconds=5,
                on_timeout="late",
                correlation_key="k",
            )

    def test_it_suspends_then_times_out(self, clock: _Clock) -> None:
        api, cid = _waiting(_definition(notice=None))
        assert _record(api, cid)["status"] == Status.RUNNING.value
        clock.advance(31)
        results = api.run_until_terminal(cid, max_steps=10)
        assert results[-1].ended
        assert _record(api, cid)["reason"] == Reason.BUDGET_SPENT.value
        assert api.get_data(cid)["receipt"] == "late"

    def test_a_notice_is_never_taken_without_a_name(self, clock: _Clock) -> None:
        api, cid = _waiting(_definition(notice=None))
        api.notify(cid, "a", "payload")
        assert _queued(api, cid) == ["a"]
        api.run_until_terminal(cid, max_steps=10)
        assert api.get_suspension(cid) is _AWAITING  # still waiting; no name matches
        assert _queued(api, cid) == ["a"]
