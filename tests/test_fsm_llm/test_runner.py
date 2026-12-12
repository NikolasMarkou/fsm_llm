"""The ``Runner``: the one host of resumable runs (One Graph plan 9ee64bbc, step 12, D-006, D-034).

A ``Runner`` starts runs of a registry's executables, indexes the OPEN ones (``running``: stopped
to wait and detached, the continuation in the event log) and wakes them: ``notify`` (a targeted
notice: the run is taken back with no step, the notice goes through that API's ``anotify`` and a
run its wait woke gets one leg), ``publish`` (each indexed run that waits for the notice, one
after another, each in its own ``try``) and ``resume`` (a user message, or the approver asked
again). ``load`` rebuilds the index from the log with no step. The cap on live runs refuses a
start with ``failed/push_failed``. One caller holds a run at a time.

Phase 3 exit bullet 3 is ``TestPhase3Exit``. Every row runs the real core with scripted doubles
(no network, no model) and names the mutant it kills. ``Runner`` is new in this step: it is
imported inside ``_runner``, so on a tree without it each row fails on its own, after its setup.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.constants import MAX_NOTICE_PAYLOAD_CHARS
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.errors import PromptTooLargeError
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.engine.context import CancelToken, RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.runtime import EventLog, LogCorruptError
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.testing import ScriptedLLM
from tests.conftest import current_timing_factor
from tests.test_fsm_llm import test_one_graph_executable_seam as seam
from tests.test_fsm_llm import test_one_graph_hitl as h
from tests.test_fsm_llm.event_log_support import REPO, child_env
from tests.test_fsm_llm.test_approval_suspension import _Answers
from tests.test_fsm_llm.test_executable_adapters import _doc, _needs_user
from tests.test_fsm_llm.test_executable_adapters import _long_fsm as _long
from tests.test_fsm_llm.test_notices import _twice
from tests.test_fsm_llm.test_wait_engine import _definition

RUNNING, NOTICE = Status.RUNNING, Reason.AWAITING_NOTICE
_BOUND = 20  # seconds: a wait that would hang fails instead


@pytest.fixture(autouse=True)
def _clear_calls():
    h.CALLS.clear()
    yield
    h.CALLS.clear()


# ---- fixtures ---------------------------------------------------------------------------------


def _pay(ident: str = "pay", **extra: Any) -> dict[str, Any]:
    """``start`` -> ``hold`` (waits for ``paid``, returns ``receipt``) -> ``done``."""
    fsm = _definition(returns={"receipt": "value.receipt"})
    return _doc(fsm=fsm, ident=ident, inputs=(), outputs=("receipt",), **extra)


def _ordered() -> dict[str, Any]:
    """The ``_pay`` wait keyed by the run's ``order`` input (``correlation_key``)."""
    fsm = _definition(correlation_key="order", returns={"receipt": "value.receipt"})
    return _doc(fsm=fsm, ident="order", inputs=("order",), outputs=("receipt",))


def _registry(*documents: dict[str, Any], executables: Any = ()) -> ExecutableRegistry:
    registry = ExecutableRegistry()
    for document in documents:
        registry.add_document(document)
    for executable in executables:
        registry.register(executable)
    return registry


def _llm(**kw: Any) -> ScriptedLLM:
    return ScriptedLLM(default_response="r", **kw)


def _runner(registry: ExecutableRegistry, log: Any, llm: Any = None, **kw: Any) -> Any:
    from fsm_llm.engine.executables import Runner  # new in this step

    cap = {"max_live": kw.pop("max_live")} if "max_live" in kw else {}
    context = RunContext(llm_interface=llm or _llm(), event_log=log, **kw)
    return Runner(registry, context=context, **cap)


def _types(log: EventLog, handle: str) -> list[str]:
    return [event["type"] for event in log.read(handle)]


def _bytes(root: Path, handle: str) -> bytes:
    return (root / "logs" / f"{handle}.jsonl").read_bytes()


def _approval(answers: _Answers) -> Any:
    """The flagged ``call`` body of step 11, id ``seam``: its approver answers ``answers``."""
    body = seam._flagged_call_body()
    return seam._executable(body, tools=True, approver=answers.approver.hitl)


# ---- Phase 3 exit bullet 3 --------------------------------------------------------------------


class TestPhase3Exit:
    def test_phase3_exit_one_published_notice_wakes_two_waiting_runs(self, tmp_path):
        """One ``publish`` wakes both runs that wait for ``paid``: each takes it, ends ``ok`` with
        the payload in its outputs, and leaves the index. Kills: a broadcast that stops at the
        first receiver, a woken run kept in the index (an ended run listed as waiting)."""
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log)
            first, second = runner.start("pay"), runner.start("pay")
            assert [(r.status, r.reason) for r in (first, second)] == [
                (RUNNING, NOTICE)
            ] * 2
            waiting = runner.list_waiting()
            assert set(waiting) == {first.handle, second.handle}
            assert {w["notice"] for w in waiting.values()} == {"paid"}

            woken = runner.publish("paid", {"receipt": "R-1"})

            assert set(woken) == {first.handle, second.handle}
            for result in woken.values():
                assert (result.status, result.outputs) == (
                    Status.OK,
                    {"receipt": "R-1"},
                )
            assert runner.list_waiting() == {}
            for handle in (first.handle, second.handle):
                types = _types(log, handle)
                counts = [types.count(t) for t in ("notice/send", "notice/deliver")]
                assert counts == [1, 1] and run_marks(log.read(handle))[1] is not None
            runner.close()

    def test_phase3_exit_a_notice_sent_before_its_wait_is_consumed_on_arrival(
        self, tmp_path
    ):
        """``b`` reaches the run while it waits for ``a``: queued (``None``: it woke nothing),
        durable in the log, and taken the moment the run arrives at the wait for ``b``, in the
        same leg that ``a`` started. Kills: a notify that does not resume a run its notice woke."""
        with EventLog(tmp_path) as log:
            runner = _runner(
                _registry(
                    _doc(
                        fsm=_twice(),
                        ident="twice",
                        inputs=(),
                        outputs=("a_got", "b_got"),
                    )
                ),
                log,
            )
            run = runner.start("twice")
            assert (run.status, run.reason) == (RUNNING, NOTICE)

            assert runner.notify(run.handle, "b", {"n": 2}) is None
            assert runner.list_waiting()[run.handle]["notice"] == "a"
            done = runner.notify(run.handle, "a", {"n": 1})

            assert (done.status, done.outputs) == (
                Status.OK,
                {"a_got": {"n": 1}, "b_got": {"n": 2}},
            )
            assert _types(log, run.handle).count("notice/deliver") == 2
            assert runner.list_waiting() == {}
            runner.close()

    def test_phase3_exit_runs_started_without_a_runner_are_loaded_and_woken_by_one_publish(
        self, tmp_path
    ):
        """The two runs are started through the public executable API alone (resumable: the
        context holds a log) and wait, detached; a Runner on that log indexes both with no model
        call and ONE publish ends both. On a tree without the Runner the setup still holds (both
        runs wait) and nothing wakes them with one call."""
        executable = _registry(_pay()).get("pay")
        llm = _llm()
        with EventLog(tmp_path) as log:
            runs = [
                executable.run({}, context=RunContext(llm_interface=llm, event_log=log))
                for _ in range(2)
            ]
            assert [(r.status, r.reason) for r in runs] == [(RUNNING, NOTICE)] * 2
            calls = len(llm.call_history)
            runner = _runner(_registry(_pay()), log, llm)
            assert sorted(runner.load()["loaded"]) == sorted(r.handle for r in runs)
            assert len(llm.call_history) == calls
            woken = runner.publish("paid", {"receipt": "R-4"})
            assert {h: r.outputs for h, r in woken.items()} == {
                r.handle: {"receipt": "R-4"} for r in runs
            }
            runner.close()

    async def test_the_async_twins_are_the_one_body(self, tmp_path):
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log)
            first = await runner.astart("pay")
            woken = await runner.apublish("paid", {"receipt": "R-2"})
            assert woken[first.handle].outputs == {"receipt": "R-2"}
            again = await runner.astart("pay")
            done = await runner.anotify(again.handle, "paid", {"receipt": "R-3"})
            assert (done.status, done.outputs) == (Status.OK, {"receipt": "R-3"})
            runner.close()


class TestABroadcast:
    def test_it_reaches_only_the_runs_whose_wait_takes_it_and_touches_no_other(
        self, tmp_path
    ):
        """The correlation rule is the wait's own (``notices.matches``): the value of the run's
        ``order``, same type. A run it does not reach keeps its log byte for byte. Kills: a
        broadcast matched by name only, and one queued in a run that does not take it."""
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_ordered()), log)
            mine = runner.start("order", {"order": "o-1"})
            other = runner.start("order", {"order": "o-2"})
            before = _bytes(tmp_path, other.handle)

            assert runner.publish("paid", {"receipt": "R"}, correlation=None) == {}
            woken = runner.publish("paid", {"receipt": "R"}, correlation="o-1")

            assert list(woken) == [mine.handle]
            assert woken[mine.handle].outputs == {"receipt": "R"}
            assert _bytes(tmp_path, other.handle) == before
            assert runner.list_waiting()[other.handle]["correlation"] == "o-2"
            runner.close()

    def test_a_raising_run_does_not_keep_the_others_from_the_notice(self, tmp_path):
        """The first receiver's log is damaged: its delivery raises, is returned as the value of
        its handle and leaves it indexed; the second still gets the notice. Kills: a publish that
        stops (or raises) at the first raising run."""
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log)
            broken, sound = runner.start("pay"), runner.start("pay")
            with open(tmp_path / "logs" / f"{broken.handle}.jsonl", "ab") as damaged:
                damaged.write(b"not json\n")

            woken = runner.publish("paid", {"receipt": "R-5"})

            assert isinstance(woken[broken.handle], LogCorruptError)
            assert woken[sound.handle].outputs == {"receipt": "R-5"}
            assert list(runner.list_waiting()) == [broken.handle]
            runner.close()


class TestAPendingApproval:
    def test_a_published_notice_never_answers_it_and_only_resume_with_a_yes_does(
        self, tmp_path
    ):
        """The carried row of D-033. A run that waits for its approver is no receiver of a
        broadcast (its log is not even read for a take-back) and a targeted notice only queues:
        the approver is not asked and the tool does not run. ``resume`` asks again; the yes runs
        the tool once. Kills: a publish that takes back or drives every idle run, a notify that
        drives a run its notice did not wake (the approver would be asked)."""
        answers = _Answers()
        registry = _registry(_pay(), executables=[_approval(answers)])
        with EventLog(tmp_path) as log:
            runner = _runner(registry, log, tools=h._tools())
            approval = runner.start("seam", {"topic": "why"})
            waiter = runner.start("pay")
            assert (approval.status, approval.reason) == (
                RUNNING,
                Reason.AWAITING_APPROVAL,
            )
            asks, before = answers.asks, _bytes(tmp_path, approval.handle)

            woken = runner.publish("paid", {"receipt": "R"})

            assert list(woken) == [waiter.handle]
            assert _bytes(tmp_path, approval.handle) == before
            assert runner.notify(approval.handle, "paid", {"receipt": "R"}) is None
            assert answers.asks == asks and h.CALLS == []
            listed = runner.list_waiting()[approval.handle]
            assert listed["reason"] is Reason.AWAITING_APPROVAL

            answers.answer = True
            done = runner.resume(approval.handle)

            assert (done.status, done.detail["final_state"]) == (Status.OK, "done")
            assert answers.asks == asks + 1 and h.CALLS == [("mail", "why")]
            assert runner.list_waiting() == {}
            runner.close()


class _FirstTemplateLookupFails(ExecutableRegistry):
    """A registry whose first ``get_by_template`` (the probe's, after the start's) raises once."""

    lookups = 0

    def get_by_template(self, template_identity: str) -> Any:
        self.lookups += 1
        if self.lookups == 1:
            raise ExecutableError("served no more, for this one lookup")
        return super().get_by_template(template_identity)


def test_a_probe_that_raises_after_a_leg_leaves_the_result_standing(tmp_path):
    """The start's own result is returned and the run is indexed with no known notice (a
    broadcast cannot reach it); a targeted notice still wakes it. Kills: a probe error that
    escapes the start (the caller would lose a run that waits)."""
    registry = _FirstTemplateLookupFails()
    registry.add_document(_pay())
    with EventLog(tmp_path) as log:
        runner = _runner(registry, log)
        run = runner.start("pay")
        assert (run.status, run.reason) == (RUNNING, NOTICE)
        assert runner.list_waiting()[run.handle]["notice"] is None
        assert runner.publish("paid", {"receipt": "R"}) == {}
        done = runner.notify(run.handle, "paid", {"receipt": "R-8"})
        assert (done.status, done.outputs) == (Status.OK, {"receipt": "R-8"})
        runner.close()


class TestTheCap:
    def test_a_start_over_the_cap_is_push_failed_and_starts_nothing(self, tmp_path):
        """Kills: an ended run kept in the index (the third start would be refused)."""
        llm = _llm()
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log, llm, max_live=1)
            first = runner.start("pay")
            calls, roots = len(llm.call_history), log.conversation_ids()

            refused = runner.start("pay")

            assert (refused.status, refused.reason, refused.handle) == (
                Status.FAILED,
                Reason.PUSH_FAILED,
                None,
            )
            assert refused.detail == {"kind": "fsm", "max_live": 1}
            assert len(llm.call_history) == calls and log.conversation_ids() == roots
            runner.notify(
                first.handle, "paid", {"receipt": "R"}
            )  # it ends: the slot is free
            assert runner.start("pay").status is RUNNING
            runner.close()

    def test_two_starts_at_once_cannot_both_pass(self, tmp_path):
        """Both threads reach the lock before either takes it (a barrier on its first take in
        each thread): the check and the reservation are one hold, so exactly one starts. Kills:
        the cap checked outside the lock."""
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log, max_live=1)
            real = runner._lock
            runner._lock = _MeetFirst(real)
            results: list[Any] = []
            threads = [
                threading.Thread(target=lambda: results.append(runner.start("pay")))
                for _ in range(2)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(_BOUND)
            runner._lock = real
            assert sorted((r.status.value, r.reason.value) for r in results) == [
                ("failed", "push_failed"),
                ("running", "awaiting_notice"),
            ]
            runner.close()


class _MeetFirst:
    """A lock whose FIRST take in each of two threads waits for the other thread's."""

    def __init__(self, lock: Any) -> None:
        self._lock, self._met = lock, threading.local()
        self._barrier = threading.Barrier(2, timeout=_BOUND)

    def __enter__(self) -> Any:
        if not getattr(self._met, "done", False):
            self._met.done = True
            self._barrier.wait()
        return self._lock.__enter__()

    def __exit__(self, *exc_info: Any) -> Any:
        return self._lock.__exit__(*exc_info)


# ---- a restart ---------------------------------------------------------------------------------


class TestARestart:
    def test_a_new_runner_on_the_directory_loads_the_wait_and_a_publish_ends_it(
        self, tmp_path
    ):
        """The first Runner owns a log it opened from the path and closes it; a new Runner on the
        directory rebuilds the index with NO model call, and the broadcast finishes the run.
        Kills: a load that steps a run, an index that lives only in memory."""
        registry = _registry(_pay())
        first = _runner(registry, tmp_path / "log")
        started = first.start("pay")
        first.close()
        llm = _llm()
        again = _runner(registry, tmp_path / "log", llm)

        report = again.load()

        assert report == {
            "loaded": [started.handle],
            "left": [],
            "lost": [],
            "failed": [],
        }
        assert llm.call_history == []
        assert again.list_waiting()[started.handle]["notice"] == "paid"
        woken = again.publish("paid", {"receipt": "R-6"})
        assert woken[started.handle].outputs == {"receipt": "R-6"}
        assert again.load()["loaded"] == []  # it ended: nothing open is left
        again.close()

    def test_a_child_process_starts_a_run_that_waits_and_this_one_finishes_it(
        self, tmp_path
    ):
        """One real child process starts the run through its own Runner and exits; this process
        loads the waiting index from the log and publishes the notice."""
        (tmp_path / "doc.json").write_text(json.dumps(_pay()), encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-c", _CHILD, str(tmp_path)],
            cwd=REPO,
            env=child_env(),
            capture_output=True,
            text=True,
            timeout=120 * current_timing_factor(),
        )
        assert done.returncode == 0, done.stderr[-2000:]
        status, reason, handle = done.stdout.strip().splitlines()[-1].split()
        assert (status, reason) == ("running", "awaiting_notice")
        runner = _runner(_registry(_pay()), tmp_path / "log")
        assert runner.load()["loaded"] == [handle]
        woken = runner.publish("paid", {"receipt": "R-7"})
        assert (woken[handle].status, woken[handle].outputs) == (
            Status.OK,
            {"receipt": "R-7"},
        )
        runner.close()


_CHILD = """
import json, sys
from pathlib import Path
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry, Runner
from fsm_llm.testing import ScriptedLLM
root = Path(sys.argv[1])
registry = ExecutableRegistry()
registry.add_document(json.loads((root / "doc.json").read_text("utf-8")))
context = RunContext(llm_interface=ScriptedLLM(default_response="r"), event_log=root / "log")
runner = Runner(registry, context=context)
result = runner.start("pay")
runner.close()
print(result.status.value, result.reason.value, result.handle)
"""


class TestLoad:
    def test_it_steps_nothing_and_reports_every_open_run(self, tmp_path):
        """Five open runs: one waiting for a notice, one for its approver (not asked), one for a
        user message (no record: reason ``None``), one whose BODY changed (reported ``lost``, left
        open: a load closes nothing, D-038) and one whose executable is gone (left open,
        unindexed). No model call, no tool. Kills: a load that steps a run or asks an approver,
        or that closes a run."""
        answers = _Answers()
        old = _registry(_pay(), _pay("changed"), _pay("gone"),
                        _doc(fsm=_needs_user(), ident="ask", outputs=("name",)),
                        executables=[_approval(answers)])  # fmt: skip
        with EventLog(tmp_path) as log:
            starter = _runner(old, log, _llm(extraction_data={}), tools=h._tools())
            handles = {
                ident: starter.start(ident, inputs).handle
                for ident, inputs in [
                    ("pay", {}),
                    ("seam", {"topic": "why"}),
                    ("ask", {"topic": "t"}),
                    ("changed", {}),
                    ("gone", {}),
                ]
            }
            starter.close()
        assert all(handles.values())
        asks = answers.asks
        changed_body = _definition(
            returns={"receipt": "value.receipt"}, hold={"description": "now"}
        )
        new = _registry(_pay(), _doc(fsm=changed_body, ident="changed", inputs=(), outputs=("receipt",)),
                        _doc(fsm=_needs_user(), ident="ask", outputs=("name",)),
                        executables=[_approval(answers)])  # fmt: skip
        llm = _llm()
        with EventLog(tmp_path) as log:
            runner = _runner(new, log, llm, tools=h._tools())
            report = runner.load()
            waiting = runner.list_waiting()
            _, lost_end = run_marks(log.read(handles["changed"]))
            _, gone_end = run_marks(log.read(handles["gone"]))
            runner.close()
        assert sorted(report["loaded"]) == sorted(
            handles[k] for k in ("pay", "seam", "ask")
        )
        assert (report["lost"], report["failed"], report["left"]) == (
            [handles["changed"]],
            [handles["gone"]],
            [],
        )
        assert [waiting[handles[k]]["reason"] for k in ("pay", "seam", "ask")] == [
            NOTICE,
            Reason.AWAITING_APPROVAL,
            None,
        ]
        assert lost_end is None and gone_end is None  # both left open in the log
        assert (
            handles["changed"] not in waiting
        )  # and unindexed: this registry cannot serve it
        with EventLog(
            tmp_path
        ) as log:  # the old document still loads the run it started
            again = _runner(_registry(_pay("changed")), log)
            assert again.load()["loaded"] == [handles["changed"]]
            again.close()
        assert llm.call_history == [] and answers.asks == asks and h.CALLS == []

    def test_it_leaves_the_runs_over_the_cap_in_the_log_for_a_later_load(
        self, tmp_path
    ):
        registry = _registry(_pay())
        with EventLog(tmp_path) as log:
            starter = _runner(registry, log)
            handles = [starter.start("pay").handle for _ in range(3)]
            starter.close()
            runner = _runner(registry, log, max_live=2)
            report = runner.load()
            assert (len(report["loaded"]), len(report["left"])) == (2, 1)
            assert sorted(report["loaded"] + report["left"]) == sorted(handles)
            assert len(runner.publish("paid", {"receipt": "R"})) == 2
            assert runner.load()["loaded"] == report["left"]
            runner.close()


class TestAStartThatStops:
    def test_a_start_a_budget_stops_is_indexed_and_resume_continues_it(self, tmp_path):
        """Review R3 (D-039): the first leg of a run is a leg like the others: a budget that
        spends it leaves the run open, indexed, and each ``resume`` takes the next steps with a
        fresh budget. Kills: an index that keeps only the ``running`` results of a start (the
        run would be open in the log and held by nobody)."""
        long = _doc(fsm=_long(), ident="long", inputs=("topic",), outputs=())
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(long), log, max_steps=1)
            first = runner.start("long", {"topic": "t"})
            assert (first.status, first.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
            handle = first.handle
            assert handle in runner.list_waiting()
            legs = []
            while handle in runner.list_waiting() and len(legs) < 6:
                legs.append(runner.resume(handle))
            stops = [(r.status, r.reason) for r in legs[:-1]]
            assert len(stops) >= 1 and set(stops) == {
                (Status.ABORTED, Reason.BUDGET_SPENT)
            }
            assert legs[-1].status is Status.OK and handle not in runner.list_waiting()
            assert run_marks(log.read(handle))[1]["status"] == "ok"
            runner.close()


class TestADeployClosesNothing:
    """Review R6 (D-038): the body that was logged decides whether a run continues, and only an
    explicit leg ever closes one; ``load``, ``notify`` and ``publish`` never write ``run/end``."""

    def test_a_load_after_a_documentation_edit_loses_nothing_and_the_run_ends(
        self, tmp_path
    ):
        """Kills: a take-back that compares the template identity first (a restart after an
        edited description closed every open run of that executable for good)."""
        with EventLog(tmp_path) as log:
            starter = _runner(_registry(_pay()), log)
            handle = starter.start("pay").handle
            starter.close()
            edited = _registry(_pay(description="the same body, one more sentence"))
            runner = _runner(edited, log)
            report = runner.load()
            assert report == {"loaded": [handle], "left": [], "lost": [], "failed": []}
            woken = runner.publish("paid", {"receipt": "R"})
            assert woken[handle].outputs == {"receipt": "R"}
            assert run_marks(log.read(handle))[1]["status"] == "ok"
            runner.close()

    def test_a_publish_to_a_run_whose_body_changed_reports_it_and_closes_nothing(
        self, tmp_path
    ):
        """The registry the Runner holds no longer serves the body (its template is neither
        current nor retained and the id's version has another body): the take-back reports
        ``failed/run_lost`` and leaves the run open and out of the index; the old document
        loads it again. Kills: a take-back that closes the run (a restart would destroy it)."""
        changed = _definition(
            returns={"receipt": "value.receipt"}, hold={"description": "x"}
        )
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log)
            handle = runner.start("pay").handle
            runner._registry = _registry(
                _doc(fsm=changed, ident="pay", inputs=(), outputs=("receipt",))
            )
            lost = runner.publish("paid", {"receipt": "R"})[handle]
            assert (lost.status, lost.reason) == (Status.FAILED, Reason.RUN_LOST)
            assert run_marks(log.read(handle))[1] is None  # open
            assert runner.list_waiting() == {}  # unindexed
            runner.close()
            again = _runner(_registry(_pay()), log)
            assert again.load()["loaded"] == [handle]
            again.close()


class TestAStopOfALegLeavesTheRunOpen:
    """Review R3 (D-039) under the Runner: a host that cancels its context while a leg runs
    stops that leg; the runs it holds are not destroyed."""

    def test_a_cancel_during_a_leg_leaves_the_run_open_and_a_new_runner_continues_it(
        self, tmp_path, monkeypatch
    ):
        token = CancelToken()
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log, cancel=token)
            first = runner.start("pay")
            real, taken = API.resume, {"n": 0}

            def resume_then_shutdown(self, conversation_id):
                out = real(self, conversation_id)
                taken["n"] += 1
                if taken["n"] == 2:  # the leg's take-back (the first is the delivery's)
                    token.cancel()
                return out

            monkeypatch.setattr(API, "resume", resume_then_shutdown)
            stopped = runner.notify(first.handle, "paid", {"receipt": "R-1"})
            monkeypatch.setattr(API, "resume", real)
            assert (stopped.status, stopped.reason) == (
                Status.ABORTED,
                Reason.CANCELLED,
            )
            assert stopped.handle == first.handle
            assert run_marks(log.read(first.handle))[1] is None  # open
            listed = runner.list_waiting()[first.handle]
            assert (listed["reason"], listed["notice"]) == (None, None)
            runner.close()
        with EventLog(tmp_path) as log:
            again = _runner(_registry(_pay()), log)
            assert again.load()["loaded"] == [first.handle]
            done = again.resume(first.handle)
            assert (done.status, done.outputs) == (Status.OK, {"receipt": "R-1"})
            again.close()


class TestWhatTheRunnerResumesWith:
    """Review R1 and R2 (D-037, D-038): a run is resumed with the notice it was given and with
    the executable it started on."""

    def test_a_near_cap_notice_with_a_secret_looking_entry_does_not_poison_the_run(
        self, tmp_path
    ):
        """The accepted notice is queued for a LATER wait; its redacted blob is longer than the
        cap. Kills: a rebuilt inbox that checks the cap again (publish, resume and load of the
        run then fail with ``LogCorruptError`` for ever)."""
        payload: dict[str, Any] = {"password": "x", "pad": ""}
        size = len(json.dumps(payload, separators=(",", ":")))
        payload["pad"] = "a" * (MAX_NOTICE_PAYLOAD_CHARS - size)
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log)
            run = runner.start("pay")
            assert runner.notify(run.handle, "later", payload) is None  # queued
            woken = runner.publish("paid", {"receipt": "R"})
            assert woken[run.handle].outputs == {
                "receipt": "R"
            }  # not a LogCorruptError
            runner.close()

    @pytest.mark.parametrize("entry", ["publish", "notify", "load"])
    def test_a_newer_version_in_the_registry_does_not_close_the_runs_of_the_older_one(
        self, entry, tmp_path
    ):
        """Version 2 of the document joins the registry while version 1 (still served) has an open
        run. The run is resumed with the template its ``run/start`` logged, not the greatest
        version of its id. Kills: ``registry.get(run.target)`` for every take-back (the run
        closes ``failed/run_lost`` on the first publish, notify or load)."""
        registry = _registry(_pay(version="1"))
        with EventLog(tmp_path) as log:
            first = _runner(registry, log)
            started = first.start("pay")
            handle = started.handle
            registry.add_document(_pay(version="2", description="one version later"))
            assert registry.get("pay").version == "2"
            runner = first
            if entry == "load":
                first.close()
                runner = _runner(registry, log)
                assert runner.load()["loaded"] == [handle]
            if entry == "notify":
                done = runner.notify(handle, "paid", {"receipt": "R-1"})
            else:
                done = runner.publish("paid", {"receipt": "R-1"})[handle]
            assert (done.status, done.outputs) == (Status.OK, {"receipt": "R-1"})
            assert done.identity.template_identity == started.identity.template_identity
            _, end = run_marks(log.read(handle))
            assert end is not None and end["status"] == "ok"
            runner.close()


class TestACancelOutranksTheYesOfALeg:
    """Review R7 (D-040): the approval gate of a leg sees the leg's cancel token, so the
    approver's yes never runs a flagged tool after the host cancelled (the D-033 rule, which only
    a bare ``API(context=)`` honoured)."""

    @pytest.mark.parametrize("path", ["runner", "executable"])
    def test_a_token_set_while_the_leg_takes_the_run_back_stops_the_flagged_tool(
        self, path, tmp_path, monkeypatch
    ):
        """The token is set right after the take-back (a host shutting down), the approver says
        yes: the tool does not run, on the ``Runner`` and on ``Executable.resume``. Kills: a leg
        whose API is built with no view of its context's token (the probe asks the approver
        before the round's hook reads the token)."""
        token = CancelToken()
        answers = _Answers()  # pending
        executable = _approval(answers)
        with EventLog(tmp_path) as log:
            context = RunContext(
                llm_interface=_llm(), event_log=log, tools=h._tools(), cancel=token
            )
            if path == "runner":
                runner = _runner(
                    _registry(executables=[executable]),
                    log,
                    tools=h._tools(),
                    cancel=token,
                )
                first = runner.start("seam", {"topic": "why"})
            else:
                first = executable.run({"topic": "why"}, context=context)
            assert (first.status, first.reason) == (RUNNING, Reason.AWAITING_APPROVAL)
            answers.answer = True  # the human says yes ...
            real = API.resume

            def resume_then_cancel(self, conversation_id):
                out = real(self, conversation_id)
                token.cancel()  # ... and the host cancels while the leg takes the run back
                return out

            monkeypatch.setattr(API, "resume", resume_then_cancel)
            if path == "runner":
                result = runner.resume(first.handle)
                runner.close()
            else:
                result = executable.resume(first.handle, context=context)
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert h.CALLS == []

    def test_a_notice_is_still_delivered_while_the_token_is_set_and_no_wait_is_ended(
        self, tmp_path
    ):
        """Green on the parent by design. The view is the leg's alone. A take-back that only
        delivers (``notify``) reads no token:
        the notice is taken and its deliver written, then the leg stops at once (its token).
        Kills: the view handed to the take-back (the wait would end ``aborted/cancelled``, the
        notice unsent for ever)."""
        token = CancelToken()
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log, cancel=token)
            run = runner.start("pay")
            token.cancel()
            result = runner.notify(run.handle, "paid", {"receipt": "R"})
            assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
            assert _types(log, run.handle).count("notice/deliver") == 1
            runner.close()


class _ShutdownAt(ScriptedLLM):
    """Sets ``token`` while its ``n``-th reply is written (a host shutting down mid-leg)."""

    def __init__(self, token: CancelToken, n: int) -> None:
        super().__init__(default_response="r")
        self.token, self.n, self.seen = token, n, 0

    def generate_response(self, request: Any) -> Any:
        self.seen += 1
        if self.seen == self.n:
            self.token.cancel()
        return super().generate_response(request)


def _logged(log: EventLog, handle: str, key: str) -> list[Any]:
    """Every value the blobs of *handle*'s events hold under the context key *key*, in order."""
    found: list[Any] = []

    def look(node: Any) -> None:
        if isinstance(node, dict):
            if key in node:
                found.append(node[key])
            for child in node.values():
                look(child)
        elif isinstance(node, list):
            for child in node:
                look(child)

    for event in log.read(handle):
        for name, ref in event.items():
            if not (name.endswith("_ref") and isinstance(ref, str)):
                continue
            try:
                blob = log.get_json(ref)
            except Exception:  # a blob that is no JSON of the context (a request body)
                continue
            look(blob)
    return found


def _fan() -> dict[str, Any]:
    """``start`` -> ``work`` (a parallel map of the tool ``search`` over ``queries``) -> ``done``."""
    from tests.test_fsm_llm import test_one_graph_parallel_form as form

    fsm = form._definition()
    fsm["initial_state"] = "start"
    fsm["states"]["work"]["response_instructions"] = "Say you are searching."
    fsm["states"]["start"] = {
        "id": "start",
        "description": "Start",
        "purpose": "Greet",
        "response_instructions": "Say hello.",
        "transitions": [{"target_state": "work", "description": "go"}],
    }
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "fan",
        "contract": {"inputs": ["queries"], "outputs": ["hits"]},
        "requires": {"tools": "some"},
        "body": {"fsm": fsm},
    }


class TestACancelInALegFinalizesNothing:
    """Review P1 (D-049): a set token STOPS a held leg and writes no final record at a wait, a
    pending approval or a parallel state, so the run is open and a later leg continues it. On
    51b14c9c each of these ended the record ``cancelled`` and the next leg took its failure edge
    (the wait and the approval were destroyed while the run read as open)."""

    def test_a_cancel_while_the_run_enters_its_wait_leaves_the_wait_waiting(
        self, tmp_path
    ):
        """The token is set while the reply of the step that enters ``hold`` is written. Kills:
        a wait ended ``aborted/cancelled`` (``publish`` then reaches nothing and ``resume`` ends
        in ``sorry``)."""
        token = CancelToken()
        with EventLog(tmp_path) as log:
            runner = _runner(
                _registry(_pay()), log, llm=_ShutdownAt(token, 2), cancel=token
            )
            first = runner.start("pay")
            assert (first.status, first.reason) == (Status.ABORTED, Reason.CANCELLED)
            assert first.handle and run_marks(log.read(first.handle))[1] is None
            records = _logged(log, first.handle, "wait_result")
            assert {r["status"] for r in records} == {"running"}
            runner.close()
        with EventLog(tmp_path) as log:  # the host came back, with no token set
            again = _runner(_registry(_pay()), log)
            assert again.load()["loaded"] == [first.handle]
            assert again.list_waiting()[first.handle]["reason"] is NOTICE
            done = again.publish("paid", {"receipt": "R-1"})[first.handle]
            assert (done.status, done.outputs) == (Status.OK, {"receipt": "R-1"})
            assert done.detail["final_state"] == "done"
            again.close()

    async def test_the_async_twin_leaves_the_wait_waiting_too(self, tmp_path):
        """The same body on the loop (``astart``): the held view reads the token the same way."""
        token = CancelToken()
        with EventLog(tmp_path) as log:
            runner = _runner(
                _registry(_pay()), log, llm=_ShutdownAt(token, 2), cancel=token
            )
            first = await runner.astart("pay")
            assert (first.status, first.reason) == (Status.ABORTED, Reason.CANCELLED)
            records = _logged(log, first.handle, "wait_result")
            assert {r["status"] for r in records} == {"running"}
            assert run_marks(log.read(first.handle))[1] is None
            runner.close()

    def test_a_cancel_while_a_pending_approval_is_taken_back_leaves_it_pending(
        self, tmp_path, monkeypatch
    ):
        """The R7 row followed one leg further: the human's yes runs nothing (D-040) and the
        approval is still pending for the next leg, which asks the approver again and runs the
        tool once. Kills: a pending approval ended ``failed/cancelled`` (the next leg never
        asked and the run ended ``ok`` in its failure state with no tool run)."""
        token = CancelToken()
        answers = _Answers()  # pending
        executable = _approval(answers)
        with EventLog(tmp_path) as log:
            runner = _runner(
                _registry(executables=[executable]),
                log,
                tools=h._tools(),
                cancel=token,
            )
            first = runner.start("seam", {"topic": "why"})
            assert (first.status, first.reason) == (RUNNING, Reason.AWAITING_APPROVAL)
            answers.answer = True
            real = API.resume

            def resume_then_cancel(self, conversation_id):
                out = real(self, conversation_id)
                token.cancel()
                return out

            monkeypatch.setattr(API, "resume", resume_then_cancel)
            stopped = runner.resume(first.handle)
            monkeypatch.setattr(API, "resume", real)
            assert (stopped.status, stopped.reason) == (
                Status.ABORTED,
                Reason.CANCELLED,
            )
            assert h.CALLS == [] and run_marks(log.read(first.handle))[1] is None
            runner.close()
        asked = answers.asks
        with EventLog(tmp_path) as log:
            again = _runner(_registry(executables=[executable]), log, tools=h._tools())
            assert again.load()["loaded"] == [first.handle]
            listed = again.list_waiting()[first.handle]
            assert listed["reason"] is Reason.AWAITING_APPROVAL
            done = again.resume(first.handle)
            assert (done.status, done.detail["final_state"]) == (Status.OK, "done")
            assert answers.asks == asked + 1 and h.CALLS == [("mail", "why")]
            again.close()

    def test_a_cancel_before_a_parallel_state_starts_leaves_its_branches_to_the_next_leg(
        self, tmp_path
    ):
        """The token is set while the reply of the step that enters ``work`` is written: no
        branch started, no marker, no final record. Kills: the state ended ``failed/cancelled``
        (the next leg took ``apology`` and no search ever ran)."""
        from tests.test_fsm_llm import test_one_graph_parallel as par

        par.CALLS.clear()
        token = CancelToken()
        registry = _registry(_fan())
        with EventLog(tmp_path) as log:
            runner = _runner(
                registry,
                log,
                llm=_ShutdownAt(token, 2),
                tools=par._tools(),
                cancel=token,
            )
            first = runner.start("fan", {"queries": ["a", "b", "c"]})
            assert (first.status, first.reason) == (Status.ABORTED, Reason.CANCELLED)
            assert first.handle and par.CALLS == []
            records = _logged(log, first.handle, "parallel_result")
            assert all(r["status"] == "running" for r in records)
            assert not any("started" in r for r in records)
            runner.close()
        with EventLog(tmp_path) as log:
            again = _runner(registry, log, tools=par._tools())
            assert again.load()["loaded"] == [first.handle]
            done = again.resume(first.handle)
            assert (done.status, done.detail["final_state"]) == (Status.OK, "done")
            assert sorted(par.CALLS) == ["search:a", "search:b", "search:c"]
            again.close()
        par.CALLS.clear()

    def test_a_run_that_keeps_no_continuation_still_ends_the_wait_cancelled(
        self, tmp_path
    ):
        """Green on the parent by design: the rule is the HELD leg's. A child run (its context
        names a parent: nothing could resume it) with a log ends the record as before. Kills: a
        view that says ``held`` for every leg."""
        token = CancelToken()
        executable = _registry(_pay()).get("pay")
        with EventLog(tmp_path) as log:
            context = RunContext(
                llm_interface=_ShutdownAt(token, 2),
                event_log=log,
                cancel=token,
                parent="host-request-1",
            )
            result = executable.run({}, context=context)
            assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
            (handle,) = log.conversation_ids()
            statuses = [r["status"] for r in _logged(log, handle, "wait_result")]
            assert "aborted" in statuses
            assert run_marks(log.read(handle))[0] is None  # and no run is held


# ---- one caller at a time, notices are data -----------------------------------------------------


class _Blocking(ScriptedLLM):
    """A double whose reply waits for ``release`` once ``block`` is set (``entered`` says so)."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.block, self.entered, self.release = (
            False,
            threading.Event(),
            threading.Event(),
        )

    def generate_response(self, request: Any) -> Any:
        if self.block:
            self.entered.set()
            assert self.release.wait(_BOUND)
        return super().generate_response(request)


class TestNotify:
    def test_a_notice_is_never_a_user_message_and_resume_takes_one(self, tmp_path):
        """A run that waits for a user message: the notice queues, steps nothing, and the run
        still waits; ``resume`` with a message ends it."""
        llm = _llm(extraction_data={}, responses={"done": "Thanks"})
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_doc(fsm=_needs_user(), ident="ask", outputs=("name",))), log, llm)  # fmt: skip
            run = runner.start("ask", {"topic": "t"})
            assert (run.status, run.reason) == (RUNNING, Reason.NEEDS_USER_INPUT)
            calls = len(llm.call_history)

            assert runner.notify(run.handle, "name", {"name": "Bo"}) is None

            assert len(llm.call_history) == calls
            assert (
                runner.list_waiting()[run.handle]["reason"] is Reason.NEEDS_USER_INPUT
            )
            llm.extraction_data = {"name": "Ann"}
            done = runner.resume(run.handle, message="Ann")
            assert (done.status, done.outputs) == (Status.OK, {"name": "Ann"})
            runner.close()

    def test_a_held_run_refuses_another_caller_and_writes_nothing(self, tmp_path):
        """A leg holds the run (its reply waits); ``notify`` and ``resume`` from another thread
        raise at once, a broadcast does not reach it and nothing is queued. Kills: a notify handed
        to a run another caller drives."""
        llm = _Blocking(
            extraction_data={}, responses={"done": "Thanks"}, default_response="r"
        )
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_doc(fsm=_needs_user(), ident="ask", outputs=("name",))), log, llm)  # fmt: skip
            handle = runner.start("ask", {"topic": "t"}).handle
            llm.extraction_data, llm.block = {"name": "Ann"}, True
            done: list[Any] = []
            leg = threading.Thread(
                target=lambda: done.append(runner.resume(handle, message="Ann"))
            )
            leg.start()
            assert llm.entered.wait(_BOUND)
            try:
                from fsm_llm.engine.executables import RunHeldError

                # review P8 (D-053): one type for "held, retry", from notify and resume alike
                with pytest.raises(RunHeldError, match="held"):
                    runner.notify(handle, "paid", {"receipt": "R"})
                with pytest.raises(RunHeldError, match="held"):
                    runner.resume(handle)
                assert runner.publish("paid", {"receipt": "R"}) == {}
                assert handle not in runner.list_waiting()
            finally:
                llm.release.set()
                leg.join(_BOUND)
            assert done[0].status is Status.OK
            assert "notice/send" not in _types(log, handle)
            runner.close()

    def test_what_a_runner_refuses_before_anything(self, tmp_path):
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log)
            run = runner.start("pay")
            with pytest.raises(ValueError, match="notice"):
                runner.notify(run.handle, "not a name", {})
            with pytest.raises(ValueError, match="notice"):
                runner.publish("not a name")
            with pytest.raises(ExecutableError, match="not indexed"):
                runner.notify("no-such-run", "paid")
            with pytest.raises(ExecutableError, match="not indexed"):
                runner.resume("no-such-run")
            assert set(runner.list_waiting()) == {run.handle}
            assert _types(log, run.handle).count("notice/send") == 0
            runner.close()


class TestWhatANotifyAndAPublishTellTheCaller:
    """Review R4 and R5 (D-044): no notice is lost with no signal, and no delivery is repeated
    because of a refusal that came after it."""

    async def test_a_publish_names_the_run_another_caller_held_when_it_came(
        self, tmp_path
    ):
        """A targeted notice of another name holds the run for a take-back (queue only, no leg)
        while the broadcast it waits for arrives. Kills: a broadcast that skips such a run with
        no entry (the notice is lost for that run and nothing says retry)."""
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log)
            first = await runner.astart("pay")
            other, published = await asyncio.gather(
                runner.anotify(first.handle, "unrelated", {"x": 1}),
                runner.apublish("paid", {"receipt": "R-1"}),
            )
            assert other is None
            from fsm_llm.engine.executables import RunHeldError

            assert isinstance(published[first.handle], RunHeldError)
            assert "held" in str(published[first.handle])
            assert (
                _types(log, first.handle).count("notice/send") == 1
            )  # the unrelated one
            retried = await runner.apublish("paid", {"receipt": "R-1"})
            assert retried[first.handle].status is Status.OK
            runner.close()

    def test_a_notify_never_raises_held_after_it_delivered(self, tmp_path, monkeypatch):
        """Another process takes the run between the take-back that delivered and the leg. The
        notice was delivered: the call reports it (``running``, no reason, ``delivered``) and the
        index no longer says the run waits for it; ``resume`` drives it, with no duplicate.
        Kills: the refusal surfacing after the delivery (the retry queues a second notice)."""
        from fsm_llm.engine.executables import runner as runner_module
        from fsm_llm.runtime.checkpoint import undelivered_notices

        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log)
            handle = runner.start("pay").handle
            real, other = runner_module.Runner._leg, EventLog(tmp_path)

            async def leg_after_another_holder(self, handle_, run, message):
                other.open_existing(handle_)  # another process takes the lock right now
                try:
                    return await real(self, handle_, run, message)
                finally:
                    other.release(handle_)

            monkeypatch.setattr(runner_module.Runner, "_leg", leg_after_another_holder)
            result = runner.notify(handle, "paid", {"receipt": "R-1"})
            monkeypatch.setattr(runner_module.Runner, "_leg", real)
            other.close()
            assert (result.status, result.reason, result.handle) == (
                RUNNING,
                None,
                handle,
            )
            assert result.detail == {"delivered": True}
            kinds = _types(log, handle)
            assert (kinds.count("notice/send"), kinds.count("notice/deliver")) == (1, 1)
            listed = runner.list_waiting()[handle]
            assert (listed["reason"], listed["notice"]) == (None, None)
            assert (
                runner.publish("paid", {"receipt": "R-1"}) == {}
            )  # nothing waits for it
            done = runner.resume(handle)
            assert (done.status, done.outputs) == (Status.OK, {"receipt": "R-1"})
            assert undelivered_notices(log.read(handle)) == []
            runner.close()

    def test_a_leg_that_fails_after_a_delivery_leaves_no_stale_wait(
        self, tmp_path, monkeypatch
    ):
        """Any failure of the leg after the delivery: the index entry no longer says the run
        waits for the notice a later broadcast would send again. Kills: a failed leg that keeps
        the old wait."""
        from fsm_llm.engine.executables import runner as runner_module

        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log)
            handle = runner.start("pay").handle

            async def boom(self, handle_, run, message):
                raise RuntimeError("the leg failed")

            monkeypatch.setattr(runner_module.Runner, "_leg", boom)
            with pytest.raises(RuntimeError, match="leg failed"):
                runner.notify(handle, "paid", {"receipt": "R"})
            monkeypatch.undo()
            listed = runner.list_waiting()[handle]
            assert (listed["reason"], listed["notice"]) == (None, None)
            assert runner.publish("paid", {"receipt": "R"}) == {}
            runner.close()


class TestLoadCompletesADeliveryTheLogStillHolds:
    def test_a_notice_sent_and_never_settled_is_delivered_by_the_probe_with_no_step(
        self, tmp_path, monkeypatch
    ):
        """Review R12: the process died between ``notice/send`` and the settle that takes it. A
        new Runner's ``load`` takes the rebuilt notice in its probe (no model call, no approver),
        the run waits no more (reason ``None``) and ``resume`` drives it. Kills: a probe that
        only reads (the run is listed as waiting for a notice its inbox already holds)."""
        from fsm_llm.engine.api import notices

        registry, llm = _registry(_pay()), _llm()
        with EventLog(tmp_path) as log:
            first = _runner(registry, log, llm)
            handle = first.start("pay").handle
            real, calls = notices.suspension_of, {"n": 0}

            def died_before_the_settle(api, conversation_id):
                calls["n"] += 1
                return None if calls["n"] == 1 else real(api, conversation_id)

            monkeypatch.setattr(notices, "suspension_of", died_before_the_settle)
            assert first.notify(handle, "paid", {"receipt": "R-1"}) is None
            monkeypatch.setattr(notices, "suspension_of", real)
            first.close()
            assert _types(log, handle).count("notice/deliver") == 0
            before = len(llm.call_history)
            runner = _runner(registry, log, llm)
            assert runner.load()["loaded"] == [handle]
            assert len(llm.call_history) == before  # no model call
            assert _types(log, handle).count("notice/deliver") == 1
            assert runner.list_waiting()[handle]["reason"] is None
            done = runner.resume(handle)
            assert (done.status, done.outputs) == (Status.OK, {"receipt": "R-1"})
            runner.close()


class TestNoZombieRuns:
    def test_a_workflow_step_leaves_no_open_run_in_the_log(self, tmp_path):
        """Review R9 (D-042): an ``ExecutableStep`` derives its context from the workflow's
        (a parent is set), so its body is no resumable run: the suspension is ended, the step
        takes its error route and nothing open is left for a later ``load`` to wake."""
        import fsm_llm.workflows.executable  # noqa: F401  (registers the workflow kind)
        from tests.test_fsm_llm_workflows.test_workflow_executable import _call_workflow

        waiter = _doc(
            fsm=_definition(returns={"receipt": "value.receipt"}),
            ident="waiter",
            inputs=("topic",),
            outputs=("receipt",),
        )
        registry = _registry(waiter)
        workflow = _call_workflow(registry, "waiter")
        with EventLog(tmp_path) as log:
            context = RunContext(llm_interface=_llm(), event_log=log, registry=registry)
            result = workflow.run({"subject": "s"}, context=context)
            assert result.status is not Status.OK  # the step took its error route
            marks = [run_marks(log.read(cid)) for cid in log.conversation_ids()]
            assert [m for m in marks if m[0] is not None and m[1] is None] == []
        with EventLog(tmp_path) as log:
            runner = _runner(registry, log)
            assert runner.load() == {"loaded": [], "left": [], "lost": [], "failed": []}
            assert runner.publish("paid", {"receipt": "R"}) == {}
            runner.close()

    async def test_a_stopped_workflow_run_is_not_indexed_and_holds_no_slot(
        self, tmp_path
    ):
        """Review P3 (D-051): a ``workflow`` run that a budget stops returns ``aborted`` with its
        instance id as a handle, but no run of the log holds it. Kills: an index that takes every
        ``aborted`` result with a handle (a zombie entry that held the only ``max_live`` slot, made
        ``resume`` raise and never left)."""
        import fsm_llm.workflows.executable  # noqa: F401  (registers the workflow kind)
        from tests.test_fsm_llm_workflows.test_workflow_executable import (
            _chain,
            _document,
        )

        registry = ExecutableRegistry()
        registry.add_document(_document(_chain(5), ident="wf"))
        with EventLog(tmp_path) as log:
            context = RunContext(llm_interface=_llm(), event_log=log, max_steps=2)
            from fsm_llm.engine.executables import Runner

            runner = Runner(registry, context=context, max_live=1)
            first = await runner.astart("wf")
            assert (first.status, first.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
            assert first.handle and runner.list_waiting() == {}
            again = await runner.astart(
                "wf"
            )  # not refused by the cap: nothing holds the slot
            assert again.reason is Reason.BUDGET_SPENT
            runner.close()

    def test_an_open_run_is_a_run_start_with_no_run_end(self, tmp_path):
        """The test the index applies to an ``aborted`` result (D-051): a waiting run is open, an
        ended one, an unknown handle and no handle are not. Kills: a test that ignores ``run/end``."""
        from fsm_llm.engine.executables.runner import _is_open

        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log)
            waiting, ended = runner.start("pay"), runner.start("pay")
            runner.notify(ended.handle, "paid", {"receipt": "R"})
            handles = [waiting.handle, ended.handle, "no-such-run", None]
            assert [_is_open(log, h) for h in handles] == [True, False, False, False]
            from unittest.mock import patch

            from fsm_llm.engine.executables import runner as runner_module

            with patch.object(runner_module, "run_marks", side_effect=OSError("disk")):
                with patch.object(runner_module, "logger") as logged:
                    assert (
                        _is_open(log, waiting.handle) is False
                    )  # unreadable: left to load
            (call,) = logged.warning.call_args_list
            assert waiting.handle in call.args[0] and "OSError" in call.args[0]
            runner.close()


class TestADeterministicStopEndsTheRun:
    """Review P4 (D-052): a prompt over the cap is refused again by every leg, so it ENDS the
    run (``failed/prompt_too_large`` and its ``run/end``) instead of leaving it open for ever."""

    @staticmethod
    def _too_large_from(n: int) -> ScriptedLLM:
        class _Big(ScriptedLLM):
            seen = 0

            def generate_response(self, request: Any) -> Any:
                self.seen += 1
                if self.seen >= n:
                    raise PromptTooLargeError("the system prompt is over the cap")
                return super().generate_response(request)

        return _Big(default_response="r")

    def test_a_start_that_meets_it_is_failed_closed_and_holds_no_slot(self, tmp_path):
        """Kills: ``aborted/prompt_too_large`` left open and indexed (it held the only slot)."""
        with EventLog(tmp_path) as log:
            runner = _runner(
                _registry(_pay()), log, llm=self._too_large_from(2), max_live=1
            )
            first = runner.start("pay")
            assert (first.status, first.reason) == (
                Status.FAILED,
                Reason.PROMPT_TOO_LARGE,
            )
            end = run_marks(log.read(first.handle))[1]
            assert (end["status"], end["reason"]) == ("failed", "prompt_too_large")
            assert runner.list_waiting() == {}
            assert (
                runner.start("pay").reason is Reason.PROMPT_TOO_LARGE
            )  # not push_failed
            runner.close()

    def test_a_later_leg_that_meets_it_ends_the_run_and_the_index_lets_it_go(
        self, tmp_path
    ):
        """The run waits (two replies), a notice wakes it and the leg meets the prompt. Kills:
        a leg that leaves such a run open (every later leg would meet it again)."""
        with EventLog(tmp_path) as log:
            runner = _runner(_registry(_pay()), log, llm=self._too_large_from(3))
            run = runner.start("pay")
            assert (run.status, run.reason) == (RUNNING, NOTICE)
            done = runner.notify(run.handle, "paid", {"receipt": "R"})
            assert (done.status, done.reason) == (
                Status.FAILED,
                Reason.PROMPT_TOO_LARGE,
            )
            assert run_marks(log.read(run.handle))[1]["reason"] == "prompt_too_large"
            assert runner.list_waiting() == {}
            runner.close()


def test_the_unreadable_log_of_a_held_run_is_a_warning_not_silence(tmp_path):
    """Review R18: ``_ended`` answers False for a log it cannot read (the run stays indexed) and
    says so once. Kills: a bare ``except: return False`` with no trace."""
    from unittest.mock import patch

    from fsm_llm.engine.executables import runner as runner_module

    with patch.object(runner_module, "has_ended", side_effect=OSError("disk")):
        with patch.object(runner_module, "logger") as logged:
            assert runner_module._ended(None, "handle-1") is False
    (call,) = logged.warning.call_args_list
    assert "handle-1" in call.args[0] and "OSError" in call.args[0]


def test_the_drive_of_a_run_shadows_no_function_of_its_module():
    """Review R18: a local ``held`` in ``_drive`` shadowed ``run_outcome.held`` (a later call
    ``held(handle)`` there would raise ``TypeError``)."""
    import ast
    import inspect

    from fsm_llm.engine.executables import adapters

    tree = ast.parse(textwrap.dedent(inspect.getsource(adapters.FsmInstance._drive)))
    stored = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    assert "held" not in stored


class TestConstructionAndClose:
    def test_it_needs_an_event_log_that_stores_values_and_a_whole_cap(
        self, tmp_path, subtests
    ):
        from fsm_llm.engine.executables import Runner

        registry = _registry(_pay())
        for log in (None, EventLog(tmp_path / "shape", privacy="shape")):
            with subtests.test(log=log), pytest.raises(ValueError, match="event log"):
                Runner(
                    registry, context=RunContext(llm_interface=_llm(), event_log=log)
                )
        for cap in (0, -1, True, 1.5, "2"):
            with subtests.test(cap=cap), pytest.raises(ValueError, match="max_live"):
                _runner(registry, tmp_path / "log", max_live=cap)

    def test_it_refuses_a_context_that_names_a_parent(self, tmp_path):
        """Review P3 (D-051): a run under a derived context keeps no continuation (D-042), so a
        Runner on one would end every run that stops to wait. Kills: a Runner that accepts it."""
        from fsm_llm.engine.executables import Runner

        with EventLog(tmp_path) as log:
            child = RunContext(llm_interface=_llm(), event_log=log).derive(parent="r-7")
            with pytest.raises(ValueError, match="parent"):
                Runner(_registry(_pay()), context=child)

    def test_it_is_exported_by_its_package_and_not_loaded_by_import_fsm_llm(self):
        """``fsm_llm.engine.executables`` exports it (the API snapshot lists it); ``import
        fsm_llm`` loads none of that package (the laziness table pins it)."""
        import fsm_llm.engine.executables as executables

        assert "Runner" in executables.__all__ and "RunHeldError" in executables.__all__
        assert executables.Runner.__module__ == "fsm_llm.engine.executables.runner"
        probe = (
            "import sys, fsm_llm; print('fsm_llm.engine.executables' in sys.modules)"
        )
        done = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                f"import sys; sys.path.insert(0, {str(REPO / 'src')!r}); {probe}",
            ],
            capture_output=True,
            text=True,
            timeout=120 * current_timing_factor(),
            env=child_env(),
        )
        assert done.stdout.strip() == "False", done.stderr[-2000:]

    def test_close_forgets_the_index_and_closes_only_a_log_it_opened(self, tmp_path):
        """The runs stay open in the log. Kills: a close that leaves the log it opened open."""
        registry = _registry(_pay())
        owned = _runner(registry, tmp_path / "owned")
        handle = owned.start("pay").handle
        owned.close()
        assert owned._log._closed is True and owned.list_waiting() == {}
        with pytest.raises(ExecutableError, match="closed"):
            owned.start("pay")
        with EventLog(tmp_path / "owned") as log:
            assert run_marks(log.read(handle))[1] is None  # still open
        with EventLog(tmp_path / "hosted") as log:
            hosted = _runner(registry, log)
            hosted.start("pay")
            hosted.close()
            assert log._closed is False  # the host's log
            again = _runner(registry, log)
            assert len(again.load()["loaded"]) == 1
            again.close()


class _CancelledOnce(ScriptedLLM):
    """A double whose next reply raises ``CancelledError`` once ``armed`` is set."""

    armed = False

    def generate_response(self, request: Any) -> Any:
        if self.armed:
            self.armed = False
            raise asyncio.CancelledError
        return super().generate_response(request)


def test_a_cancel_inside_a_delivery_propagates_and_the_run_it_ended_leaves_the_index(
    tmp_path,
):
    """A cancel in the leg of the first receiver is never swallowed: the run is closed
    ``aborted/cancelled`` by its own ``finally`` and leaves the index; the broadcast stops there, so
    the second receiver still waits and a later publish wakes it. Kills: an ended run kept indexed
    after a cancel (the ended read only for an ``Exception``)."""
    llm = _CancelledOnce(default_response="r")
    with EventLog(tmp_path) as log:
        runner = _runner(_registry(_pay()), log, llm)
        first, second = runner.start("pay"), runner.start("pay")
        llm.armed = True
        with pytest.raises(asyncio.CancelledError):
            runner.publish("paid", {"receipt": "R"})
        _, end = run_marks(log.read(first.handle))
        assert end is not None and (end["status"], end["reason"]) == (
            "aborted",
            "cancelled",
        )
        assert list(runner.list_waiting()) == [second.handle]
        assert (
            runner.publish("paid", {"receipt": "R"})[second.handle].status is Status.OK
        )
        runner.close()
