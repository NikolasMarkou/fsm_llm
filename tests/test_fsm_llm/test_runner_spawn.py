"""Spawned runs under the ``Runner`` (plan b437dce8 step 11, D-001): ``call.spawn``, ``inbox``, ``as``
and the notice ``call_done``.

A ``call`` state with ``spawn: true`` starts its target as a ROOT run (its own conversation tree and
event log, ``run/start`` naming the spawner) that the ``Runner`` hosts on its own thread (a sync
caller) or task (an async caller); the parent moves on at once, and the child's end reaches it as the
notice ``call_done`` (source ``run``, correlation the child's handle) that a ``wait`` state joins.
Every row runs the real core with the ``Gated`` double of ``spawn_support`` (no network, no model):
the child parks in ``w2`` until the row opens the gate, so the row controls when it ends. The form's
own rows are in ``test_call_spawn.py``; the loader and model-origin rows are there and in
``test_policy.py``. Each row names the mutant it kills.
"""

from __future__ import annotations

import asyncio
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.aio import run_sync
from fsm_llm.constants import RUN_UNTRUSTED_LABEL
from fsm_llm.core.codes import Reason, Status
from fsm_llm.engine.context import CancelToken, RunBudget, RunContext
from fsm_llm.engine.executables import GraphExecutable, Runner
from fsm_llm.engine.executables.runner_children import ChildHost
from fsm_llm.memory import WorkingMemory
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.testing.doubles import state_in_prompt
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.event_log_support import _Dead
from tests.test_fsm_llm.spawn_support import (
    BOUND,
    CALL_STATUS,
    Gated,
    boss,
    chat_state,
    ended,
    envelope,
    join_state,
    launch_state,
    registry,
    runner_of,
    sends,
    types,
    wait_children,
    worker,
)
from tests.test_fsm_llm.test_event_log_crash import _Crash
from tests.test_fsm_llm.test_executable_code_backed import _Probe

RUNNING, USER = Status.RUNNING, Reason.NEEDS_USER_INPUT


def _children(log: EventLog, parent: str) -> list[str]:
    """The handles of the runs whose ``run/start`` names *parent* (read from the logs)."""
    found = []
    for handle in log.conversation_ids():
        start, _ = run_marks(log.read(handle))
        if start is not None and start.get("parent") == parent:
            found.append(handle)
    return found


def _is_a_child(log: EventLog, handle: str) -> bool:
    start, _ = run_marks(log.read(handle))
    return start is not None and start.get("source") == "run"


def _replies(llm: Gated, state: str) -> int:
    """How many replies the double wrote for *state*."""
    return sum(
        1
        for name, request in llm.call_history
        if name == "generate_response"
        and state_in_prompt(request.system_prompt) == state
    )


def _boot(
    log: EventLog, llm: Gated | None = None, *docs: dict[str, Any], **context: Any
) -> tuple[Runner, Gated]:
    llm = llm or Gated()
    reg = registry(*(docs or (worker(), boss())))
    return runner_of(reg, log, llm, **context), llm


class TestTheEndToEndRun:
    def test_two_messages_are_answered_while_the_child_runs_then_the_parent_joins_it(
        self, tmp_path: Path
    ) -> None:
        """The exit of the form: the spawned child is parked mid-run while its parent answers two
        messages, then ends; the parent reaches its ``wait``, takes ``call_done`` and returns the
        child's declared outputs through the wait's ``returns``. Kills: a spawn that blocks the
        parent until the child ends, a child that is a pushed frame (the parent could not answer),
        a ``call_done`` that is lost, delivered twice or never reaches the ``returns``."""
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm)
            started = runner.start("boss")
            assert (started.status, started.reason) == (RUNNING, USER)
            parent = started.handle
            assert parent is not None and llm.entered.wait(BOUND)
            (child,) = _children(log, parent)
            assert not ended(log, child)  # the child is parked, mid-run

            seen = _replies(llm, "chat")
            for text in ("hello", "how are you"):
                leg = runner.resume(parent, message=text)
                assert (leg.status, leg.reason) == (RUNNING, USER)
                assert _replies(llm, "chat") > seen  # each message is answered
                seen = _replies(llm, "chat")
            assert not ended(log, child) and sends(log, parent) == []

            llm.gate.set()
            wait_children(runner)
            assert ended(log, child)
            # the parent waits for its USER: a run's notice is not delivered to it (D-016)
            assert sends(log, parent) == []

            final = runner.resume(parent, message="go")

            assert final.status is Status.OK
            label = RUN_UNTRUSTED_LABEL
            assert final.outputs == {"worker_out": {"result": f"{label} child-done"}}
            (send,) = sends(log, parent)
            assert send["source"] == "run" and send["payload_ref"]
            body = log.get_json(send["payload_ref"])
            assert body["correlation"] == child
            assert (
                body["payload"]["handle"] == child and body["payload"]["status"] == "ok"
            )
            delivers = [e for e in log.read(parent) if e["type"] == "notice/deliver"]
            assert [d["send_seq"] for d in delivers] == [send["seq"]]
            assert runner.list_waiting() == {}
            runner.close()

    def test_the_child_is_a_root_run_of_its_own_log(self, tmp_path: Path) -> None:
        """The child's log holds its own ``run/start`` (source ``run``, the spawner as ``parent``,
        its ``depth``) and its ``run/end`` with the declared outputs; the parent's ``run/start``
        carries neither. Kills: a child written into the parent's log (a pushed frame), a child
        with no ``parent`` (it could not be joined after a restart), a parent start that gained a
        field."""
        llm = Gated(block=None)
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm)
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            (child,) = _children(log, parent)
            assert child != parent and sorted(log.conversation_ids()) == sorted(
                [parent, child]
            )
            # the greeting is logged under the child's own id, before its `run/start`
            assert types(log, child)[:3] == [
                "llm/request",
                "llm/response",
                "context/record",
            ]
            assert "run/start" in types(log, child)
            start, end = run_marks(log.read(child))
            assert start is not None and end is not None
            assert (start["source"], start["parent"], start["depth"]) == (
                "run",
                parent,
                1,
            )
            assert (end["status"], end["target"]) == ("ok", "worker")
            assert log.get_json(end["outputs_ref"])["outputs"] == {
                "result": "child-done"
            }
            parent_start = run_marks(log.read(parent))[0]
            assert parent_start is not None
            assert parent_start["source"] == "user" and "depth" not in parent_start
            assert "outputs_ref" not in (run_marks(log.read(parent))[1] or {})
            runner.close()

    async def test_an_async_caller_hosts_the_child_on_a_task(
        self, tmp_path: Path
    ) -> None:
        """The same run from an event loop: the child is a TASK, the loop stays free while it is
        parked. Kills: a spawn that blocks the loop, a host that starts a thread for an async
        caller, an ``a`` twin that is not the body."""
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm)
            started = await runner.astart("boss")
            assert (started.status, started.reason) == (RUNNING, USER)
            parent = started.handle
            assert parent is not None
            assert await asyncio.to_thread(llm.entered.wait, BOUND)
            (child,) = _children(log, parent)
            (host,) = runner._table.hosts.values()
            assert host.task is not None and host.thread is None
            leg = await runner.aresume(parent, message="hello")  # the loop is free
            assert (leg.status, leg.reason) == (RUNNING, USER)
            llm.gate.set()
            await asyncio.to_thread(wait_children, runner)
            assert ended(log, child)
            final = await runner.aresume(parent, message="go")
            assert final.status is Status.OK
            assert final.outputs["worker_out"]["result"].endswith("child-done")
            await runner.aclose()

    def test_a_sync_caller_hosts_the_child_on_a_thread(self, tmp_path: Path) -> None:
        """Kills: a sync caller whose child shares the caller's thread (it could never be parked
        while the parent answers)."""
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm)
            runner.start("boss")
            assert llm.entered.wait(BOUND)
            (host,) = runner._table.hosts.values()
            assert host.thread is not None and host.task is None
            assert host.thread is not threading.current_thread() and host.thread.daemon
            llm.gate.set()
            wait_children(runner)
            runner.close()


class TestTheChildWakesItsParentByItself:
    def test_a_parent_waiting_at_its_join_is_woken_by_the_childs_end_with_no_caller(
        self, tmp_path: Path
    ) -> None:
        """The parent is at its ``wait`` (``awaiting_notice``, idle, indexed) when the child ends:
        the child's own host thread delivers ``call_done`` and drives the parent to its end, and
        nobody called the Runner; the parent's result waits in ``take_result``. Kills: a delivery
        that needs a caller to touch the parent, a woken parent whose result is lost, a parent
        left in the index after it ended."""
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm)
            parent = runner.start("boss").handle
            assert parent is not None and llm.entered.wait(BOUND)
            joined = runner.resume(parent, message="go")  # the child is still parked
            assert (joined.status, joined.reason) == (RUNNING, Reason.AWAITING_NOTICE)
            assert runner.list_waiting()[parent]["notice"] == "call_done"
            assert sends(log, parent) == []
            llm.gate.set()
            wait_children(runner)
            assert ended(log, parent)
            woken = runner.take_result(parent)
            assert woken is not None and woken.status is Status.OK
            assert woken.outputs["worker_out"]["result"].endswith("child-done")
            assert runner.take_result(parent) is None  # once
            assert runner.list_waiting() == {}
            assert len(sends(log, parent)) == 1
            runner.close()

    async def test_the_same_from_an_event_loop(self, tmp_path: Path) -> None:
        """Kills: a delivery from a child TASK that needs a thread, or a parent leg that blocks the
        loop."""
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm)
            started = await runner.astart("boss")
            parent = started.handle
            assert parent is not None
            assert await asyncio.to_thread(llm.entered.wait, BOUND)
            joined = await runner.aresume(parent, message="go")
            assert (joined.status, joined.reason) == (RUNNING, Reason.AWAITING_NOTICE)
            llm.gate.set()
            await asyncio.to_thread(wait_children, runner)
            woken = runner.take_result(parent)
            assert woken is not None and woken.status is Status.OK
            assert ended(log, parent)
            await runner.aclose()


class TestARestartInTheMiddle:
    def test_a_child_left_open_is_resumed_and_the_join_still_works(
        self, tmp_path: Path
    ) -> None:
        """The first Runner stops (its close sets every child's token: the child stops between
        steps and stays OPEN in its log); a FRESH Runner over the same log root loads both runs,
        resumes the open child by itself and the parent joins it. Kills: a child closed by the
        stop (it could not resume), a ``load`` that indexes the child but never runs it, a join
        that depends on in-memory state."""
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm)
            parent = runner.start("boss").handle
            assert parent is not None and llm.entered.wait(BOUND)
            (child,) = _children(log, parent)
            threading.Timer(0.3, llm.gate.set).start()
            runner.close()  # joins the thread once the gate opens: the child stops, open
            assert not ended(log, child) and not ended(log, parent)

        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None))
            report = runner.load()
            assert sorted(report["loaded"]) == sorted([parent, child])
            wait_children(runner)
            assert ended(log, child)
            assert run_marks(log.read(child))[1]["status"] == "ok"  # type: ignore[index]
            final = runner.resume(parent, message="go")
            assert final.status is Status.OK
            assert final.outputs["worker_out"]["result"].endswith("child-done")
            runner.close()

    def test_an_ended_child_whose_call_done_was_never_delivered_is_delivered(
        self, tmp_path: Path
    ) -> None:
        """The child ended and the first Runner died before the notice reached its parent: the
        notice was only owed in memory. A fresh ``load`` rebuilds the debt from the logs (the
        child's ``run/end``, the parent's ``parent`` mark) and the parent joins. A second ``load``
        sends nothing again. Kills: a debt kept only in memory, a ``load`` that skips ended
        runs, a delivery that does not look at what the parent's log already holds."""
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None))
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            (child,) = _children(log, parent)
            assert ended(log, child) and sends(log, parent) == []
            runner.close()

        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None))
            assert runner.load()["loaded"] == [parent]
            (send,) = sends(log, parent)  # queued durably in the parent's log
            assert send["source"] == "run"
            runner.load()  # again: the parent's log holds it, nothing is sent twice
            assert len(sends(log, parent)) == 1
            final = runner.resume(parent, message="go")
            assert final.status is Status.OK
            assert final.outputs["worker_out"]["result"].endswith("child-done")
            assert len(sends(log, parent)) == 1
            runner.close()


def _prepare_the_debt(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """A log root whose parent waits at ``join`` and whose child ended, with ``call_done`` NOT sent
    (the flush is switched off while it is built): the state the delivery sweep starts from."""

    async def idle(self: ChildHost, owner: str | None = None) -> None:
        return None

    with monkeypatch.context() as patch:
        patch.setattr(ChildHost, "flush_owed", idle)
        with EventLog(root) as log:
            runner, _ = _boot(log, Gated(block=None))
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            (child,) = _children(log, parent)
            joined = runner.resume(parent, message="go")
            assert (joined.status, joined.reason) == (RUNNING, Reason.AWAITING_NOTICE)
            assert ended(log, child) and sends(log, parent) == []
            runner.close()
    return parent, child


def _deliver(root: Path, parent: str) -> None:
    """The phase that dies: a fresh Runner loads the log, which delivers the owed ``call_done``,
    and the woken parent runs to its end."""
    with EventLog(root) as log:
        runner, _ = _boot(log, Gated(block=None))
        runner.load()
        runner.close()


def _recover(root: Path, parent: str) -> None:
    """What a fresh Runner does after the death: load, and drive a parent that is open and idle."""
    with EventLog(root) as log:
        runner, _ = _boot(log, Gated(block=None))
        runner.load()
        if not ended(log, parent) and parent in runner.list_waiting():
            runner.resume(parent)
        runner.close()


class TestEveryDeathOffsetOfTheDelivery:
    @pytest.mark.parametrize("torn", [False, True], ids=["whole", "torn"])
    def test_a_death_at_any_event_of_the_delivery_never_loses_or_doubles_the_notice(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, torn: bool
    ) -> None:
        """A fresh Runner delivers the owed ``call_done`` (the send, the take-back, the settle of
        the wait, its deliver, the parent's last turns and its ``run/end``) and the process dies
        after every event of that phase. Whatever it left, a second fresh Runner ends the parent
        ``ok`` with the notice applied ONCE: one deliver names a ``call_done`` send, at most one
        send stays undelivered (at least once), the child's log is untouched. Kills: a send written
        after its parent moved on, a debt dropped before its send was durable, a delivery that is
        sent again when the parent's log holds it, a second application of the notice."""
        base = tmp_path / "base"
        parent, child = _prepare_the_debt(base, monkeypatch)
        child_bytes = (base / "logs" / f"{child}.jsonl").read_bytes()

        golden = tmp_path / "golden"
        shutil.copytree(base, golden)
        counting = _Crash(None)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("fsm_llm.runtime.stores.jsonl._write", counting)
            _deliver(golden, parent)
        with EventLog(golden) as log:
            assert ended(
                log, parent
            )  # non-vacuity: the phase runs the parent to its end
            order = [e["type"] for e in log.read(parent)]
        assert counting.writes >= 8
        for kind in ("notice/send", "notice/deliver", "run/end"):
            assert kind in order

        outcomes = []
        for k in range(counting.writes):
            work = tmp_path / f"k{k}"
            shutil.copytree(base, work)
            crash = _Crash(k, torn)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr("fsm_llm.runtime.stores.jsonl._write", crash)
                with pytest.raises(_Dead):
                    _deliver(work, parent)
            assert crash.dead
            _recover(work, parent)
            where = f"death at event {k + 1} (torn={torn})"
            with EventLog(work) as log:
                assert ended(log, parent), where
                end = run_marks(log.read(parent))[1]
                assert end is not None and end["status"] == "ok", where
                taken = sends(log, parent)
                delivers = [
                    e for e in log.read(parent) if e["type"] == "notice/deliver"
                ]
                named = {d["send_seq"] for d in delivers} & {s["seq"] for s in taken}
                assert 1 <= len(taken) <= 2, where  # at least once, never lost
                assert len(named) <= 1, where  # the wait takes ONE notice, once
            assert (work / "logs" / f"{child}.jsonl").read_bytes() == child_bytes, where
            outcomes.append(len(named))
        # non-vacuity: a death between the wait's final record and its deliver leaves the notice
        # undelivered (it comes back on a resume: at least once); every other offset delivers it
        assert 0 in outcomes and 1 in outcomes


class TestTheParentCancelsTheChild:
    def test_cancelling_the_tree_token_stops_the_child_between_steps_and_leaves_it_open(
        self, tmp_path: Path
    ) -> None:
        """The child's token is linked to its spawner's: a set parent token stops the child at its
        next step (``aborted/cancelled``), its run stays OPEN in the log (resumable), and no
        ``call_done`` is owed for a run that did not end. Kills: a child with a token of its own
        that nothing cancels, a stop that closes the run."""
        token = CancelToken()
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm, cancel=token)
            parent = runner.start("boss").handle
            assert parent is not None and llm.entered.wait(BOUND)
            (child,) = _children(log, parent)
            token.cancel()
            llm.gate.set()
            wait_children(runner)
            stopped = runner.take_result(child)
            assert stopped is not None
            assert (stopped.status, stopped.reason) == (
                Status.ABORTED,
                Reason.CANCELLED,
            )
            assert not ended(log, child)
            assert sends(log, parent) == []
            runner.close()

    def test_a_child_token_is_linked_to_the_spawner_and_not_the_other_way(
        self, tmp_path: Path
    ) -> None:
        """Kills: a cancel of one child that reaches its parent or its siblings."""
        token = CancelToken()
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm, cancel=token)
            parent = runner.start("boss").handle
            assert parent is not None and llm.entered.wait(BOUND)
            (host,) = runner._table.hosts.values()
            assert host.token is not token and not host.token.cancelled
            host.token.cancel()
            assert host.token.cancelled and not token.cancelled
            llm.gate.set()
            wait_children(runner)
            runner.close()


class TestTheLedgerAndTheDepth:
    def test_a_frame_push_of_a_runner_held_run_is_charged_too(
        self, tmp_path: Path
    ) -> None:
        """The API of a Runner's leg sees only a view of its context; the run ledger rides it.
        Kills: a view that drops the ledger (the push would not be counted or refused)."""
        state = kc._state(
            "launch",
            call={"target": "worker", "on_failure": "failed"},
            transitions=[
                kc._go(
                    "done",
                    priority=1,
                    conditions=kc._when("call_result", {"==": [CALL_STATUS, "ok"]}),
                ),
                kc._go(
                    "failed",
                    priority=2,
                    conditions=kc._when(
                        "call_result", {"in": [CALL_STATUS, ["failed", "aborted"]]}
                    ),
                ),
            ],
        )
        fsm = kc._fsm(
            "Frame",
            "start",
            kc._state("start", transitions=[kc._go("launch")]),
            state,
            kc._state("done", response_instructions="Bye."),
            kc._state(
                "failed", response_instructions="Sorry.", result={"status": "failed"}
            ),
        )
        budget = RunBudget(max_runs=1)
        with EventLog(tmp_path) as log:
            runner, _ = _boot(
                log, Gated(block=None), worker(), envelope("frame", fsm), budget=budget
            )
            first = runner.start("frame")
            assert first.status is Status.OK and budget.runs_started == 1
            second = runner.start("frame")
            assert (second.status, second.reason) == (
                Status.FAILED,
                Reason.BUDGET_SPENT,
            )
            assert budget.runs_started == 1
            runner.close()

    def test_a_run_over_max_runs_ends_failed_budget_spent_and_takes_on_failure(
        self, tmp_path: Path
    ) -> None:
        """One child fits under ``max_runs=1``; the second parent's spawn is refused, charges
        nothing more, and its ``failed`` state ends the run with the reason of the call. Kills: a
        ledger that is never charged, one that is charged by a refused spawn, a refusal that is
        not a value."""
        budget = RunBudget(max_runs=1)
        llm = Gated(block=None)
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm, budget=budget)
            first = runner.start("boss")
            second = runner.start("boss")
            assert (first.status, first.reason) == (RUNNING, USER)
            assert (second.status, second.reason) == (
                Status.FAILED,
                Reason.BUDGET_SPENT,
            )
            assert budget.runs_started == 1
            wait_children(runner)
            assert len(log.conversation_ids()) == 3  # two parents and ONE child
            runner.close()

    def test_a_run_at_the_depth_cap_refuses_a_spawn(self, tmp_path: Path) -> None:
        """Kills: a spawn with no depth bound (a graph that spawns itself would never end)."""
        from fsm_llm.constants import DEFAULT_MAX_STACK_DEPTH

        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None), depth=DEFAULT_MAX_STACK_DEPTH)
            result = runner.start("boss")
            assert (result.status, result.reason) == (
                Status.FAILED,
                Reason.DEPTH_REFUSED,
            )
            assert len(log.conversation_ids()) == 1  # the parent alone: no child run
            runner.close()

    def test_a_runner_at_max_live_refuses_the_spawn(self, tmp_path: Path) -> None:
        """The child counts as a live run: a Runner that holds only the parent refuses it.
        Kills: a child outside the cap."""
        with EventLog(tmp_path) as log:
            reg = registry(worker(), boss())
            ctx = RunContext(
                llm_interface=Gated(block=None), event_log=log, registry=reg
            )
            runner = Runner(reg, context=ctx, max_live=1)
            result = runner.start("boss")
            assert (result.status, result.reason) == (Status.FAILED, Reason.PUSH_FAILED)
            runner.close()

    def test_a_named_spawn_refused_at_max_live_gives_its_name_back_outside_the_lock(
        self, tmp_path: Path
    ) -> None:
        """The roster key is read under the lock of the tree roots, and the pruning of the roots
        takes that lock first and the Runner's lock second: a refusal that reads the key while it
        holds the Runner's lock deadlocks with a pruning on another thread. Kills: the refusal at
        ``max_live`` undone inside the Runner's lock hold."""
        fsm = kc._fsm(
            "Idle",
            "chat",
            chat_state(),
            join_state(),
            kc._state("done", response_instructions="Bye."),
            kc._state(
                "failed", response_instructions="Sorry.", result={"status": "failed"}
            ),
            handler_only_keys=["child"],
        )
        with EventLog(tmp_path) as log:
            reg = registry(worker(), envelope("idle", fsm))
            ctx = RunContext(
                llm_interface=Gated(block=None),
                event_log=log,
                registry=reg,
                memory=WorkingMemory(),
            )
            runner = Runner(reg, context=ctx, max_live=1)
            parent = runner.start("idle").handle
            held: list[bool] = []
            real = runner._tree.member_key

            def watched(run: str, member: str) -> str:
                held.append(runner._table.lock.locked())
                return real(run, member)

            runner._tree.member_key = watched
            refused = run_sync(
                runner.aspawn(parent, "worker", {}, handle="spawned-1", member="scout")
            )
            assert refused is Reason.PUSH_FAILED
            assert held == [False, False]  # the reservation and its undoing
            runner.close()

    def test_a_graph_that_spawns_itself_is_bounded_by_the_depth(
        self, tmp_path: Path
    ) -> None:
        """A recursive spawn ends: each level is one deeper, and the one at the cap fails. Kills:
        a depth that is not carried to the child's context."""
        fsm = kc._fsm(
            "Rec",
            "spawn",
            kc._state(
                "spawn",
                call={"target": "rec", "on_failure": "stop", "spawn": True},
                transitions=[
                    kc._go(
                        "stop",
                        priority=1,
                        conditions=kc._when("call_result", {"==": [CALL_STATUS, "ok"]}),
                    ),
                    kc._go(
                        "stop",
                        priority=2,
                        conditions=kc._when(
                            "call_result", {"in": [CALL_STATUS, ["failed", "aborted"]]}
                        ),
                    ),
                ],
            ),
            # not terminal: a run that ENDS cancels the child it did not join
            kc._state(
                "stop",
                response_instructions="Stop.",
                transitions=[
                    kc._go(
                        "over",
                        conditions=kc._when("bye", {"==": [{"var": "bye"}, True]}),
                    )
                ],
            ),
            kc._state("over"),
        )
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None), envelope("rec", fsm))
            runner.start("rec")
            wait_children(runner)
            depths = []
            for handle in log.conversation_ids():
                start = run_marks(log.read(handle))[0]
                depths.append((start or {}).get("depth", 0))
            from fsm_llm.constants import DEFAULT_MAX_STACK_DEPTH

            assert max(depths) == DEFAULT_MAX_STACK_DEPTH
            assert sorted(depths) == list(range(DEFAULT_MAX_STACK_DEPTH + 1))
            runner.close()


class TestASpawnStateEnteredAgain:
    def test_each_entry_of_the_state_spawns_one_child_of_its_own(
        self, tmp_path: Path
    ) -> None:
        """``launch`` is entered twice (a loop bounded by its visit count): the second entry blanks
        the first final record, so it mints a NEW handle and starts a second child; the handle key
        then holds the second one. Kills: a marker or a final record of visit 1 that answers for
        visit 2 (one child for two entries, or a second entry that never moves on)."""
        launch = launch_state()
        ok = {"==": [CALL_STATUS, "ok"]}
        launch["transitions"] = [
            kc._go(
                "again",
                priority=1,
                conditions=kc._when(
                    "call_result", {"and": [ok, {"<": [{"var": "visits.launch"}, 2]}]}
                ),
            ),
            kc._go("chat", priority=2, conditions=kc._when("call_result", ok)),
            kc._go(
                "failed",
                priority=3,
                conditions=kc._when(
                    "call_result", {"in": [CALL_STATUS, ["failed", "aborted"]]}
                ),
            ),
        ]
        fsm = kc._fsm(
            "Twice",
            "launch",
            launch,
            kc._state("again", transitions=[kc._go("launch")]),
            chat_state(),
            join_state(),
            kc._state("done", response_instructions="Bye."),
            kc._state(
                "failed", response_instructions="Sorry.", result={"status": "failed"}
            ),
            handler_only_keys=["child"],
        )
        document = envelope("boss", fsm, outputs=("worker_out", "child"))
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None), worker(), document)
            started = runner.start("boss")
            assert (started.status, started.reason) == (RUNNING, USER)
            parent = started.handle
            assert parent is not None
            wait_children(runner)
            children = _children(log, parent)
            assert len(children) == 2 and len(set(children)) == 2
            assert all(ended(log, child) for child in children)
            final = runner.resume(parent, message="go")
            assert final.status is Status.OK
            # the wait joined the child of the SECOND entry, the one the handle key names
            (send,) = [
                s
                for s in sends(log, parent)
                if s["seq"]
                in {
                    e["send_seq"]
                    for e in log.read(parent)
                    if e["type"] == "notice/deliver"
                }
            ]
            assert (
                log.get_json(send["payload_ref"])["correlation"]
                == final.outputs["child"]
            )
            assert final.outputs["child"] in children
            runner.close()


class TestTheInboxAndTheRoster:
    def test_the_inbox_is_preloaded_before_the_childs_first_step(
        self, tmp_path: Path
    ) -> None:
        """The child waits for ``go``; the spawner's ``inbox`` already queued it as a notice of
        source ``user`` after ``run/start`` and before any step, so the child ends by itself and its
        payload field is the output. Kills: an inbox that is never queued, one queued after the
        first step (the child would wait for ever), one with the source ``run`` (it would be
        labelled untrusted data), a payload that is changed."""
        fsm = boss(inbox=[{"notice": "go", "payload": {"v": 7}}])
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None), worker(hold=True), fsm)
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            (child,) = _children(log, parent)
            events = [e["type"] for e in log.read(child)]
            assert events.index("run/start") < events.index("notice/send")
            (send,) = sends(log, child, "go")
            assert send["source"] == "user"
            assert log.get_json(send["payload_ref"])["payload"] == {"v": 7}
            assert ended(log, child)
            final = runner.resume(parent, message="go")
            assert final.status is Status.OK
            assert final.outputs == {"worker_out": {"result": 7}}  # no string: no label
            runner.close()

    def test_a_member_name_writes_the_roster_and_is_used_once_per_tree(
        self, tmp_path: Path
    ) -> None:
        """``as`` writes the handle into the hidden ``metadata`` buffer of the host's memory under
        ``<root>/<member>``; a second spawn under the same name IN THAT TREE is refused and leaves
        the first entry alone, and another tree of the same Runner takes the name too. Kills: a
        roster that is never written or is visible to ``get_all_data``, a duplicate name that
        replaces the first, a refused spawn that deletes the entry of the first, a name reserved
        once for the whole Runner."""
        memory = WorkingMemory()
        fsm = boss(**{"as": "scout"})
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None), worker(), fsm, memory=memory)
            first = runner.start("boss")
            assert first.handle is not None
            (child,) = _children(log, first.handle)
            key = f"{first.handle}/scout"
            assert memory.get("metadata", key) == child
            assert key not in memory.get_all_data()  # metadata never reaches a prompt
            asked = runner.aspawn(
                first.handle,
                "worker",
                {},
                handle="11111111-1111-4111-8111-111111111111",
                member="scout",
            )
            assert run_sync(asked) is Reason.PUSH_FAILED
            assert memory.get("metadata", key) == child
            assert _children(log, first.handle) == [child]
            second = runner.start("boss")
            assert (second.status, second.reason) == (RUNNING, USER)
            assert second.handle is not None
            (other,) = _children(log, second.handle)
            assert memory.get_buffer("metadata") == {
                key: child,
                f"{second.handle}/scout": other,
            }
            wait_children(runner)
            runner.close()

    def test_without_a_memory_the_member_is_only_in_the_record(
        self, tmp_path: Path
    ) -> None:
        """Kills: a spawn that needs a memory it was not given."""
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None), worker(), boss(**{"as": "scout"}))
            assert runner.start("boss").status is RUNNING
            wait_children(runner)
            runner.close()


class TestAChildThatCannotStart:
    def test_a_child_that_does_not_start_in_time_is_cancelled_and_the_spawn_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The child's greeting parks (a provider that hangs): the spawner waits for ``run/start``
        only ``MAX_SPAWN_START_SECONDS``, then the call ends ``failed/push_failed``, the member
        name is given back and the child's token is set, so it stops at its first step. Kills: a
        spawner that waits for ever, a roster entry that outlives the refused spawn, a child left
        running that nobody cancelled."""
        monkeypatch.setattr(
            "fsm_llm.engine.executables.runner_sites.MAX_SPAWN_START_SECONDS", 0.3
        )
        memory = WorkingMemory()
        llm = Gated(block="w1")
        with EventLog(tmp_path) as log:
            runner, _ = _boot(
                log, llm, worker(), boss(**{"as": "scout"}), memory=memory
            )
            result = runner.start("boss")
            assert (result.status, result.reason) == (Status.FAILED, Reason.PUSH_FAILED)
            assert memory.get_buffer("metadata") == {}  # the name is free again
            (host,) = runner._table.hosts.values()
            assert host.token.cancelled
            llm.gate.set()  # the greeting comes back; the child stops at its first step
            wait_children(runner)
            runner.close()

    def test_a_child_whose_start_fails_returns_the_reason_it_failed_with(
        self, tmp_path: Path
    ) -> None:
        """A greeting that raises (the provider is down) ends the child before its ``run/start``:
        the spawn is refused with the host's reason, nothing is owed and the parent takes its
        failure edge. Kills: a spawner that waits for the start of a child that never started."""
        from fsm_llm.core.definitions import LLMResponseError

        class Down(Gated):
            def generate_response(self, request: Any) -> Any:
                if state_in_prompt(request.system_prompt) == "w1":
                    raise LLMResponseError("down")
                return super().generate_response(request)

        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Down(block=None))
            result = runner.start("boss")
            assert result.status is Status.FAILED
            wait_children(runner)
            assert runner._table.owed == {}
            runner.close()


class TestClose:
    def test_close_cancels_and_joins_the_children_and_leaves_them_open(
        self, tmp_path: Path
    ) -> None:
        """Kills: a close that returns while a child thread still runs (it would write into a
        closed log), one that ends the child's run in the log."""
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm)
            parent = runner.start("boss").handle
            assert parent is not None and llm.entered.wait(BOUND)
            (child,) = _children(log, parent)
            (host,) = runner._table.hosts.values()
            assert host.thread is not None
            threading.Timer(0.2, llm.gate.set).start()
            runner.close()
            assert not host.thread.is_alive() and host.done.is_set()
            assert runner._table.hosts == {} and not ended(log, child)

    def test_close_never_waits_for_ever_on_a_stuck_child(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A child parked for ever is left after ``LANE_WAIT_SECONDS`` (a daemon thread) and close
        returns. Kills: an unbounded join."""
        monkeypatch.setattr(
            "fsm_llm.engine.executables.runner_children.LANE_WAIT_SECONDS", 0.3
        )
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm)
            runner.start("boss")
            assert llm.entered.wait(BOUND)
            (host,) = runner._table.hosts.values()
            runner.close()  # returns although the child is parked
            assert host.thread is not None and host.thread.is_alive()
            llm.gate.set()  # let it go before the log closes
            assert host.done.wait(BOUND)

    async def test_aclose_awaits_a_child_task(self, tmp_path: Path) -> None:
        """Kills: an ``aclose`` that returns with a child task pending."""
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm)
            await runner.astart("boss")
            assert await asyncio.to_thread(llm.entered.wait, BOUND)
            (host,) = runner._table.hosts.values()
            assert host.task is not None
            threading.Timer(0.2, llm.gate.set).start()
            await runner.aclose()
            assert host.task.done() and host.done.is_set()

    def test_a_closed_runner_refuses_a_spawn(self, tmp_path: Path) -> None:
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None))
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            runner.close()
            from fsm_llm.core.definitions.executable import ExecutableError

            with pytest.raises(ExecutableError):
                run_sync(
                    runner.aspawn(
                        parent,
                        "worker",
                        {},
                        handle="22222222-2222-4222-8222-222222222222",
                    )
                )


class _Flaky(Runner):
    """Starts the child for real, then dies *booms* times before telling the engine."""

    booms = 1

    async def aspawn(self, *args: Any, **kwargs: Any) -> Reason | None:
        reason = await super().aspawn(*args, **kwargs)
        if self.booms:
            self.booms -= 1
            raise RuntimeError("the host died after the child started")
        return reason


class TestAtMostOnce:
    def test_a_spawn_that_died_after_the_child_started_does_not_start_a_second(
        self, tmp_path: Path
    ) -> None:
        """The first settle dies after the runner accepted the child (the END settle is guarded and
        only logs it); the next entry asks again with the SAME handle and the runner accepts the
        child its log already holds. Kills: a second child for one entry of the state, a handle that
        changes between asks, a parent that never learns the handle."""
        llm = Gated(block=None)
        with EventLog(tmp_path) as log:
            reg = registry(worker(), boss())
            ctx = RunContext(llm_interface=llm, event_log=log, registry=reg)
            runner = _Flaky(reg, context=ctx)
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            assert len(_children(log, parent)) == 1
            assert len(log.conversation_ids()) == 2
            final = runner.resume(parent, message="go")
            assert final.status is Status.OK
            runner.close()

    def test_a_spawn_the_engine_never_heard_of_is_accepted_after_a_restart(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The process dies right after the runner accepted the child: the parent's record holds
        its handle marker and nothing after it landed (every later write is dropped). A FRESH
        Runner loads the log, resumes the open child (it ends), the parent's next entry asks for
        the same handle, the runner accepts the child its log holds and the run joins it. Kills: a
        restart that starts a second child for the same entry, a marker lost across a restart, a
        parent that waits for a child no record names."""
        from fsm_llm.runtime.stores import jsonl

        class Dies(_Flaky):
            async def aspawn(self, *args: Any, **kwargs: Any) -> Reason | None:
                await Runner.aspawn(self, *args, **kwargs)
                monkeypatch.setattr(jsonl, "_write", _Crash(0))  # the next write dies
                raise _Dead  # ... and so does this call: the process is gone

        with EventLog(tmp_path) as log:
            reg = registry(worker(), boss())
            ctx = RunContext(
                llm_interface=Gated(block=None), event_log=log, registry=reg
            )
            runner = Dies(reg, context=ctx)
            with pytest.raises(_Dead):
                runner.start("boss")
            wait_children(runner)  # the ghost of the child ends, its writes dropped
            runner.close()
            monkeypatch.undo()
            parent = next(h for h in log.conversation_ids() if not _is_a_child(log, h))
            (child,) = _children(log, parent)
            assert not ended(log, parent) and not ended(log, child)

        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None))
            assert sorted(runner.load()["loaded"]) == sorted([parent, child])
            wait_children(runner)  # the open child resumes by itself and ends
            assert ended(log, child)
            leg = runner.resume(parent)  # the entry that settles: the child is accepted
            assert (leg.status, leg.reason) == (RUNNING, USER)
            assert _children(log, parent) == [child]  # no second child
            final = runner.resume(parent, message="go")
            assert final.status is Status.OK
            assert final.outputs["worker_out"]["result"].endswith("child-done")
            assert len(sends(log, parent)) == 1
            runner.close()

    def test_a_handle_that_belongs_to_another_run_is_never_adopted(
        self, tmp_path: Path
    ) -> None:
        """A forged ``handle`` in a record can only name a run the log holds: one that is NOT a
        child of this parent and target is refused ``run_lost``, so a parent cannot take another
        run's end as its own. Kills: an accept that checks only that the log exists."""
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None))
            first = runner.start("boss").handle
            second = runner.start("boss").handle
            assert first is not None and second is not None
            wait_children(runner)
            (theirs,) = _children(log, first)
            reason = run_sync(runner.aspawn(second, "worker", {}, handle=theirs))
            assert reason is Reason.RUN_LOST
            assert len(_children(log, second)) == 1  # its own, unchanged
            runner.close()

    def test_a_parent_that_is_no_open_run_of_the_log_starts_nothing(
        self, tmp_path: Path
    ) -> None:
        """Kills: a spawn for a run the Runner's log does not hold (a bare API with a runner in its
        context): nothing starts and the call fails as a value."""
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None))
            reason = run_sync(
                runner.aspawn(
                    "not-a-run",
                    "worker",
                    {},
                    handle="33333333-3333-4333-8333-333333333333",
                )
            )
            assert reason is Reason.PUSH_FAILED and log.conversation_ids() == []
            runner.close()

    def test_a_target_that_cannot_be_hosted_starts_nothing(
        self, tmp_path: Path
    ) -> None:
        """An unknown id, a code-backed executable (only a graph is a run a log can continue) and
        an input the child's contract does not declare each refuse with their own reason, and no
        run appears in the log. Kills: a code-backed child that is executed, a half-started child
        for an input the contract refuses."""
        probe = _Probe()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None))
            runner._registry.register(probe)
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            before = sorted(log.conversation_ids())
            ask = {"handle": "44444444-4444-4444-8444-444444444444"}
            asked = [
                run_sync(runner.aspawn(parent, target, inputs, **ask))
                for target, inputs in (
                    ("nowhere", {}),
                    ("probe", {"task": "t"}),
                    ("worker", {"zzz": 1}),
                )
            ]
            assert asked == [
                Reason.UNKNOWN_TARGET,
                Reason.PUSH_FAILED,
                Reason.INPUTS_MISSING,
            ]
            assert probe.calls == []
            assert sorted(log.conversation_ids()) == before
            runner.close()


class TestRunNoticesNeverAnswerAnApprovalOrTheUser:
    def test_call_done_waits_for_a_pending_approval_and_never_answers_it(
        self, tmp_path: Path
    ) -> None:
        """The parent spawns, then asks a flagged tool whose approver answers PENDING: it waits for
        its approver. The child ends meanwhile; its ``call_done`` is owed, NOT queued (D-016: a
        run's notice never answers an approval), the tool does not run; once the approver says yes
        the tool runs, the parent reaches its wait and the notice is delivered. Kills: a
        ``call_done`` that reaches a conversation that waits for an approval, a delivery that
        grants it."""
        from tests.test_fsm_llm import test_one_graph_hitl as h
        from tests.test_fsm_llm.test_approval_suspension import PENDING, _Answers

        mail = kc._state(
            "mail",
            call={
                "target": "mail",
                "inputs": {"topic": "why"},
                "on_failure": "failed",
                "result_key": "mail_result",
            },
            transitions=[
                kc._go(
                    "join",
                    priority=1,
                    conditions=kc._when(
                        "mail_result", {"==": [{"var": "mail_result.status"}, "ok"]}
                    ),
                ),
                kc._go(
                    "failed",
                    priority=2,
                    conditions=kc._when(
                        "mail_result",
                        {"in": [{"var": "mail_result.status"}, ["failed", "aborted"]]},
                    ),
                ),
            ],
        )
        launch = launch_state()
        launch["transitions"][0]["target_state"] = "mail"
        fsm = kc._fsm(
            "Mailer",
            "launch",
            launch,
            mail,
            join_state(),
            kc._state("done", response_instructions="Bye."),
            kc._state("failed", response_instructions="Sorry."),
            handler_only_keys=["child"],
        )
        answers = _Answers(PENDING)
        h.CALLS.clear()
        tools = h._tools()
        document = envelope("mailer", fsm, outputs=("worker_out",))
        document["requires"] = {"tools": "some"}
        scratch = registry(document)
        mailer = scratch.get("mailer")
        assert isinstance(mailer, GraphExecutable)
        reg = registry(worker())
        reg.register(GraphExecutable(mailer.envelope, approver=answers.approver.hitl))
        llm = Gated()
        with EventLog(tmp_path) as log:
            ctx = RunContext(
                llm_interface=llm, event_log=log, registry=reg, tools=tools
            )
            runner = Runner(reg, context=ctx)
            started = runner.start("mailer")
            assert (started.status, started.reason) == (
                RUNNING,
                Reason.AWAITING_APPROVAL,
            )
            parent = started.handle
            assert parent is not None and llm.entered.wait(BOUND)
            llm.gate.set()
            wait_children(runner)
            (child,) = _children(log, parent)
            assert ended(log, child)
            assert (
                sends(log, parent) == [] and h.CALLS == []
            )  # owed, not queued; nothing ran
            answers.answer = True
            final = runner.resume(parent)
            assert h.CALLS == [("mail", "why")]  # the approver's yes ran it, once
            assert final.status is Status.OK
            assert final.outputs["worker_out"]["result"].startswith(RUN_UNTRUSTED_LABEL)
            assert len(sends(log, parent)) == 1
            runner.close()

    def test_the_payload_a_parent_reads_is_labelled_text_another_run_wrote(
        self, tmp_path: Path
    ) -> None:
        """Every string of the child's outputs reaches the parent under ``RUN_UNTRUSTED_LABEL``, as
        any run notice does; the engine's own facts (``status``, ``reason``, ``handle``) stay as
        the engine wrote them, so a gate reads them with ``==``. Kills: a ``call_done`` delivered
        as a user notice, a labelled ``status``."""
        with EventLog(tmp_path) as log:
            fsm = boss()
            fsm["body"]["fsm"]["states"]["join"]["wait"]["returns"] = {
                "worker_out": "value.outputs",
                "child_status": "value.status",
            }
            fsm["contract"]["outputs"] = ["worker_out", "child_status"]
            runner, _ = _boot(log, Gated(block=None), worker(), fsm)
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            final = runner.resume(parent, message="go")
            assert final.outputs["child_status"] == "ok"
            assert final.outputs["worker_out"]["result"].startswith(RUN_UNTRUSTED_LABEL)
            runner.close()


def _asking_worker() -> dict[str, Any]:
    """A child that speaks, then waits for a message holding ``go``."""
    fsm = kc._fsm(
        "Asking",
        "w1",
        kc._state("w1", response_instructions="W1.", transitions=[kc._go("chat")]),
        kc._state(
            "chat",
            extraction_instructions="Extract go.",
            required_context_keys=["go"],
            response_instructions="Say go.",
            transitions=[
                kc._go(
                    "fin",
                    conditions=kc._when(
                        "go", {"==": [{"var": "go"}, True]}, "the user said go"
                    ),
                )
            ],
        ),
        kc._state("fin", set={"result": "child-done"}, response_instructions="Done."),
    )
    return envelope("worker", fsm, outputs=("result",))


class TestAChildThatWaitsForItsUser:
    def test_load_gives_it_no_leg_and_makes_no_model_call(self, tmp_path: Path) -> None:
        """A child stopped by the dwell rule waits on no record, so it looked like a child that
        was killed mid-run and was stepped at every ``load``. Kills: a ``load`` that resumes
        every open child with no reason; then a message still ends it."""
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None), _asking_worker(), boss())
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            (child,) = _children(log, parent)
            assert not ended(log, child)
            runner.close()

        for _ in range(2):
            llm = Gated(block=None)
            with EventLog(tmp_path) as log:
                runner, _ = _boot(log, llm, _asking_worker(), boss())
                assert sorted(runner.load()["loaded"]) == sorted([parent, child])
                wait_children(runner)
                assert llm.call_history == []
                assert runner.list_waiting()[child]["reason"] is USER
                runner.close()

        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None), _asking_worker(), boss())
            runner.load()
            done = runner.resume(child, message="go")
            assert (done.status, done.outputs) == (Status.OK, {"result": "child-done"})
            runner.close()


class TestAChildThatStartsTooLate:
    def test_it_is_ended_owes_nothing_and_no_load_resumes_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The child's greeting hangs past the start bound, so the parent is told
        ``push_failed``; then the greeting returns and the child logs its ``run/start``. Kills: a
        late child left open (a later ``load`` ran it behind the parent's back), one that owes
        its spawner a ``call_done`` for a spawn that failed."""
        monkeypatch.setattr(
            "fsm_llm.engine.executables.runner_sites.MAX_SPAWN_START_SECONDS", 0.3
        )
        launch = launch_state(on_failure="chat")  # a refused parent stays open
        launch["transitions"][1]["target_state"] = "chat"
        fsm = kc._fsm(
            "Patient",
            "launch",
            launch,
            chat_state(),
            join_state(),
            kc._state("done", response_instructions="Bye."),
            kc._state("failed", response_instructions="Sorry."),
            handler_only_keys=["child"],
        )
        document = envelope("boss", fsm)
        llm = Gated(block="w1")
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm, worker(), document)
            started = runner.start("boss")
            parent = started.handle
            assert (started.status, started.reason) == (RUNNING, USER)
            assert parent is not None and llm.entered.wait(BOUND)
            llm.gate.set()  # the greeting comes back after the refusal
            wait_children(runner)
            (child,) = _children(log, parent)
            assert ended(log, child)
            end = run_marks(log.read(child))[1]
            assert end is not None and end["status"] == "failed"
            assert runner._table.owed == {}
            runner.close()

        llm = Gated(block=None)
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm, worker(), document)
            assert runner.load()["loaded"] == [parent]
            wait_children(runner)
            assert llm.call_history == []
            assert sends(log, parent) == []
            runner.close()


class TestAParentThatEndsWithoutJoining:
    def test_its_running_child_is_cancelled_and_no_load_resumes_it(
        self, tmp_path: Path
    ) -> None:
        """The parent spawns and ends in its first leg while the child is parked. Kills: a child
        that runs on for a run nobody will ever join, a ``load`` that starts it again."""
        launch = launch_state()
        launch["transitions"][0]["target_state"] = "done"
        fsm = kc._fsm(
            "Careless",
            "launch",
            launch,
            kc._state("done", response_instructions="Bye."),
            kc._state("failed", response_instructions="Sorry."),
            handler_only_keys=["child"],
        )
        document = envelope("boss", fsm)
        llm = Gated()
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm, worker(), document)
            finished = runner.start("boss")
            assert finished.status is Status.OK and finished.handle is not None
            parent = finished.handle
            assert ended(log, parent) and llm.entered.wait(BOUND)
            (child,) = _children(log, parent)
            (host,) = runner._table.hosts.values()
            assert host.token.cancelled
            llm.gate.set()
            wait_children(runner)
            stopped = runner.take_result(child)
            assert stopped is not None
            assert (stopped.status, stopped.reason) == (
                Status.ABORTED,
                Reason.CANCELLED,
            )
            end = run_marks(log.read(child))[1]
            assert end is not None
            assert (end["status"], end["reason"]) == ("aborted", "cancelled")
            assert runner.list_waiting() == {}
            runner.close()

        llm = Gated(block=None)
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, llm, worker(), document)
            assert runner.load()["loaded"] == []
            wait_children(runner)
            assert llm.call_history == []
            runner.close()
