"""Spawned runs under the ``Runner``: ``call.spawn``, ``inbox``, ``as``
and the notice ``call_done``.
"""

from __future__ import annotations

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
from fsm_llm.runtime.stores import jsonl
from fsm_llm.testing.doubles import state_in_prompt
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.event_log_support import _Dead
from tests.test_fsm_llm.spawn_support import (
    BOUND,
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
    wait_children,
    worker,
)
from tests.test_fsm_llm.test_event_log_crash import _Crash

RUNNING, USER = Status.RUNNING, Reason.NEEDS_USER_INPUT


def _children(log: EventLog, parent: str) -> list[str]:
    """The handles of the runs whose ``run/start`` names *parent* (read from the logs)."""
    found = []
    for handle in log.conversation_ids():
        start, _ = run_marks(log.read(handle))
        if start is not None and start.get("parent") == parent:
            found.append(handle)
    return found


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


def _deliver(root: Path) -> None:
    """The phase that dies: a fresh Runner loads the log, sends the owed ``call_done`` and runs
    the woken parent to its end."""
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


@pytest.mark.parametrize("torn", [False, True], ids=["whole", "torn"])
def test_a_death_at_any_event_never_loses_or_doubles_the_end_of_a_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, torn: bool
) -> None:
    async def owes(self: ChildHost, owner: str | None = None) -> None:
        return None

    base = tmp_path / "base"
    with monkeypatch.context() as patch, EventLog(base) as log:
        patch.setattr(ChildHost, "flush_owed", owes)
        runner, _ = _boot(log, Gated(block=None))
        parent = runner.start("boss").handle
        assert parent is not None
        wait_children(runner)
        joined = runner.resume(parent, message="go")
        assert (joined.status, joined.reason) == (RUNNING, Reason.AWAITING_NOTICE)
        assert sends(log, parent) == []
        runner.close()

    golden = tmp_path / "golden"
    shutil.copytree(base, golden)
    counting = _Crash(None)
    with monkeypatch.context() as patch:
        patch.setattr(jsonl, "_write", counting)
        _deliver(golden)
    with EventLog(golden) as log:
        types = [e["type"] for e in log.read(parent)]
    assert {"notice/send", "notice/deliver", "run/end"} <= set(types)

    delivered = set()
    for k in range(counting.writes):
        work = tmp_path / f"k{k}"
        shutil.copytree(base, work)
        with monkeypatch.context() as patch:
            patch.setattr(jsonl, "_write", _Crash(k, torn))
            with pytest.raises(_Dead):
                _deliver(work)
        _recover(work, parent)
        where = f"death at event {k + 1}"
        with EventLog(work) as log:
            end = run_marks(log.read(parent))[1]
            assert end is not None and end["status"] == "ok", where
            sent = {s["seq"] for s in sends(log, parent)}
            took = [
                e["send_seq"] for e in log.read(parent) if e["type"] == "notice/deliver"
            ]
        assert len(sent) == 1, where  # never lost, never sent again
        assert len(sent.intersection(took)) <= 1, where  # the wait takes one, once
        delivered.add(len(sent.intersection(took)))
    # a death between the final record of the wait and its deliver leaves it undelivered
    assert delivered == {0, 1}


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


class TestTheLedgerAndTheDepth:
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
            asked = {
                "target": "worker",
                "inputs": {},
                "handle": "spawned-1",
                "member": "scout",
            }
            refused = run_sync(runner.aspawn_all(parent, [asked]))
            assert refused == [Reason.PUSH_FAILED]
            assert held == [False, False]  # the reservation and its undoing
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

    def test_a_closed_runner_refuses_a_spawn(self, tmp_path: Path) -> None:
        with EventLog(tmp_path) as log:
            runner, _ = _boot(log, Gated(block=None))
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            runner.close()
            from fsm_llm.core.definitions.executable import ExecutableError

            with pytest.raises(ExecutableError):
                asked = {
                    "target": "worker",
                    "inputs": {},
                    "handle": "22222222-2222-4222-8222-222222222222",
                }
                run_sync(runner.aspawn_all(parent, [asked]))


class _Flaky(Runner):
    """Starts the child for real, then dies *booms* times before telling the engine."""

    booms = 1

    async def aspawn_all(self, *args: Any, **kwargs: Any) -> list[Reason | None]:
        reasons = await super().aspawn_all(*args, **kwargs)
        if self.booms:
            self.booms -= 1
            raise RuntimeError("the host died after the child started")
        return reasons


def test_a_spawn_that_died_after_the_child_started_starts_no_second_child(
    tmp_path: Path,
) -> None:
    with EventLog(tmp_path) as log:
        reg = registry(worker(), boss())
        ctx = RunContext(llm_interface=Gated(block=None), event_log=log, registry=reg)
        runner = _Flaky(reg, context=ctx)
        parent = runner.start("boss").handle
        assert parent is not None and runner.booms == 0
        wait_children(runner)
        assert len(_children(log, parent)) == 1
        assert runner.resume(parent, message="go").status is Status.OK
        assert len(log.conversation_ids()) == 2
        runner.close()


class TestRunNoticesNeverAnswerAnApprovalOrTheUser:
    def test_call_done_waits_for_a_pending_approval_and_never_answers_it(
        self, tmp_path: Path
    ) -> None:
        """The parent spawns, then asks a flagged tool whose approver answers PENDING: it waits for
        its approver. The child ends meanwhile; its ``call_done`` is owed, NOT queued (a
        run's notice never answers an approval), the tool does not run; once the approver says yes
        the tool runs, the parent reaches its wait and the notice is delivered. Kills: a
        ``call_done`` that reaches a conversation that waits for an approval, a delivery that
        grants it.
        """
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
