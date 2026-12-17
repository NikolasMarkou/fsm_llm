"""A tree of spawned runs at its edges (plan b437dce8 step 20, review pass 3).

Who may end a run by name, what happens to the runs below a run that ended (in this process and
after a restart), a child's inbox across a crash, and the id of a spawned run in what a model is
sent. Every row runs the real Runner on scripted doubles (no network, no model). Each row names
the mutant it kills.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.constants import SPAWNED_HANDLE_PATTERN
from fsm_llm.context.layout.base import BasePromptBuilder
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.engine.api.events import close_run
from fsm_llm.engine.kinds import wait as wait_kind
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.event_log_support import _Dead
from tests.test_fsm_llm.spawn_support import (
    BOUND,
    Gated,
    boss,
    ended,
    envelope,
    launch_state,
    registry,
    runner_of,
    sends,
    wait_children,
    worker,
)
from tests.test_fsm_llm.test_event_log_crash import _Crash
from tests.test_fsm_llm.test_team_primitives import (
    _endings,
    crew,
    idle,
    members,
    team_runner,
    use,
)


def _end(log: EventLog, handle: str) -> tuple[Any, Any] | None:
    end = run_marks(log.read(handle))[1]
    return None if end is None else (end["status"], end["reason"])


def _children(log: EventLog, parent: str) -> list[str]:
    found = []
    for handle in log.conversation_ids():
        start, _ = run_marks(log.read(handle))
        if start is not None and start.get("parent") == parent:
            found.append(handle)
    return found


def two(ident: str = "two") -> dict[str, Any]:
    """A root that spawns two held workers, ``alice`` and ``bob``, and then waits."""
    hold = idle()["body"]["fsm"]["states"]["hold"]
    first = launch_state(**{"as": "alice"}, handle_key=None, result_key="first")
    second = launch_state(**{"as": "bob"}, handle_key=None, result_key="second")
    second["id"] = "launch2"
    for state, key, then in ((first, "first", "launch2"), (second, "second", "hold")):
        state["transitions"] = [
            kc._go(
                then,
                priority=1,
                conditions=kc._when(key, {"==": [{"var": f"{key}.status"}, "ok"]}),
            ),
            kc._go(
                "failed",
                priority=2,
                conditions=kc._when(
                    key, {"in": [{"var": f"{key}.status"}, ["failed", "aborted"]]}
                ),
            ),
        ]
    return envelope(ident, kc._fsm("Two", "launch", first, second, hold, *_endings()))


def lineage() -> tuple[dict[str, Any], ...]:
    """``crew`` spawns ``middle`` as ``scout``, and ``middle`` spawns a held ``worker``."""
    return (
        crew(target="middle"),
        crew("middle", member="deputy"),
        worker(hold=True),
    )


@pytest.fixture
def family(tmp_path: Path):
    """``(runner, log, root, scout, deputy)``: three generations, all open and idle."""
    with EventLog(tmp_path / "log") as log:
        runner = team_runner(registry(*lineage()), log)
        first = runner.start("crew")
        assert first.status is Status.RUNNING, first
        wait_children(runner)
        root = first.handle
        (scout,) = _children(log, root)
        (deputy,) = _children(log, scout)
        assert sorted(runner.list_waiting()) == sorted([root, scout, deputy])
        yield runner, log, root, scout, deputy
        wait_children(runner)
        runner.close()


# --------------------------------------------------------------------------------------
class TestWhoMayCancel:
    def test_a_member_cannot_end_its_parent(self, family: Any) -> None:
        """Kills: ``parent`` resolved for a cancel: any model in a tree ended the root run."""
        runner, log, root, scout, _deputy = family
        answer = use(runner, scout, "team_cancel", member="parent")
        assert answer == {"cancelled": False, "reason": "unknown_member"}
        assert not ended(log, root) and root in runner.list_waiting()

    def test_a_member_cannot_end_the_member_that_started_it_by_name(
        self, family: Any
    ) -> None:
        """Kills: any roster name accepted: a run ended the run above it."""
        runner, log, _root, scout, deputy = family
        answer = use(runner, deputy, "team_cancel", member="scout")
        assert answer == {"cancelled": False, "reason": "unknown_member"}
        assert not ended(log, scout)

    def test_a_grandchild_is_not_the_roots_to_end_by_name(self, family: Any) -> None:
        """Kills: a cancel that reads the tree and not the spawner of the target."""
        runner, log, root, _scout, deputy = family
        answer = use(runner, root, "team_cancel", member="deputy")
        assert answer == {"cancelled": False, "reason": "unknown_member"}
        assert not ended(log, deputy)

    def test_a_sibling_cannot_be_ended(self, tmp_path: Path) -> None:
        """Kills: a cancel between two members of one spawner."""
        with EventLog(tmp_path / "log") as log:
            runner = team_runner(registry(two(), worker(hold=True)), log)
            first = runner.start("two")
            assert first.status is Status.RUNNING, first
            wait_children(runner)
            roster = members(runner, first.handle)
            answer = use(runner, roster["alice"], "team_cancel", member="bob")
            assert answer == {"cancelled": False, "reason": "unknown_member"}
            assert not ended(log, roster["bob"])
            runner.close()

    def test_the_run_that_spawned_it_can(self, family: Any) -> None:
        """Kills: a rule so tight that nobody can cancel."""
        runner, log, _root, scout, deputy = family
        answer = use(runner, scout, "team_cancel", member="deputy")
        assert answer == {"cancelled": True, "reason": None}
        assert _end(log, deputy) == ("aborted", "cancelled")


class TestWhatFollowsAnEnd:
    def test_a_cancelled_member_takes_its_own_children_with_it(
        self, family: Any
    ) -> None:
        """Kills: a cancel that stops one level: the grandchild stayed open and drivable."""
        runner, log, root, scout, deputy = family
        answer = use(runner, root, "team_cancel", member="scout")
        assert answer == {"cancelled": True, "reason": None}
        assert _end(log, scout) == ("aborted", "cancelled")
        assert _end(log, deputy) == ("aborted", "cancelled")
        assert sorted(runner.list_waiting()) == [root]

    def test_a_member_cancelled_while_it_runs_leaves_the_index_at_its_end(
        self, tmp_path: Path
    ) -> None:
        """Kills: an ``run/end`` written after the leg let the run go: the run stayed listed and
        held a ``max_live`` slot until a caller touched it."""
        llm = Gated()
        with EventLog(tmp_path / "log") as log:
            runner = team_runner(registry(crew(), worker()), log, llm)
            first = runner.start("crew")
            assert llm.entered.wait(BOUND)
            scout = members(runner, first.handle)["scout"]
            answer = use(runner, first.handle, "team_cancel", member="scout")
            assert answer == {"cancelled": True, "reason": None}
            llm.gate.set()
            wait_children(runner)
            assert _end(log, scout) == ("aborted", "cancelled")
            assert scout not in runner._table.runs
            assert sorted(runner.list_waiting()) == [first.handle]
            runner.close()

    def test_a_member_cancelled_while_a_caller_holds_it_is_ended_when_let_go(
        self, family: Any
    ) -> None:
        """Kills: a cancel that answers ``busy`` for a held run, or that writes a ``run/end``
        under the leg of another caller."""
        runner, log, root, scout, deputy = family
        run = runner._claim(scout)
        answer = use(runner, root, "team_cancel", member="scout")
        assert answer == {"cancelled": True, "reason": None}
        assert not ended(log, scout)  # its holder has it
        with pytest.raises(ExecutableError):
            runner.resume(scout)  # and nobody starts another leg

        async def leg() -> None:
            return None

        from fsm_llm.aio import run_sync

        run_sync(runner._hold(scout, run, leg()))
        assert _end(log, scout) == ("aborted", "cancelled")
        assert _end(log, deputy) == ("aborted", "cancelled")
        assert sorted(runner.list_waiting()) == [root]

    def test_a_run_that_ends_ends_the_idle_runs_below_it(self, family: Any) -> None:
        """Kills: an end that reaches hosted children only: a child that waits is hosted by
        nobody."""
        runner, log, root, scout, deputy = family
        done = runner.notify(root, "never", {})
        assert done is not None and done.status is Status.OK
        assert _end(log, scout) == ("aborted", "cancelled")
        assert _end(log, deputy) == ("aborted", "cancelled")
        assert runner.list_waiting() == {}


def _quick() -> dict[str, Any]:
    """A parent that spawns ``worker`` and ends in its first leg."""
    launch = launch_state()
    launch["transitions"][0]["target_state"] = "done"
    fsm = kc._fsm(
        "Quick",
        "launch",
        launch,
        kc._state("done", response_instructions="Bye."),
        kc._state("failed", response_instructions="Sorry."),
        handler_only_keys=["child"],
    )
    return envelope("quick", fsm)


class _Clock:
    now = 1_000_000.0

    def time(self) -> float:
        return self.now


def _timed_worker() -> dict[str, Any]:
    """A child that waits for ``go`` for thirty seconds and speaks when the wait is spent."""
    document = worker(hold=True)
    states = document["body"]["fsm"]["states"]
    status = {"var": "wait_result.status"}
    states["hold"]["wait"].update(timeout_seconds=30, on_timeout="late")
    states["hold"]["transitions"].append(
        kc._go(
            "late",
            priority=0,
            conditions=kc._when(
                "wait_result",
                {
                    "and": [
                        {"==": [status, "failed"]},
                        {"==": [{"var": "wait_result.reason"}, "budget_spent"]},
                    ]
                },
            ),
        )
    )
    states["late"] = kc._state("late", response_instructions="Late.")
    return document


class TestAChildThatWaitsWhenItsSpawnerEnds:
    def test_it_is_ended_and_nothing_drives_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Kills: an orphan left in the index: ``expire`` ran its ``on_timeout`` leg with a model
        call and ``notify`` drove it, long after its spawner had ended."""
        clock = _Clock()
        monkeypatch.setattr(wait_kind, "time", clock)
        llm = Gated(block="done")
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(registry(_quick(), _timed_worker()), log, llm)
            llm.gate.set()
            first = runner.start("quick")
            assert first.status is Status.OK and first.handle is not None
            wait_children(runner)
            (child,) = _children(log, first.handle)
            assert _end(log, child) == ("aborted", "cancelled")
            assert runner.list_waiting() == {}
            calls = len(llm.call_history)
            clock.now += 60
            assert runner.expire() == {}
            with pytest.raises(ExecutableError):
                runner.notify(child, "go", {"v": "x"})
            assert runner.publish("go", {"v": "x"}) == {}
            assert len(llm.call_history) == calls
            runner.close()

    def test_one_that_waited_before_its_spawner_ended_is_ended_with_it(
        self, tmp_path: Path
    ) -> None:
        """The child is idle at its wait when the spawner takes its last message. Kills: an end
        that only cancels tokens of hosted children."""
        document = boss()
        document["contract"]["outputs"] = []
        states = document["body"]["fsm"]["states"]
        states["chat"]["transitions"][0]["target_state"] = "done"
        del states["join"]
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(
                registry(document, worker(hold=True)), log, Gated(block=None)
            )
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            (child,) = _children(log, parent)
            assert runner.list_waiting()[child]["reason"] is Reason.AWAITING_NOTICE
            final = runner.resume(parent, message="go")
            assert final.status is Status.OK
            assert _end(log, child) == ("aborted", "cancelled")
            assert runner.list_waiting() == {}
            runner.close()

    @pytest.mark.parametrize("drive", [True, False], ids=["drive", "list-only"])
    def test_a_restart_closes_what_an_ended_spawner_left_open(
        self, tmp_path: Path, drive: bool
    ) -> None:
        """The spawner's ``run/end`` was written by a process that died before it reached the
        children (two generations). Kills: a ``load`` that indexes an orphan, one that looks at
        the direct spawner only, a listing load that writes."""
        with EventLog(tmp_path / "log") as log:
            runner = team_runner(registry(*lineage()), log)
            root = runner.start("crew").handle
            assert root is not None
            wait_children(runner)
            (scout,) = _children(log, root)
            (deputy,) = _children(log, scout)
            runner.close()
        llm = Gated(block=None)
        with EventLog(tmp_path / "log") as log:
            assert close_run(log, root, target="crew", status="ok", reason=None)
            runner = team_runner(registry(*lineage()), log, llm)
            report = runner.load(drive=drive)
            assert report["loaded"] == [] and runner.list_waiting() == {}
            wait_children(runner)
            expected = ("aborted", "cancelled") if drive else None
            assert _end(log, scout) == expected
            assert _end(log, deputy) == expected
            assert llm.call_history == []
            runner.close()


# --------------------------------------------------------------------------------------
class _DieAtSend(_Crash):
    """Dies instead of writing a ``notice/send``, after *survive_sends* of them landed."""

    def __init__(self, survive_sends: int) -> None:
        super().__init__(None)
        self.left = survive_sends

    def __call__(self, fd: int, data: Any) -> int:
        if not self.dead and b"notice/send" in bytes(data):
            if self.left == 0:
                self.dead = True
                raise _Dead
            self.left -= 1
        return super().__call__(fd, data)


INBOX = [
    {"notice": "note", "payload": {"n": 1}},
    {"notice": "go", "payload": {"v": 7}},
]


class TestTheInboxAcrossACrash:
    @pytest.mark.parametrize("landed", [0, 1], ids=["none-landed", "one-landed"])
    def test_the_retry_sends_what_the_crash_left_unsent_and_nothing_twice(
        self, tmp_path: Path, landed: int
    ) -> None:
        """The process dies after the child's ``run/start``, before its first inbox send or
        between its two. Kills: an accept-again path that sends nothing (the child waited for
        ``go`` for ever, and so did its spawner's join), one that sends the whole inbox again."""

        def documents() -> Any:
            return registry(worker(hold=True), boss(inbox=INBOX))

        root = tmp_path / "log"
        root.mkdir()
        crash = _DieAtSend(landed)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("fsm_llm.runtime.stores.jsonl._write", crash)
            with EventLog(root) as log:
                runner = runner_of(documents(), log, Gated(block=None))
                try:
                    runner.start("boss")
                except _Dead:
                    pass
                wait_children(runner)
                try:
                    runner.close()
                except BaseException:
                    pass
        assert crash.dead
        with EventLog(root) as log:
            (parent,) = [
                h
                for h in log.conversation_ids()
                if (run_marks(log.read(h))[0] or {}).get("source") == "user"
            ]
            (child,) = _children(log, parent)
            assert not ended(log, child)
            assert len(sends(log, child, "note") + sends(log, child, "go")) == landed
            runner = runner_of(documents(), log, Gated(block=None))
            runner.load()
            wait_children(runner)
            for _ in range(5):
                if ended(log, parent):
                    break
                runner.resume(parent, message="go")
                wait_children(runner)
            assert [len(sends(log, child, name)) for name in ("note", "go")] == [1, 1]
            assert _end(log, child) == ("ok", None)
            assert _end(log, parent) == ("ok", None)
            assert _children(log, parent) == [child]
            runner.close()


# --------------------------------------------------------------------------------------
def _sent_to_the_model(llm: Gated) -> str:
    return "\n".join(
        json.dumps(request.model_dump(mode="json"), default=str)
        for _name, request in llm.call_history
    )


class TestTheIdOfASpawnedRun:
    def test_no_request_of_the_spawner_holds_it(self, tmp_path: Path) -> None:
        """A spawn, two messages, the join and the last reply: the id sits in the spawn record,
        under the ``handle_key`` and in the ``call_done`` payload the wait took. Kills: any one
        of the three rendered into a prompt."""
        document = boss()
        document["body"]["fsm"]["states"]["join"]["wait"]["returns"] = {
            "worker_out": "value"
        }
        llm = Gated(block=None)
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(registry(document, worker()), log, llm)
            parent = runner.start("boss").handle
            assert parent is not None
            wait_children(runner)
            (child,) = _children(log, parent)
            runner.resume(parent, message="hello")
            final = runner.resume(parent, message="go")
            assert final.status is Status.OK
            # the wait correlated on it and its returns hold it: only the prompts do not
            assert final.outputs["worker_out"]["handle"] == child
            runner.close()
        assert SPAWNED_HANDLE_PATTERN.fullmatch(child)
        sent = _sent_to_the_model(llm)
        assert "spawn" in sent and "worker_out" in sent  # the records are shown
        assert child not in sent

    def test_no_request_after_a_fan_out_holds_one(self, tmp_path: Path) -> None:
        """Kills: the ``handles`` of a parallel record rendered into the next reply."""
        status = {"var": "parallel_result.status"}
        fan = kc._state(
            "fan",
            parallel={
                "branches": [{"target": "worker"}, {"target": "worker"}],
                "returns": {"hits": "value"},
                "on_failure": "failed",
            },
            transitions=[
                kc._go(
                    "done",
                    priority=1,
                    conditions=kc._when("parallel_result", {"==": [status, "ok"]}),
                ),
                kc._go(
                    "failed",
                    priority=2,
                    conditions=kc._when(
                        "parallel_result", {"in": [status, ["failed", "aborted"]]}
                    ),
                ),
            ],
        )
        document = envelope(
            "panel", kc._fsm("Panel", "fan", fan, *_endings()), outputs=("hits",)
        )
        llm = Gated(block=None)
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(registry(document, worker()), log, llm)
            first = runner.start("panel")
            wait_children(runner)
            final = first
            if first.status is Status.RUNNING:
                final = runner.take_result(first.handle) or runner.resume(first.handle)
            assert final.status is Status.OK
            children = _children(log, first.handle)
            runner.close()
        assert len(children) == 2
        sent = _sent_to_the_model(llm)
        assert "parallel" in sent
        for child in children:
            assert child not in sent

    def test_an_entry_that_is_the_id_goes_and_one_inside_a_text_is_replaced(
        self,
    ) -> None:
        """Kills: a filter on key names, a filter that drops a whole text for one id."""
        handle = "run-" + "0a" * 16
        shown = BasePromptBuilder()._filter_context_for_security(
            {
                "child": handle,
                "record": {"status": "ok", "handles": [handle, None], "handle": handle},
                "note": f"waiting on {handle} now",
                "order": "7f3c2a10-aaaa-4bbb-8ccc-0123456789ab",
                "word": "run-up",
            }
        )
        assert shown == {
            "record": {"status": "ok", "handles": [None]},
            "note": "waiting on <run> now",
            "order": "7f3c2a10-aaaa-4bbb-8ccc-0123456789ab",
            "word": "run-up",
        }
