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

from fsm_llm.core.codes import Status
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.event_log_support import _Dead
from tests.test_fsm_llm.spawn_support import (
    BOUND,
    Gated,
    ended,
    envelope,
    launch_state,
    registry,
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


# --------------------------------------------------------------------------------------
def _sent_to_the_model(llm: Gated) -> str:
    return "\n".join(
        json.dumps(request.model_dump(mode="json"), default=str)
        for _name, request in llm.call_history
    )
