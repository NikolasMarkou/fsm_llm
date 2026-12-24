"""A tree of spawned runs at its edges (review pass 3)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.codes import Status
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.testing.doubles import state_in_prompt
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.spawn_support import (
    BOUND,
    Gated,
    boss,
    ended,
    envelope,
    launch_state,
    registry,
    runner_of,
    wait_children,
    worker,
)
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


def test_a_member_cannot_end_its_sibling(tmp_path: Path) -> None:
    with EventLog(tmp_path / "log") as log:
        runner = team_runner(registry(two(), worker(hold=True)), log)
        first = runner.start("two")
        wait_children(runner)
        roster = members(runner, first.handle)
        answer = use(runner, roster["alice"], "team_cancel", member="bob")
        assert answer == {"cancelled": False, "reason": "unknown_member"}
        assert not ended(log, roster["bob"])
        runner.close()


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


class _Clock:
    now = 1_000_000.0

    def time(self) -> float:
        return self.now


# --------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------


class _ParentParks(Gated):
    """Parks the child in ``w2`` and never answers the parent's ``chat``."""

    in_chat = False

    async def agenerate_response(self, request: Any) -> Any:
        if state_in_prompt(request.system_prompt) == "chat":
            self.in_chat = True
            await asyncio.sleep(BOUND)
        return await super().agenerate_response(request)


async def test_a_first_leg_cancelled_by_its_caller_ends_the_children(tmp_path):
    log, llm = EventLog(tmp_path), _ParentParks()
    runner = runner_of(registry(worker(), boss()), log, llm)
    leg = asyncio.create_task(runner.astart("boss"))
    while not (llm.in_chat and llm.entered.is_set()):
        await asyncio.sleep(0.01)
    leg.cancel()
    await asyncio.gather(leg, return_exceptions=True)
    llm.gate.set()
    ends: list[Any] = []
    for _ in range(int(BOUND / 0.05)):
        ends = [_end(log, handle) for handle in log.conversation_ids()]
        if len(ends) == 2 and all(ends):
            break
        await asyncio.sleep(0.05)
    assert ends == [("aborted", "cancelled")] * 2
    await runner.aclose()


async def test_a_start_that_never_began_gives_its_slot_back(tmp_path):
    runner = team_runner(registry(worker()), EventLog(tmp_path))
    runner._table.max_live = 1

    def refuses(*_: Any) -> Any:
        raise RuntimeError("no context")

    real, runner._tree.context_for = runner._tree.context_for, refuses
    with pytest.raises(RuntimeError, match="no context"):
        await runner.astart("worker")
    runner._tree.context_for = real
    assert (await runner.astart("worker")).status is Status.OK
    await runner.aclose()
    assert runner._table.idle()
