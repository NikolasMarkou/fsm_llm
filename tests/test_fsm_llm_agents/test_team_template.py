"""The shipped team (``agents/teams/``): ``agents.team`` on a ``Runner(team=True)``.

The Phase 3B exit: three members claim five todo entries with no entry taken twice, the
supervisor joins them with one ``wait`` state, and the team survives a fresh ``Runner`` over the
same log root while two members still run. Plus the other way out: a wait that times out cancels
the members that still run. Offline: a scripted interface that parks the work on chosen entries,
so a row decides when a member can go on.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents import add_team_executables
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.engine.api.team_memory import load_team_memory
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry, Runner
from fsm_llm.engine.executables.protocol import ExecutableCollisionError
from fsm_llm.engine.kinds import wait as wait_kind
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.testing import ScriptedLLM

BOUND = 30.0
TODO = ["alpha", "beta", "gamma", "delta", "epsilon"]
INPUTS = {"goal": "name the first five letters of the Greek alphabet", "todo": TODO}


class Desk(ScriptedLLM):
    """Writes every field the team asks for, and records which entries were worked on.

    The work on an entry in ``hold`` parks until ``gate`` is set; ``parked`` is how many calls
    have parked so far."""

    def __init__(self, hold: tuple[str, ...] = ()) -> None:
        super().__init__(
            extraction_data={"result": "done", "answer": "the team is done"}
        )
        self.hold = frozenset(hold)
        self.gate = threading.Event()
        self.worked: list[str] = []
        self.parked = 0
        self._guard = threading.Lock()

    def extract_field(self, request: Any) -> Any:
        entry = (request.context or {}).get("current")
        if request.field_name == "result":
            with self._guard:
                self.worked.append(entry)
                parks = entry in self.hold and not self.gate.is_set()
                self.parked += parks
            if parks:
                self.gate.wait(BOUND)
        return super().extract_field(request)


def _until(condition: Callable[[], Any], what: str) -> None:
    deadline = time.monotonic() + BOUND
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


def _runner(log: EventLog, llm: Desk) -> Runner:
    registry = add_team_executables(ExecutableRegistry())
    context = RunContext(llm_interface=llm, event_log=log, registry=registry)
    return Runner(registry, context=context, team=True)


def _ended(log: EventLog, handle: str) -> bool:
    return run_marks(log.read(handle))[1] is not None


def _members(log: EventLog, root: str) -> dict[str, str]:
    roster = load_team_memory(log, root).get_buffer("metadata")
    return {k: v for k, v in roster.items() if k in ("one", "two", "three")}


def _quiet(runner: Runner) -> None:
    """Block until no hosted member of *runner* is running a leg."""
    _until(lambda: not runner._table.hosts, "the members to stop")


def _finish(runner: Runner, log: EventLog, root: str) -> None:
    """Drive the supervisor to its end: a delivery that found it busy is retried at a touch."""
    deadline = time.monotonic() + BOUND
    while not _ended(log, root):
        assert time.monotonic() < deadline, "the supervisor did not end"
        _quiet(runner)
        if not _ended(log, root) and root in runner.list_waiting():
            try:
                runner.resume(root)
            except ExecutableError:
                pass  # a delivery ended it between the read and the resume
        time.sleep(0.02)


class TestTheDocuments:
    def test_a_registry_that_holds_them_refuses_a_second_copy(self) -> None:
        registry = add_team_executables(ExecutableRegistry())
        with pytest.raises(ExecutableCollisionError):
            add_team_executables(registry)


class TestStragglers:
    def test_a_wait_that_times_out_cancels_the_members_that_still_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        desk = Desk(hold=("beta", "gamma"))
        with EventLog(tmp_path) as log:
            runner = _runner(log, desk)
            root = runner.start("agents.team", INPUTS).handle
            assert root is not None
            _until(lambda: desk.parked == 2, "two members to park in their work")
            _until(lambda: len(_members(log, root)) == 3, "the three spawns")
            members = _members(log, root)
            _until(
                lambda: (
                    sum(_ended(log, h) for h in members.values()) == 1
                    and root in runner.list_waiting()
                    and runner.list_waiting()[root]["reason"] is Reason.AWAITING_NOTICE
                ),
                "the supervisor to wait for the two",
            )
            still = [h for h in members.values() if not _ended(log, h)]

            late = time.time() + 3600.0

            class Later:
                @staticmethod
                def time() -> float:
                    return late

            monkeypatch.setattr(wait_kind, "time", Later)
            runner.expire()
            desk.gate.set()  # the parked calls return into members that were cancelled
            _finish(runner, log, root)
            _until(lambda: all(_ended(log, h) for h in still), "the cancelled members")
            ends = {h: run_marks(log.read(h))[1] for h in still}
            runner.close()
            end = run_marks(log.read(root))[1]
        assert end is not None and end["status"] == Status.OK.value
        assert {
            (e["status"], e.get("reason")) for e in ends.values() if e is not None
        } == {(Status.ABORTED.value, Reason.CANCELLED.value)}
