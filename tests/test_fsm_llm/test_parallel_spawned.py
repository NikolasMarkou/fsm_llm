"""A ``parallel`` state whose branches are runs (plan b437dce8 step 13, D-002).

A branch that names a graph executable, or holds an inline ``graph``, starts as a run of its own
under the ``Runner`` (the child host of ``call.spawn``); the state waits for the ``call_done`` of
each run and joins them in one record. A branch may wear a ``role`` of the parent definition, which
the run then wears as the frame of a ``call`` state does. Every row runs the real core on scripted
doubles (no network, no model). Each row names the mutant it kills.
"""

from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API, RoleCatalog
from fsm_llm.constants import RUN_UNTRUSTED_LABEL
from fsm_llm.core.codes import MessageSource, Reason, Status
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.core.definitions.fsm import fsm_id_of
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.engine.api.events import close_run
from fsm_llm.engine.context import RunBudget, RunContext
from fsm_llm.engine.executables import ExecutableRegistry, GraphExecutable, Runner
from fsm_llm.engine.executables.runner_sites import Spawns
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.runtime.usage import usage_by_role
from fsm_llm.testing import ScriptedLLM
from fsm_llm.testing.doubles import state_in_prompt
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.spawn_support import (
    BOUND,
    Gated,
    boss,
    ended,
    envelope,
    registry,
    runner_of,
    wait_children,
)

STATUS = {"var": "parallel_result.status"}


# --------------------------------------------------------------------------------------
# documents
# --------------------------------------------------------------------------------------
def leaf_fsm(result: str, *, first: str = "w1", fail: bool = False) -> dict[str, Any]:
    """A run of two speaking states that ends with ``result`` written (*first* names the state
    a double can park)."""
    last: dict[str, Any] = {"set": {"result": result}, "response_instructions": "Done."}
    if fail:
        last["result"] = {"status": "failed"}
    return kc._fsm(
        "Leaf",
        first,
        kc._state(first, response_instructions="One.", transitions=[kc._go("mid")]),
        kc._state("mid", response_instructions="Two.", transitions=[kc._go("fin")]),
        kc._state("fin", **last),
    )


def leaf(ident: str, **kwargs: Any) -> dict[str, Any]:
    return envelope(ident, leaf_fsm(ident, **kwargs), outputs=("result",))


def slow_leaf(ident: str) -> dict[str, Any]:
    """A run that parks in ``w2`` under a ``Gated`` double: the row decides when it ends."""
    fsm = kc._fsm(
        "Slow",
        "w1",
        kc._state("w1", response_instructions="One.", transitions=[kc._go("w2")]),
        kc._state("w2", response_instructions="Two.", transitions=[kc._go("fin")]),
        kc._state("fin", set={"result": ident}, response_instructions="Done."),
    )
    return envelope(ident, fsm, outputs=("result",))


def fan(
    config: dict[str, Any],
    *,
    roles: dict[str, Any] | None = None,
    inputs: tuple[str, ...] = (),
    ident: str = "panel",
) -> dict[str, Any]:
    """The parent: one ``parallel`` state, ``done`` on ``ok`` and ``failed`` otherwise."""
    parallel = {"returns": {"hits": "value"}, "on_failure": "failed", **config}
    state = kc._state(
        "fan",
        parallel=parallel,
        transitions=[
            kc._go(
                "done",
                priority=1,
                conditions=kc._when("parallel_result", {"==": [STATUS, "ok"]}),
            ),
            kc._go(
                "failed",
                priority=2,
                conditions=kc._when(
                    "parallel_result", {"in": [STATUS, ["failed", "aborted"]]}
                ),
            ),
        ],
    )
    fsm = kc._fsm(
        "Panel",
        "fan",
        state,
        kc._state("done", response_instructions="Bye."),
        kc._state(
            "failed", response_instructions="Sorry.", result={"status": "failed"}
        ),
    )
    if roles is not None:
        fsm["roles"] = roles
    return envelope(ident, fsm, inputs=inputs, outputs=("hits",))


def holding(document: dict[str, Any]) -> dict[str, Any]:
    """*document* with a wait after the fan-out: the parent stays open once the join is decided."""
    states = document["body"]["fsm"]["states"]
    states["done"] = kc._state(
        "done",
        wait={"notice": "never", "on_failure": "failed"},
        transitions=[
            kc._go(
                "bye",
                priority=1,
                conditions=kc._when(
                    "wait_result", {"==": [{"var": "wait_result.status"}, "ok"]}
                ),
            ),
            kc._go(
                "failed",
                priority=2,
                conditions=kc._when(
                    "wait_result",
                    {"in": [{"var": "wait_result.status"}, ["failed", "aborted"]]},
                ),
            ),
        ],
    )
    states["bye"] = kc._state("bye", response_instructions="Bye.")
    return document


def targets(*names: str, **config: Any) -> dict[str, Any]:
    return fan({"branches": [{"target": name} for name in names], **config})


def ok_value(result: str) -> dict[str, Any]:
    return {"result": f"{RUN_UNTRUSTED_LABEL} {result}"}


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def final_of(runner: Runner, first: Any) -> Any:
    """The result the run of *first* ends with: *first* itself, or what the leg its last
    ``call_done`` woke left in the Runner (bounded)."""
    if first.status is not Status.RUNNING:
        return first
    deadline = time.monotonic() + BOUND
    while time.monotonic() < deadline:
        found = runner.take_result(first.handle)
        if found is not None and found.status is not Status.RUNNING:
            return found
        time.sleep(0.02)
    raise AssertionError(f"run {first.handle} did not finish: {runner.list_waiting()}")


def children_of(log: EventLog, parent: str) -> dict[str, dict[str, Any]]:
    """``{handle: run/start}`` of the runs that name *parent* as their spawner."""
    found = {}
    for handle in log.conversation_ids():
        start, _ = run_marks(log.read(handle))
        if start is not None and start.get("parent") == parent:
            found[handle] = start
    return found


def dropped_of(log: EventLog, parent: str) -> list[str]:
    return [
        handle
        for event in log.read(parent)
        if event["type"] == "decision" and event.get("kind") == "spawn_dropped"
        for handle in event["handles"]
    ]


def run_to_end(
    tmp_path: Path, *documents: dict[str, Any], llm: Any = None, **context: Any
) -> Any:
    """Start the first document's run on a fresh log and wait for its end."""
    with EventLog(tmp_path / "log") as log:
        runner = runner_of(registry(*documents), log, llm, **context)
        first = runner.start(documents[0]["id"])
        result = final_of(runner, first)
        wait_children(runner)
        runner.close()
    return result


class Parking(ScriptedLLM):
    """A ``ScriptedLLM`` that parks the replies of one state until ``gate`` is set."""

    def __init__(self, block: str, **kwargs: Any) -> None:
        kwargs.setdefault("default_response", "r")
        super().__init__(**kwargs)
        self.block = block
        self.gate = threading.Event()
        self.entered = threading.Event()

    def generate_response(self, request: Any) -> Any:
        if state_in_prompt(request.system_prompt) == self.block:
            self.entered.set()
            self.gate.wait(BOUND)
        return super().generate_response(request)


class Slow(ScriptedLLM):
    """Takes *seconds* for every reply of the two working states of a leaf."""

    def __init__(self, seconds: float) -> None:
        super().__init__(default_response="r")
        self.seconds = seconds

    def generate_response(self, request: Any) -> Any:
        if state_in_prompt(request.system_prompt) in ("w1", "mid"):
            time.sleep(self.seconds)
        return super().generate_response(request)


# --------------------------------------------------------------------------------------
class TestTheJoin:
    def test_two_runs_are_joined_one_entry_per_branch_in_branch_order(
        self, tmp_path: Path
    ) -> None:
        """Kills: a fan-out that answers ``unknown_target`` for a graph target (the parent
        commit), entries in completion order, outputs that enter without the label."""
        result = run_to_end(tmp_path, targets("a", "b"), leaf("a"), leaf("b"))
        assert result.status is Status.OK, result
        assert result.outputs["hits"] == [
            {"status": "ok", "reason": None, "value": ok_value("a")},
            {"status": "ok", "reason": None, "value": ok_value("b")},
        ]

    def test_each_branch_is_a_root_run_of_its_own(self, tmp_path: Path) -> None:
        """Kills: branches pushed as frames of the parent's stack, a child log that names no
        spawner, a second host."""
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(registry(targets("a", "b"), leaf("a"), leaf("b")), log)
            first = runner.start("panel")
            final_of(runner, first)
            wait_children(runner)
            children = children_of(log, first.handle)
            assert sorted(s["target"] for s in children.values()) == ["a", "b"]
            assert all(s["source"] == "run" for s in children.values())
            assert not any(e["type"] == "stack/push" for e in log.read(first.handle))
            assert all("site" not in s for s in children.values())
            runner.close()

    def test_the_state_suspends_awaiting_the_ends_of_its_runs(
        self, tmp_path: Path
    ) -> None:
        """Kills: a fan-out that blocks its caller until the runs end, a parent the Runner lists
        as waiting for nothing, a dwell stop (``needs_user_input``) instead of the notice."""
        llm = Gated()
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(registry(targets("s"), slow_leaf("s")), log, llm)
            first = runner.start("panel")
            assert (first.status, first.reason) == (
                Status.RUNNING,
                Reason.AWAITING_NOTICE,
            )
            listed = runner.list_waiting()[first.handle]
            assert listed["notice"] == "call_done"
            assert not ended(log, first.handle)
            llm.gate.set()
            assert final_of(runner, first).status is Status.OK
            wait_children(runner)
            runner.close()

    def test_a_failed_run_lowers_the_status_of_the_whole(self, tmp_path: Path) -> None:
        """Kills: a join that counts an ended run as ok whatever its status."""
        result = run_to_end(
            tmp_path, targets("a", "bad"), leaf("a"), leaf("bad", fail=True)
        )
        assert result.status is Status.FAILED
        assert result.detail["final_state"] == "failed"

    def test_the_entry_of_a_failed_run_keeps_its_place(self, tmp_path: Path) -> None:
        """Kills: a failed branch dropped from the list, entries compacted."""
        document = targets("bad", "a")
        state = document["body"]["fsm"]["states"]["failed"]
        del state["result"]
        result = run_to_end(tmp_path, document, leaf("a"), leaf("bad", fail=True))
        assert [e["status"] for e in result.outputs["hits"]] == ["failed", "ok"]

    def test_a_branch_that_names_nothing_is_its_own_entry_and_the_others_run(
        self, tmp_path: Path
    ) -> None:
        """Kills: one bad branch refusing the whole fan-out."""
        document = targets("a", "ghost", join="any")
        result = run_to_end(tmp_path, document, leaf("a"))
        assert result.outputs["hits"][1] == {
            "status": "failed",
            "reason": "unknown_target",
            "value": None,
        }
        assert result.outputs["hits"][0]["status"] == "ok"

    def test_a_map_starts_one_run_per_item_with_its_own_inputs(
        self, tmp_path: Path
    ) -> None:
        """Kills: a map whose items share the inputs of the first one."""
        echo = envelope(
            "echo",
            kc._fsm(
                "Echo",
                "w1",
                kc._state(
                    "w1", response_instructions="One.", transitions=[kc._go("fin")]
                ),
                kc._state(
                    "fin", set={"result": {"var": "topic"}}, response_instructions="."
                ),
            ),
            inputs=("topic",),
            outputs=("result",),
        )
        document = fan(
            {
                "map": {
                    "over": "items",
                    "target": "echo",
                    "inputs": {"topic": {"var": "item"}},
                }
            },
            inputs=("items",),
        )
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(registry(document, echo), log)
            first = runner.start("panel", {"items": ["red", "green", "blue"]})
            result = final_of(runner, first)
            wait_children(runner)
            runner.close()
        assert [e["value"] for e in result.outputs["hits"]] == [
            ok_value("red"),
            ok_value("green"),
            ok_value("blue"),
        ]

    def test_the_aggregate_runs_once_after_the_runs_have_joined(
        self, tmp_path: Path
    ) -> None:
        """Kills: an aggregate that runs before the last run ended, or once per notice."""
        seen: list[list[str]] = []
        tools = ToolRegistry()

        def tally(entries: list) -> dict:
            """Count the entries."""
            seen.append([entry["status"] for entry in entries])
            return {"n": len(entries)}

        tools.register_function(tally, name="tally", description="tally")
        document = targets("a", "b", aggregate="tally", returns={"hits": "aggregate.n"})
        result = run_to_end(tmp_path, document, leaf("a"), leaf("b"), tools=tools)
        assert result.status is Status.OK
        assert result.outputs["hits"] == 2
        assert seen == [["ok", "ok"]]

    def test_an_aggregate_that_is_no_tool_starts_nothing(self, tmp_path: Path) -> None:
        """Kills: runs started for a state that can never finish."""
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(
                registry(targets("a", aggregate="ghost"), leaf("a")),
                log,
                tools=ToolRegistry(),
            )
            result = runner.start("panel")
            assert result.status is Status.FAILED
            assert children_of(log, result.handle) == {}
            runner.close()


class TestTheAggregateOfRunsIsJudgedFirst:
    @pytest.mark.parametrize(
        ("tools_of", "reason"),
        [("none", "unknown_target"), ("flagged", "approval_required")],
    )
    def test_an_aggregate_the_state_cannot_run_starts_nothing(
        self, tmp_path: Path, tools_of: str, reason: str
    ) -> None:
        """No tool source and a flagged aggregate tool: refused before a run is spawned."""
        context: dict[str, Any] = {}
        if tools_of == "flagged":
            tools = ToolRegistry()

            def tally(entries: list) -> dict:
                """Count the entries."""
                raise AssertionError("a flagged aggregate never runs")

            tools.register_function(
                tally, name="tally", description="tally", requires_approval=True
            )
            context["tools"] = tools
        document = targets("a", aggregate="tally")
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(registry(document, leaf("a")), log, **context)
            result = runner.start("panel")
            assert result.status is Status.FAILED
            assert children_of(log, result.handle) == {}
            written = [
                event for event in log.read(result.handle) if reason in repr(event)
            ]
            runner.close()
        assert written or reason in repr(result)


class TestTheRunsAreParallel:
    def test_a_sync_caller_over_two_slow_runs_takes_about_one_branch(
        self, tmp_path: Path
    ) -> None:
        """Each leaf spends 2 x SECONDS in its two working replies (the first one is its greeting,
        which its start waits for). Kills: runs started one after the other (each start waits
        for a greeting), and a join that drives one run at a time."""
        seconds = 0.6

        def timed(document: dict[str, Any], name: str) -> float:
            with EventLog(tmp_path / name) as log:
                runner = runner_of(
                    registry(document, leaf("a"), leaf("b")), log, Slow(seconds)
                )
                began = time.monotonic()
                result = final_of(runner, runner.start("panel"))
                took = time.monotonic() - began
                wait_children(runner)
                runner.close()
            assert result.status is Status.OK
            return took

        one = timed(targets("a"), "one")
        two = timed(targets("a", "b"), "two")
        assert one >= 2 * seconds
        assert two < 1.5 * one


class TestTheLosers:
    def _race(self, tmp_path: Path, **config: Any):
        llm = Parking("w2")
        log = EventLog(tmp_path / "log")
        document = targets("a", "s", **config)
        runner = runner_of(registry(document, leaf("a"), slow_leaf("s")), log, llm)
        first = runner.start("panel")
        return llm, log, runner, first

    def test_join_any_ends_with_the_first_ok_and_cancels_the_other(
        self, tmp_path: Path
    ) -> None:
        """Kills: an ``any`` that waits for every run, a loser left running, a loser recorded as
        failed."""
        llm, log, runner, first = self._race(tmp_path, join="any")
        with log:
            result = final_of(runner, first)  # while `s` is still parked
            assert result.status is Status.OK
            assert result.outputs["hits"] == [
                {"status": "ok", "reason": None, "value": ok_value("a")},
                {"status": "aborted", "reason": "cancelled", "value": None},
            ]
            slow = [
                h
                for h, s in children_of(log, first.handle).items()
                if s["target"] == "s"
            ]
            assert dropped_of(log, first.handle) == slow
            host = runner._table.hosts.get(slow[0])
            assert host is None or host.token.cancelled
            llm.gate.set()
            wait_children(runner)
            # stopped between its steps, never finished, and closed: its spawner has ended
            end = run_marks(log.read(slow[0]))[1]
            assert end is not None
            assert (end["status"], end["reason"]) == ("aborted", "cancelled")
            runner.close()

    def _joined_and_open(self, tmp_path: Path) -> tuple[str, str]:
        """``(parent, loser)``: a parent whose ``any`` join is decided and that stays OPEN (it
        waits for a notice after the fan-out), with the loser stopped between its steps."""
        llm = Parking("w2")
        document = holding(targets("a", "s", join="any"))
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(registry(document, leaf("a"), slow_leaf("s")), log, llm)
            first = runner.start("panel")
            deadline = time.monotonic() + BOUND
            while not dropped_of(log, first.handle) and time.monotonic() < deadline:
                time.sleep(0.02)
            (loser,) = dropped_of(log, first.handle)
            host = runner._table.hosts[loser]
            while not host.token.cancelled and time.monotonic() < deadline:
                time.sleep(0.02)  # the mark is logged first, then the token is set
            assert host.token.cancelled
            llm.gate.set()
            wait_children(runner)
            assert not ended(log, first.handle) and not ended(log, loser)
            runner.close()
        assert first.handle is not None
        return first.handle, loser

    def test_a_load_gives_a_dropped_run_no_leg(self, tmp_path: Path) -> None:
        """The spawner is still open, so only the drop keeps the loser from its leg. Kills: a
        loser resumed after a restart (it would make model calls nobody reads)."""
        parent, loser = self._joined_and_open(tmp_path)
        fresh = ScriptedLLM(default_response="r")
        with EventLog(tmp_path / "log") as again:
            document = holding(targets("a", "s", join="any"))
            second = runner_of(
                registry(document, leaf("a"), slow_leaf("s")), again, fresh
            )
            report = second.load()
            assert parent in report["loaded"]
            wait_children(second)
            assert not ended(again, loser)
            second.close()
        assert fresh.call_history == []

    def test_a_loser_that_ended_owes_its_spawner_nothing(self, tmp_path: Path) -> None:
        """The loser ended after all and its spawner is still open. Kills: the ``call_done`` of a
        dropped run delivered to a spawner that no longer waits for it."""
        parent, loser = self._joined_and_open(tmp_path)
        with EventLog(tmp_path / "log") as log:
            document = holding(targets("a", "s", join="any"))
            runner = runner_of(registry(document, leaf("a"), slow_leaf("s")), log)
            assert close_run(log, loser, target="s", status="ok", reason=None)
            assert runner._children.done_payload(loser, parent) is None
            runner.load()
            wait_children(runner)
            told = [
                event
                for event in log.read(parent)
                if event["type"] == "notice/send" and event.get("notice") == "call_done"
            ]
            assert len(told) == 1  # the winner's, from before
            runner.close()

    def test_a_quorum_is_met_by_that_many_and_drops_the_rest(
        self, tmp_path: Path
    ) -> None:
        """Kills: a quorum read as ``all`` or as ``any``."""
        llm = Parking("w2")
        document = targets("a", "s", "b", join={"quorum": 2})
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(
                registry(document, leaf("a"), slow_leaf("s"), leaf("b")), log, llm
            )
            first = runner.start("panel")
            result = final_of(runner, first)
            assert result.status is Status.OK
            assert [e["status"] for e in result.outputs["hits"]] == [
                "ok",
                "aborted",
                "ok",
            ]
            assert len(dropped_of(log, first.handle)) == 1
            llm.gate.set()
            wait_children(runner)
            runner.close()

    def test_a_quorum_that_can_no_longer_be_met_fails_without_waiting(
        self, tmp_path: Path
    ) -> None:
        """Kills: a state that waits for a slow run whose answer cannot change the outcome."""
        llm = Parking("w2")
        document = targets("bad", "s", join={"quorum": 2})
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(
                registry(document, leaf("bad", fail=True), slow_leaf("s")), log, llm
            )
            first = runner.start("panel")
            result = final_of(runner, first)  # while `s` is still parked
            assert result.status is Status.FAILED
            assert len(dropped_of(log, first.handle)) == 1
            llm.gate.set()
            wait_children(runner)
            runner.close()


class TestWhatIsTaken:
    def test_a_users_notice_of_the_same_name_and_handle_is_not_an_end(
        self, tmp_path: Path
    ) -> None:
        """Kills: a join that takes any ``call_done``: a sender could end a branch with the
        outcome of its choice."""
        llm = Gated()
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(registry(targets("s"), slow_leaf("s")), log, llm)
            first = runner.start("panel")
            child = next(iter(children_of(log, first.handle)))
            forged = {"handle": child, "status": "ok", "outputs": {"result": "forged"}}
            woke = runner.notify(first.handle, "call_done", forged, correlation=child)
            assert woke is None
            assert (
                runner.list_waiting()[first.handle]["reason"] is Reason.AWAITING_NOTICE
            )
            llm.gate.set()
            result = final_of(runner, first)
            assert result.outputs["hits"][0]["value"] == ok_value("s")
            wait_children(runner)
            runner.close()

    def test_the_end_of_another_run_is_not_an_end_of_a_branch(
        self, tmp_path: Path
    ) -> None:
        """Kills: a join that takes a run notice whatever its correlation."""
        llm = Gated()
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(registry(targets("s"), slow_leaf("s")), log, llm)
            first = runner.start("panel")
            other = {"handle": "other", "status": "ok"}
            woke = runner.notify(
                first.handle,
                "call_done",
                other,
                correlation="other",
                source=MessageSource.RUN,
            )
            assert woke is None
            assert not ended(log, first.handle)
            llm.gate.set()
            assert final_of(runner, first).status is Status.OK
            wait_children(runner)
            runner.close()


class _Dead(BaseException):
    """A settle that dies where it is."""


class _FakeRunner:
    """The duck type the engine calls: ``aspawn_all``; records what it was asked."""

    def __init__(self, *, dies: int = 0) -> None:
        self.dies = dies
        self.asked: list[list[dict[str, Any]]] = []

    async def aspawn_all(self, parent_handle, requests, *, context=None):
        self.asked.append([dict(request) for request in requests])
        if self.dies:
            self.dies -= 1
            raise _Dead
        return [None] * len(requests)


def _api(document: dict[str, Any], runner: Any, **kwargs: Any) -> API:
    kwargs.setdefault("targets", registry(document, leaf("a"), leaf("b")))
    return API.from_definition(
        copy.deepcopy(document["body"]["fsm"]),
        llm_interface=ScriptedLLM(default_response="r"),
        context=None if runner is None else RunContext(runner=runner),
        **kwargs,
    )


def _record(api: API, cid: str) -> dict[str, Any]:
    frame = api.conversation_stacks[cid][0].conversation_id
    raw = api.fsm_manager.copy_raw_context_data(frame)
    assert raw is not None
    return raw["parallel_result"]


class TestTheDecision:
    def test_a_settle_that_died_asks_again_for_the_same_runs(self) -> None:
        """Kills: handles minted after the runs were asked for (a retry would start every
        branch twice)."""
        runner = _FakeRunner(dies=1)
        api = _api(targets("a", "b"), runner)
        cid, _ = api.start_conversation()
        with pytest.raises(_Dead):
            api.advance(cid)
        handles = _record(api, cid)["handles"]
        assert len(set(handles)) == 2
        api.advance(cid)
        first, second = runner.asked
        assert [r["handle"] for r in first] == handles
        assert [r["handle"] for r in second] == handles
        assert _record(api, cid)["joined"] == {}
        assert api.get_suspension(cid) is Reason.AWAITING_NOTICE

    def test_a_run_with_no_runner_fails_push_failed_and_takes_on_failure(self) -> None:
        """Kills: a fan-out of runs hosted by the engine itself, a record left running."""
        api = _api(targets("a"), None)
        cid, _ = api.start_conversation()
        api.advance(cid)
        api.advance(cid)
        assert _record(api, cid)["reason"] == "push_failed"
        assert api.get_current_state(cid) == "failed"

    def test_tools_and_runs_in_one_state_start_and_run_nothing(self) -> None:
        """Kills: a mixed fan-out that runs the tool and waits for the run, or the reverse."""
        called: list[str] = []
        tools = ToolRegistry()

        def ping() -> str:
            """Ping."""
            called.append("ping")
            return "pong"

        tools.register_function(ping, name="ping", description="ping")
        runner = _FakeRunner()
        api = _api(targets("ping", "a"), runner, tools=tools)
        cid, _ = api.start_conversation()
        api.advance(cid)
        assert _record(api, cid)["reason"] == "push_failed"
        assert runner.asked == [] and called == []

    def test_a_branch_of_tools_alone_never_asks_the_runner(self) -> None:
        """Kills: a tool fan-out routed through the run path."""
        tools = ToolRegistry()

        def ping() -> str:
            """Ping."""
            return "pong"

        tools.register_function(ping, name="ping", description="ping")
        runner = _FakeRunner()
        api = _api(targets("ping"), runner, tools=tools)
        cid, _ = api.start_conversation()
        api.advance(cid)
        record = _record(api, cid)
        assert record["status"] == "ok" and "handles" not in record
        assert runner.asked == []

    def test_a_spent_run_ledger_fails_the_branch_it_refused(
        self, tmp_path: Path
    ) -> None:
        """Kills: a ``max_runs`` refusal of one branch failing the branches that started."""
        document = targets("a", "b", join="any")
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(
                registry(document, leaf("a"), leaf("b")),
                log,
                budget=RunBudget(max_runs=1),
            )
            result = final_of(runner, runner.start("panel"))
            wait_children(runner)
            runner.close()
        assert result.status is Status.OK
        assert result.outputs["hits"][1] == {
            "status": "failed",
            "reason": "budget_spent",
            "value": None,
            "shared_budget": "runs",
        }


# --------------------------------------------------------------------------------------
def graph_branch(result: str, **branch: Any) -> dict[str, Any]:
    return {"graph": {"fsm": leaf_fsm(result), "outputs": ["result"]}, **branch}


class TestInlineGraphs:
    def test_an_inline_graph_runs_and_returns_its_outputs(self, tmp_path: Path) -> None:
        """Kills: a branch that needs a registry id, outputs that are not declared."""
        document = fan({"branches": [graph_branch("inside"), {"target": "a"}]})
        result = run_to_end(tmp_path, document, leaf("a"))
        assert [e["value"] for e in result.outputs["hits"]] == [
            ok_value("inside"),
            ok_value("a"),
        ]

    def test_its_start_names_the_place_it_was_read_from_and_no_graph(
        self, tmp_path: Path
    ) -> None:
        """Kills: the graph stored on the child's ``run/start`` (a restart would run what the log
        says instead of what the document says)."""
        document = fan({"branches": [graph_branch("inside")]})
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(registry(document), log)
            first = runner.start("panel")
            final_of(runner, first)
            wait_children(runner)
            (start,) = children_of(log, first.handle).values()
            assert start["site"] == {"state": "fan", "branch": 0}
            assert start["target"].startswith("graph.")
            assert "fsm" not in start and "graph" not in start
            runner.close()

    def test_an_inline_graph_applies_the_private_tools_of_its_document(
        self, tmp_path: Path
    ) -> None:
        """Kills: an inline graph built without its document's own primitives."""
        tools = ToolRegistry()

        def stamp() -> str:
            """Stamp."""
            return "private"

        tools.register_function(stamp, name="stamp", description="stamp")
        inner = kc._fsm(
            "Inner",
            "work",
            kc._state(
                "work",
                call={
                    "target": "stamp",
                    "returns": {"result": "value"},
                    "on_failure": "no",
                },
                transitions=[
                    kc._go(
                        "yes",
                        priority=1,
                        conditions=kc._when(
                            "call_result", {"==": [{"var": "call_result.status"}, "ok"]}
                        ),
                    ),
                    kc._go(
                        "no",
                        priority=2,
                        conditions=kc._when(
                            "call_result",
                            {
                                "in": [
                                    {"var": "call_result.status"},
                                    ["failed", "aborted"],
                                ]
                            },
                        ),
                    ),
                ],
            ),
            kc._state("yes", response_instructions="Yes."),
            kc._state("no", response_instructions="No.", result={"status": "failed"}),
        )
        document = fan({"branches": [{"graph": {"fsm": inner, "outputs": ["result"]}}]})
        reg = ExecutableRegistry()
        reg.register(
            GraphExecutable(ExecutableEnvelope.model_validate(document), tools=tools)
        )
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(reg, log)
            result = final_of(runner, runner.start("panel"))
            wait_children(runner)
            runner.close()
        assert result.outputs["hits"][0]["value"] == ok_value("private")


# --------------------------------------------------------------------------------------
# roles
# --------------------------------------------------------------------------------------
def solo(ident: str = "solo") -> dict[str, Any]:
    """A run that speaks once and ends: one model request."""
    fsm = kc._fsm("Solo", "only", kc._state("only", response_instructions="Speak."))
    return envelope(ident, fsm)


def served(
    catalog: RoleCatalog, document: dict[str, Any], *others: dict[str, Any]
) -> ExecutableRegistry:
    """A registry whose *document* runs under *catalog*."""
    reg = registry(*others)
    reg.register(
        GraphExecutable(ExecutableEnvelope.model_validate(document), roles=catalog)
    )
    return reg


def _texts(llm: ScriptedLLM) -> list[str]:
    return [
        json.dumps(request.model_dump(mode="json"))
        for name, request in llm.call_history
        if name == "generate_response"
    ]


class TestARolePerBranch:
    def test_a_panel_of_three_asks_each_connection_once_with_its_own_persona(
        self, tmp_path: Path
    ) -> None:
        """Kills: a branch role that is dropped, one role for every branch, a connection
        resolved in the child's own (empty) catalog."""
        connections = {
            f"c{n}": ScriptedLLM(default_response=f"from {n}") for n in "123"
        }
        roles = {f"r{n}": {"model": f"c{n}", "persona": f"PERSONA-{n}"} for n in "123"}
        document = fan(
            {
                "branches": [{"target": "solo", "role": f"r{n}"} for n in "123"],
            },
            roles=roles,
        )
        base = ScriptedLLM(default_response="base")
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(
                served(RoleCatalog(connections), document, solo()), log, base
            )
            first = runner.start("panel")
            result = final_of(runner, first)
            wait_children(runner)
            buckets: dict[str, int] = {}
            for child in children_of(log, first.handle):
                for role, counts in usage_by_role(log.read(child)).items():
                    buckets[role] = buckets.get(role, 0) + counts.calls
            runner.close()
        assert result.status is Status.OK
        for n in "123":
            (request,) = _texts(connections[f"c{n}"])
            assert f"PERSONA-{n}" in request
            assert sum(f"PERSONA-{other}" in request for other in "123") == 1
        assert buckets == {"r1": 1, "r2": 1, "r3": 1}
        assert not any("PERSONA" in text for text in _texts(base))

    def test_an_inline_graph_wears_the_role_of_its_branch(self, tmp_path: Path) -> None:
        """Kills: a role read only for registry targets."""
        branch = graph_branch("x", role="r")
        document = fan({"branches": [branch]}, roles={"r": {"persona": "A-PIRATE"}})
        llm = Gated(block=None)
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(served(RoleCatalog(), document), log, llm)
            final_of(runner, runner.start("panel"))
            wait_children(runner)
            runner.close()
        spoken = [t for t in _texts(llm) if "A-PIRATE" in t]
        assert len(spoken) == 3  # the three speaking states of the inline graph

    def test_the_role_of_a_branch_narrows_the_tools_of_its_run(
        self, tmp_path: Path
    ) -> None:
        """Kills: a role whose ``tools`` are not handed to the spawned run (a wider run)."""
        called: list[str] = []
        tools = ToolRegistry()

        def ping() -> str:
            """Ping."""
            called.append("ping")
            return "pong"

        tools.register_function(ping, name="ping", description="ping")
        worker_fsm = kc._fsm(
            "Pinger",
            "work",
            kc._state(
                "work",
                call={"target": "ping", "on_failure": "no"},
                transitions=[
                    kc._go(
                        "yes",
                        priority=1,
                        conditions=kc._when(
                            "call_result", {"==": [{"var": "call_result.status"}, "ok"]}
                        ),
                    ),
                    kc._go(
                        "no",
                        priority=2,
                        conditions=kc._when(
                            "call_result",
                            {
                                "in": [
                                    {"var": "call_result.status"},
                                    ["failed", "aborted"],
                                ]
                            },
                        ),
                    ),
                ],
            ),
            kc._state("yes", response_instructions="Yes."),
            kc._state("no", response_instructions="No.", result={"status": "failed"}),
        )
        for listed, expected in ((["ping"], "ok"), ([], "failed")):
            called.clear()
            document = fan(
                {"branches": [{"target": "pinger", "role": "r"}]},
                roles={"r": {"tools": listed}},
            )
            state = document["body"]["fsm"]["states"]["failed"]
            del state["result"]
            reg = served(
                RoleCatalog(tools=tools), document, envelope("pinger", worker_fsm)
            )
            with EventLog(tmp_path / f"log-{expected}") as log:
                runner = runner_of(reg, log, tools=tools)
                result = final_of(runner, runner.start("panel"))
                wait_children(runner)
                runner.close()
            assert result.outputs["hits"][0]["status"] == expected
            assert called == (["ping"] if listed else [])

    def test_a_role_on_a_spawning_call_is_the_role_of_the_child_run(
        self, tmp_path: Path
    ) -> None:
        """Kills: a role on a ``spawn`` call refused at construction, or served to nobody."""
        document = boss(target="solo")
        fsm = document["body"]["fsm"]
        fsm["roles"] = {"r": {"model": "c", "persona": "THE-CLERK"}}
        fsm["states"]["launch"]["role"] = "r"
        conn = ScriptedLLM(default_response="from c")
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(served(RoleCatalog({"c": conn}), document, solo()), log)
            first = runner.start("boss")
            wait_children(runner)
            runner.close()
        assert first.handle is not None
        (request,) = _texts(conn)
        assert "THE-CLERK" in request

    def test_a_run_spawned_by_a_run_that_wears_a_role_wears_it_too(
        self, tmp_path: Path
    ) -> None:
        """Kills: a grandchild that sheds the role (and with it the narrowing and the approvers)
        of the run that spawned it."""
        middle = fan({"branches": [{"target": "solo"}]}, ident="middle")
        document = fan(
            {"branches": [{"target": "middle", "role": "r"}]},
            roles={"r": {"model": "c", "persona": "THE-ELDER"}},
        )
        conn = ScriptedLLM(default_response="from c")
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(
                served(RoleCatalog({"c": conn}), document, middle, solo()), log
            )
            result = final_of(runner, runner.start("panel"))
            wait_children(runner)
            runner.close()
        assert result.status is Status.OK
        texts = _texts(conn)
        assert texts and all("THE-ELDER" in text for text in texts)
        assert any("Speak." in text for text in texts)  # the grandchild's own reply

    def test_the_time_limit_of_a_role_only_makes_the_run_shorter(self) -> None:
        """Kills: a role budget that widens the Runner's own, or is not applied."""
        from fsm_llm.engine.roles import AmbientRole

        site = {"state": "fan", "branch": 0}
        for own, role, expected in (
            (5.0, 60.0, 5.0),
            (5.0, 2.0, 2.0),
            (None, 7.0, 7.0),
        ):
            worn = Spawns._worn(
                RunContext(max_seconds=own), site, AmbientRole("r", max_seconds=role)
            )
            assert worn.max_seconds == expected


# --------------------------------------------------------------------------------------
class TestARestart:
    def _stop_mid_run(self, tmp_path: Path, document: dict[str, Any], reg: Any) -> str:
        llm = Gated()
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(reg, log, llm)
            first = runner.start("panel")
            assert first.status is Status.RUNNING
            assert llm.entered.wait(BOUND)
            runner._children.stop_hosts()
            llm.gate.set()
            wait_children(runner)
            runner.close()
            for child in children_of(log, first.handle):
                assert not ended(log, child)
        assert first.handle is not None
        return first.handle

    def test_open_runs_are_resumed_and_the_state_joins_them(
        self, tmp_path: Path
    ) -> None:
        """Kills: a fan-out that ends ``run_lost`` after a restart, a parent no load indexes, an
        end delivered to nobody."""
        document = targets("s", "t")
        reg = registry(document, slow_leaf("s"), slow_leaf("t"))
        parent = self._stop_mid_run(tmp_path, document, reg)
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(reg, log, Gated(block=None))
            report = runner.load()
            assert parent in report["loaded"] and not report["failed"]
            wait_children(runner)
            deadline = time.monotonic() + BOUND
            while not ended(log, parent) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ended(log, parent)
            result = runner.take_result(parent)
            runner.close()
        assert result is not None and result.status is Status.OK
        assert [e["value"] for e in result.outputs["hits"]] == [
            ok_value("s"),
            ok_value("t"),
        ]

    def test_a_resumed_inline_graph_wears_its_role_again(self, tmp_path: Path) -> None:
        """Kills: a role (or a graph) derived only at the spawn: after a restart the run would
        speak with no persona, or not be resumed at all."""
        inner = slow_leaf("inside")["body"]["fsm"]
        document = fan(
            {
                "branches": [
                    {"graph": {"fsm": inner, "outputs": ["result"]}, "role": "r"}
                ]
            },
            roles={"r": {"persona": "A-PIRATE"}},
        )
        reg = served(RoleCatalog(), document)
        parent = self._stop_mid_run(tmp_path, document, reg)
        fresh = Gated(block=None)
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(reg, log, fresh)
            assert not runner.load()["failed"]
            wait_children(runner)
            deadline = time.monotonic() + BOUND
            while not ended(log, parent) and time.monotonic() < deadline:
                time.sleep(0.02)
            result = runner.take_result(parent)
            runner.close()
        assert result is not None and result.status is Status.OK
        resumed = [t for t in _texts(fresh) if "Done." in t]
        assert resumed and all("A-PIRATE" in text for text in resumed)

    def test_a_run_whose_role_the_host_no_longer_serves_is_not_resumed(
        self, tmp_path: Path
    ) -> None:
        """Kills: a resume that goes on without the role it cannot derive (a wider run)."""
        conn = Gated()
        inner = slow_leaf("inside")["body"]["fsm"]
        document = fan(
            {
                "branches": [
                    {"graph": {"fsm": inner, "outputs": ["result"]}, "role": "r"}
                ]
            },
            roles={"r": {"model": "c"}},
        )
        reg = served(RoleCatalog({"c": conn}), document)
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(reg, log)
            first = runner.start("panel")
            assert conn.entered.wait(BOUND)
            runner._children.stop_hosts()
            conn.gate.set()
            wait_children(runner)
            runner.close()
            (child,) = children_of(log, first.handle)
        bare = ExecutableRegistry()
        bare.register(GraphExecutable(ExecutableEnvelope.model_validate(document)))
        fresh = ScriptedLLM(default_response="r")
        with EventLog(tmp_path / "log") as log:
            runner = runner_of(bare, log, fresh)
            report = runner.load()
            wait_children(runner)
            runner.close()
        assert child in report["failed"]
        assert fresh.call_history == []


# --------------------------------------------------------------------------------------
# the definition
# --------------------------------------------------------------------------------------
def _fsm_with(branches: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    fsm = fan({"branches": branches})["body"]["fsm"]
    fsm.update(extra)
    return fsm


class TestTheLoader:
    @pytest.mark.parametrize(
        "branch, message",
        [
            (
                {**graph_branch("x"), "target": "a"},
                "exactly one of target, choose or graph",
            ),
            ({}, "exactly one of target, choose or graph"),
            ({**graph_branch("x"), "inputs": "args"}, "list or a mapping"),
            (
                {"graph": {"fsm": {"name": "c"}, "outputs": []}},
                "the graph of parallel branch 0 does not load",
            ),
            (
                {"graph": {"fsm": leaf_fsm("x"), "outputs": ["_secret"]}},
                "parallel graph outputs",
            ),
            (
                {"graph": {"fsm": leaf_fsm("x"), "origin": "me"}},
                "Extra inputs are not permitted",
            ),
            ({"target": "a", "role": "nobody"}, "role 'nobody' is not defined"),
        ],
        ids=["two", "none", "string-inputs", "no-load", "outputs", "extra", "role"],
    )
    def test_a_branch_the_loader_refuses(
        self, branch: dict[str, Any], message: str
    ) -> None:
        """Kills: a branch with two targets, an inline graph no one checked until it ran, a role
        name nobody defines."""
        with pytest.raises(ValueError, match=message):
            FSMDefinition(**_fsm_with([branch]))

    def test_a_branch_role_takes_the_fields_of_a_call_role(self) -> None:
        """Kills: a ``context_scope`` accepted on a branch role and served by nobody."""
        roles = {"r": {"context_scope": {"read_keys": ["a"]}}}
        with pytest.raises(ValueError, match="which a branch does not take"):
            FSMDefinition(**_fsm_with([{"target": "a", "role": "r"}], roles=roles))

    def test_the_role_of_a_map_is_judged_too(self) -> None:
        """Kills: a loader rule that walks ``branches`` alone."""
        fsm = fan({"map": {"over": "xs", "target": "a", "role": "ghost"}})["body"][
            "fsm"
        ]
        with pytest.raises(ValueError, match="the map: role 'ghost' is not defined"):
            FSMDefinition(**fsm)

    def test_a_role_only_a_branch_wears_is_not_reported_unused(self) -> None:
        """Kills: an ``unused-role`` rule that reads ``State.role`` alone (a repair would delete
        the role the branch wears)."""
        fsm = _fsm_with([{"target": "a", "role": "r"}], roles={"r": {"persona": "p"}})
        codes = [finding.code for finding in check_fsm(fsm).findings]
        assert "unused-role" not in codes

    def test_a_parallel_without_the_new_fields_keeps_its_fsm_id(self) -> None:
        """Pinned on the parent commit. Kills: a new field with a default that is dumped."""
        fsm = _fsm_with([{"target": "a"}, {"target": "b", "inputs": ["topic"]}])
        assert fsm_id_of(FSMDefinition(**fsm)) == "fsm_Panel_059f0a57"
