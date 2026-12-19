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

from fsm_llm import API, RoleCatalog
from fsm_llm.constants import RUN_UNTRUSTED_LABEL
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.engine.context import RunBudget, RunContext
from fsm_llm.engine.executables import ExecutableRegistry, GraphExecutable, Runner
from fsm_llm.engine.executables.runner_sites import Spawns
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.runtime.usage import usage_by_role
from fsm_llm.testing import ScriptedLLM
from fsm_llm.testing.doubles import state_in_prompt
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.spawn_support import (
    BOUND,
    Gated,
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
    def test_a_run_with_no_runner_fails_push_failed_and_takes_on_failure(self) -> None:
        """Kills: a fan-out of runs hosted by the engine itself, a record left running."""
        api = _api(targets("a"), None)
        cid, _ = api.start_conversation()
        api.advance(cid)
        api.advance(cid)
        assert _record(api, cid)["reason"] == "push_failed"
        assert api.get_current_state(cid) == "failed"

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
