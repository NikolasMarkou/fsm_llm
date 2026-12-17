"""The exit criteria of One Graph Phase 3 and Phase 3B (``docs/2026_one_graph.md``), each as a test.

Where each bullet of the two "Exit, each as a test" lists is pinned. A bullet with no landed test,
or with one that covers only half of it, has its test in this file.

Phase 3:

- An agent calls a workflow that fans out to two agents, waits for a notice and returns, and
  survives a process restart at the wait: ``TestAnAgentCallsAWorkflow`` (here).
- A parent conversation answers two user messages while a spawned agent runs, then joins it and
  reads its returns: ``test_runner_spawn.py``, ``TestTheEndToEndRun``. The same after a restart in
  the middle: ``TestARestartBetweenTwoMessages`` (here).
- One published notice wakes two waiting runs; a notice sent before its ``wait`` is consumed on
  arrival: ``test_runner.py``, the two ``test_phase3_exit_*`` rows.
- A sync caller of a two-branch ``parallel`` over slow test doubles finishes in about the time of
  one branch: for branches that are runs ``test_parallel_spawned.py``, for branches that are
  tools ``TestASyncParallelOfTools`` (here).
- A workflow declared with dependency waves runs its independent steps in one wave:
  ``TestOneWave`` (here: the two steps must be running at the same moment).
- A panel of three branches, each wearing a role on its own scripted connection, records one
  request per connection and one usage bucket per role: ``test_parallel_spawned.py``,
  ``test_a_panel_of_three_asks_each_connection_once_with_its_own_persona``.
- No ``ThreadPoolExecutor`` in ``agents``; no module under ``src`` names ``BaseAgent``,
  ``RunHost`` or ``serves_roles``; ``workflows`` holds only the builder: ``TestWhatIsGone`` (here).

Phase 3B:

- A swarm of three members with a role each, two handoffs, one request per connection; a handoff
  past ``max_handoffs``; an unknown member; the two run facts in the team memory and in no prompt:
  ``test_fsm_llm_agents/test_swarm_template.py``, ``TestMembersWearRoles``, ``TestHowItEnds`` and
  ``TestTheTwoRunFacts``.
- A ``handoff_context`` that names a run output or an internal key reaches the next member without
  it: ``test_fsm_llm_agents/test_swarm_template.py``,
  ``test_a_handoff_context_loses_run_outputs_and_internal_keys``.
- ``agents.team``: three members, five entries, none taken twice, one ``wait``, a restart while
  two members still run: ``test_fsm_llm_agents/test_team_template.py``, ``TestTheTeamRuns``.
- A ``parallel`` with ``join: any`` cancels its two losers, and both are recorded
  ``aborted/cancelled``: ``TestTwoLosers`` (here, for runs and for tools).
- A member's ``team_notify`` to a peer's approval wait is refused and logged, and so is one to a
  peer that waits for its user's message: ``test_team_primitives.py``, ``TestWhoIsNotToBeAnswered``.
- A ``team_recall`` of another member's text is labelled in the next request, and ``check_fsm``
  reports ``role-taint``: ``test_team_primitives.py``,
  ``test_the_recall_is_labelled_in_the_next_model_request`` and
  ``test_recall_into_a_role_with_a_side_effecting_tool_is_a_taint_note``.
- One child more than ``max_runs``, or one level deeper than the depth cap, ends the state
  ``failed`` and takes ``on_failure``: ``test_runner_spawn.py``,
  ``test_a_run_over_max_runs_ends_failed_budget_spent_and_takes_on_failure`` and
  ``test_a_run_at_the_depth_cap_refuses_a_spawn``.
- A model-written graph that calls ``team_publish`` without the allow-list entry is refused by the
  gate: ``test_call_eval_refusals.py``,
  ``test_team_publish_without_the_allow_list_entry_is_refused``.

Offline: scripted interfaces, a real event log in ``tmp_path``, no model and no network.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.constants import RUN_UNTRUSTED_LABEL
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.core.results import RunResult
from fsm_llm.engine.executables import Runner
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.testing import ScriptedLLM
from fsm_llm.testing.doubles import state_in_prompt
from fsm_llm.tools import ToolRegistry
from fsm_llm.workflows import Workflow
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
    worker,
)

REPO = Path(__file__).resolve().parents[2]


def _status_edges(key: str, then: str) -> list[dict[str, Any]]:
    """The two edges of a form state: *then* on ``ok``, ``broken`` on a failure."""
    status = {"var": f"{key}.status"}
    return [
        kc._go(then, priority=1, conditions=kc._when(key, {"==": [status, "ok"]})),
        kc._go(
            "broken",
            priority=2,
            conditions=kc._when(key, {"in": [status, ["failed", "aborted"]]}),
        ),
    ]


def _silent(state_id: str, **fields: Any) -> dict[str, Any]:
    return kc._state(state_id, response_instructions="", **fields)


def _broken() -> dict[str, Any]:
    return _silent("broken", result={"status": "failed"})


def _until(condition: Callable[[], Any], what: str) -> None:
    deadline = time.monotonic() + BOUND
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def _children(log: EventLog, parent: str) -> dict[str, str]:
    """``{target: handle}`` of the runs the log holds as children of *parent*."""
    found: dict[str, str] = {}
    for handle in log.conversation_ids():
        start = run_marks(log.read(handle))[0]
        if start is not None and start.get("parent") == parent:
            found[str(start["target"])] = handle
    return found


def _finish(runner: Runner, handle: str) -> RunResult:
    """Drive the run *handle* to its end and return its final result: a leg a delivery gave it is
    kept for ``take_result``, and a delivery that found it busy is retried at a touch."""
    final: list[RunResult] = []

    def done() -> bool:
        result = runner.take_result(handle)
        if result is None and handle in runner.list_waiting():
            try:
                result = runner.resume(handle)
            except ExecutableError:
                return False  # a delivery ended it between the read and the resume
        if result is None or result.status is Status.RUNNING:
            return False
        final.append(result)
        return True

    _until(done, f"run {handle} to end")
    return final[0]


# --------------------------------------------------------------------------------------
# Phase 3
# --------------------------------------------------------------------------------------
def _analyst(name: str) -> dict[str, Any]:
    """One of the two agents of the fan-out: it speaks once and returns a finding."""
    fsm = kc._fsm(
        name,
        "look",
        kc._state("look", response_instructions="Look.", transitions=[kc._go("fin")]),
        _silent("fin", set={"finding": f"found by {name}"}),
    )
    return envelope(name, fsm, outputs=("finding",))


def _workflow() -> dict[str, Any]:
    """Fan out to two agents, wait for ``approve``, return what both found and who approved."""
    fsm = kc._fsm(
        "Flow",
        "fan",
        _silent(
            "fan",
            parallel={
                "branches": [{"target": "left"}, {"target": "right"}],
                "returns": {"findings": "value"},
                "on_failure": "broken",
            },
            transitions=_status_edges("parallel_result", "hold"),
        ),
        _silent(
            "hold",
            wait={
                "notice": "approve",
                "returns": {"approved_by": "value.by"},
                "on_failure": "broken",
            },
            transitions=_status_edges("wait_result", "fin"),
        ),
        _silent("fin"),
        _broken(),
    )
    return envelope("review", fsm, outputs=("findings", "approved_by"))


def _agent() -> dict[str, Any]:
    """The agent that calls the workflow and reads its returns."""
    fsm = kc._fsm(
        "Agent",
        "launch",
        _silent(
            "launch",
            call={
                "target": "review",
                "spawn": True,
                "handle_key": "child",
                "on_failure": "broken",
            },
            transitions=_status_edges("call_result", "join"),
        ),
        _silent(
            "join",
            wait={
                "notice": "call_done",
                "correlation_key": "child",
                "returns": {"report": "value.outputs"},
                "on_failure": "broken",
            },
            transitions=_status_edges("wait_result", "fin"),
        ),
        _silent("fin"),
        _broken(),
        handler_only_keys=["child"],
    )
    return envelope("agent", fsm, outputs=("report",))


class TestAnAgentCallsAWorkflow:
    def test_it_fans_out_waits_survives_a_restart_at_the_wait_and_returns(
        self, tmp_path: Path
    ) -> None:
        documents = (_agent(), _workflow(), _analyst("left"), _analyst("right"))
        first_llm = ScriptedLLM(default_response="looked")
        with EventLog(tmp_path) as log:
            runner = runner_of(registry(*documents), log, first_llm)
            root = runner.start("agent").handle
            assert root is not None
            _until(lambda: "review" in _children(log, root), "the workflow to start")
            flow = _children(log, root)["review"]
            _until(
                lambda: (
                    not runner._table.hosts
                    and runner.list_waiting().get(flow, {}).get("notice") == "approve"
                ),
                "the workflow to reach its wait",
            )
            analysts = _children(log, flow)
            assert sorted(analysts) == ["left", "right"]
            assert all(ended(log, handle) for handle in analysts.values())
            assert not ended(log, flow) and not ended(log, root)
            runner.close()

        # the process is gone: a new log object and a new Runner over the same directory
        second_llm = ScriptedLLM(default_response="never asked")
        with EventLog(tmp_path) as log:
            runner = runner_of(registry(*documents), log, second_llm)
            assert {root, flow} <= set(runner.load()["loaded"])
            waiting = runner.list_waiting()
            assert waiting[flow]["reason"] is Reason.AWAITING_NOTICE
            assert waiting[flow]["notice"] == "approve"
            runner.notify(flow, "approve", {"by": "ann"})
            wait_children(runner)
            final = _finish(runner, root)
            runner.close()
        assert final.status is Status.OK
        report = final.outputs["report"]

        assert report["approved_by"] == f"{RUN_UNTRUSTED_LABEL} ann"
        findings = report["findings"]
        assert [entry["status"].endswith("ok") for entry in findings] == [True, True]
        text = str(findings)
        assert "found by left" in text and "found by right" in text
        assert second_llm.call_history == []  # nothing before the wait was done again


class TestARestartBetweenTwoMessages:
    def test_two_messages_are_answered_one_on_each_side_of_the_restart(
        self, tmp_path: Path
    ) -> None:
        def chats(llm: ScriptedLLM) -> int:
            return sum(
                state_in_prompt(request.system_prompt) == "chat"
                for request in llm.calls("generate_response")
            )

        documents = (worker(), boss())
        before = Gated(block="w2")
        with EventLog(tmp_path) as log:
            runner = runner_of(registry(*documents), log, before)
            parent = runner.start("boss").handle
            assert parent is not None and before.entered.wait(BOUND)
            (child,) = _children(log, parent).values()
            leg = runner.resume(parent, message="hello")
            assert (leg.status, leg.reason) == (Status.RUNNING, Reason.NEEDS_USER_INPUT)
            assert chats(before) >= 1 and not ended(log, child)
            # the host goes down with the child mid-run: close() sets its token, the parked
            # reply comes back and the child stops between its steps
            opener = threading.Timer(0.5, before.gate.set)
            opener.start()
            runner.close()
            opener.join()
            assert not ended(log, child) and not ended(log, parent)

        after = Gated(block="fin")
        with EventLog(tmp_path) as log:
            runner = runner_of(registry(*documents), log, after)
            assert {parent, child} <= set(runner.load()["loaded"])
            assert after.entered.wait(
                BOUND
            )  # the child runs again, parked in its last reply
            said = chats(after)
            leg = runner.resume(parent, message="how are you")
            assert (leg.status, leg.reason) == (Status.RUNNING, Reason.NEEDS_USER_INPUT)
            assert chats(after) > said and not ended(log, child)

            after.gate.set()
            wait_children(runner)
            assert ended(log, child)
            final = runner.resume(parent, message="go")
            runner.close()
        assert final.status is Status.OK
        assert final.outputs == {
            "worker_out": {"result": f"{RUN_UNTRUSTED_LABEL} child-done"}
        }


class TestASyncParallelOfTools:
    SECONDS = 0.6

    def _took(self, count: int) -> float:
        tools = ToolRegistry()

        def nap() -> str:
            """Sleep."""
            time.sleep(self.SECONDS)
            return "rested"

        names = [f"nap_{n}" for n in range(count)]
        for name in names:
            tools.register_function(nap, name=name, description=name)
        fsm = kc._fsm(
            "Naps",
            "fan",
            _silent(
                "fan",
                parallel={
                    "branches": [{"target": name} for name in names],
                    "on_failure": "broken",
                },
                transitions=_status_edges("parallel_result", "fin"),
            ),
            _silent("fin"),
            _broken(),
        )
        api = API.from_definition(fsm, llm_interface=ScriptedLLM(), tools=tools)
        try:
            began = time.monotonic()
            conversation_id, _ = api.start_conversation()
            api.run_until_terminal(conversation_id, max_steps=6)
            took = time.monotonic() - began
            assert api.get_current_state(conversation_id) == "fin"
        finally:
            api.close()
        return took

    def test_two_slow_branches_take_about_the_time_of_one(self) -> None:
        one = self._took(1)
        two = self._took(2)
        # the slack is one tick of the Windows clock, which measured a 0.6 s sleep as 0.594
        assert one >= self.SECONDS - 0.05
        assert two < 1.5 * one


class TestOneWave:
    def test_the_independent_steps_run_at_the_same_moment(self) -> None:
        both = threading.Barrier(2, timeout=10)

        def left() -> dict[str, Any]:
            both.wait()  # breaks, and fails the step, unless `right` is running too
            return {"x": 1}

        def right() -> dict[str, Any]:
            both.wait()
            return {"y": 2}

        flow = (
            Workflow("waves")
            .step("left", left, gives=["x"])
            .step("right", right, gives=["y"])
            .step(
                "sum",
                lambda x, y: {"z": x + y},
                takes=["x", "y"],
                gives=["z"],
                after=["left", "right"],
            )
        )
        result = flow.run()
        assert result.status is Status.OK
        assert result.outputs["z"] == 3


class TestWhatIsGone:
    SRC = REPO / "src" / "fsm_llm"

    def test_no_thread_pool_in_agents(self) -> None:
        named = [
            path.relative_to(self.SRC).as_posix()
            for path in (self.SRC / "agents").rglob("*.py")
            if "ThreadPoolExecutor" in path.read_text(encoding="utf-8")
        ]
        assert named == []

    @pytest.mark.parametrize("name", ["BaseAgent", "RunHost", "serves_roles"])
    def test_no_module_under_src_names_it(self, name: str) -> None:
        word = re.compile(rf"\b{name}\b")
        named = [
            path.relative_to(self.SRC).as_posix()
            for path in self.SRC.rglob("*.py")
            if word.search(path.read_text(encoding="utf-8"))
        ]
        assert named == []

    def test_workflows_holds_only_the_builder(self) -> None:
        modules = {path.name for path in (self.SRC / "workflows").rglob("*.py")}
        assert modules == {
            "__init__.py",
            "__version__.py",
            "builder.py",
            "exceptions.py",
        }


# --------------------------------------------------------------------------------------
# Phase 3B
# --------------------------------------------------------------------------------------
_LOSER = {"status": "aborted", "reason": "cancelled", "value": None}


class TestTwoLosers:
    def test_of_runs(self, tmp_path: Path) -> None:
        fast = kc._fsm(
            "Fast",
            "f1",
            kc._state("f1", response_instructions="Fast.", transitions=[kc._go("fin")]),
            _silent("fin", set={"result": "first"}),
        )
        fsm = kc._fsm(
            "Race",
            "fan",
            _silent(
                "fan",
                parallel={
                    "branches": [
                        {"target": "fast"},
                        {"target": "slow_one"},
                        {"target": "slow_two"},
                    ],
                    "join": "any",
                    "returns": {"hits": "value"},
                    "on_failure": "broken",
                },
                transitions=_status_edges("parallel_result", "fin"),
            ),
            _silent("fin"),
            _broken(),
        )
        reg = registry(
            envelope("race", fsm, outputs=("hits",)),
            envelope("fast", fast, outputs=("result",)),
            worker("slow_one"),
            worker("slow_two"),
        )
        llm = Gated()  # parks the reply of `w2`, which only the two slow runs have
        with EventLog(tmp_path) as log:
            runner = runner_of(reg, log, llm)
            first = runner.start("race")
            root = first.handle
            assert root is not None
            # the join may be decided within the start itself: the first run is quick
            final = (
                first if first.status is not Status.RUNNING else _finish(runner, root)
            )
            assert final.status is Status.OK
            hits = final.outputs["hits"]
            slow = [
                handle
                for target, handle in _children(log, root).items()
                if target.startswith("slow")
            ]
            assert len(slow) == 2
            llm.gate.set()
            wait_children(runner)
            # neither finished: each stopped between its steps and was closed, because its
            # spawner has ended
            ends = [run_marks(log.read(handle))[1] for handle in slow]
            assert [(e["status"], e["reason"]) for e in ends] == [
                ("aborted", "cancelled"),
                ("aborted", "cancelled"),
            ]
            runner.close()
        assert [entry["status"] for entry in hits] == ["ok", "aborted", "aborted"]
        assert hits[1:] == [_LOSER, _LOSER]

    def test_of_tools(self) -> None:
        ran: list[str] = []
        tools = ToolRegistry()
        for name in ("first", "second", "third"):

            def body(name: str = name) -> str:
                ran.append(name)
                return name

            tools.register_function(body, name=name, description=name)
        fsm = kc._fsm(
            "Race",
            "fan",
            _silent(
                "fan",
                parallel={
                    "branches": [{"target": n} for n in ("first", "second", "third")],
                    "join": "any",
                    "max_concurrency": 1,
                    "returns": {"hits": "value"},
                    "on_failure": "broken",
                },
                transitions=_status_edges("parallel_result", "fin"),
            ),
            _silent("fin"),
            _broken(),
        )
        api = API.from_definition(fsm, llm_interface=ScriptedLLM(), tools=tools)
        try:
            conversation_id, _ = api.start_conversation()
            api.run_until_terminal(conversation_id, max_steps=6)
            hits = api.get_data(conversation_id)["hits"]
        finally:
            api.close()
        assert ran == ["first"]
        assert [entry["status"] for entry in hits] == ["ok", "aborted", "aborted"]
        assert [(e["status"], e["reason"]) for e in hits[1:]] == [
            ("aborted", "cancelled"),
            ("aborted", "cancelled"),
        ]
