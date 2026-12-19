"""The team primitives, the roster and the team memory (plan b437dce8 step 14, D-011, D-012).

``Runner(team=True)`` gives the runs of one tree (a started run and everything spawned from it) the
``team_*`` tools and one shared ``WorkingMemory`` kept in the event log. Every row runs the real
Runner on scripted doubles (no network, no model). Each row names the mutant it kills.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API, RoleCatalog
from fsm_llm.agents import create_aggregation_tools
from fsm_llm.constants import RUN_UNTRUSTED_LABEL
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.engine.api.team_memory import load_team_memory
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry, GraphExecutable, Runner
from fsm_llm.logging import logger
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolCall, ToolRegistry
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.spawn_support import (
    BOUND,
    Gated,
    chat_state,
    envelope,
    join_state,
    launch_state,
    registry,
    sends,
    wait_children,
    worker,
)

CALL = {"var": "call_result.status"}
TEAM = (
    "team_cancel",
    "team_claim",
    "team_forget",
    "team_list_memories",
    "team_notify",
    "team_publish",
    "team_recall",
    "team_remember",
    "team_status",
    "team_update_if",
)


# --------------------------------------------------------------------------------------
# documents
# --------------------------------------------------------------------------------------
def tool_state(
    state_id: str, target: str, inputs: Any, then: str, **returns: str
) -> dict[str, Any]:
    """A call state that applies the tool *target* and goes on to *then*."""
    call = {"target": target, "inputs": inputs, "on_failure": "failed"}
    if returns:
        call["returns"] = returns
    return kc._state(
        state_id,
        call=call,
        transitions=[
            kc._go(
                then,
                priority=1,
                conditions=kc._when("call_result", {"==": [CALL, "ok"]}),
            ),
            kc._go(
                "failed",
                priority=2,
                conditions=kc._when(
                    "call_result", {"in": [CALL, ["failed", "aborted"]]}
                ),
            ),
        ],
    )


def _endings() -> tuple[dict[str, Any], ...]:
    return (
        kc._state("done", response_instructions="Bye."),
        kc._state(
            "failed", response_instructions="Sorry.", result={"status": "failed"}
        ),
    )


def lead(ident: str = "lead", member: str = "scout") -> dict[str, Any]:
    """A root that spawns a held ``worker`` as *member*, waits for its user's ``go``, notifies the
    member by name and joins its end."""
    notify = tool_state(
        "tell",
        "team_notify",
        {"to": member, "notice": "go", "payload": {"var": "msg"}},
        "join",
        sent="value.sent",
    )
    chat = chat_state()
    chat["transitions"][0]["target_state"] = "tell"
    fsm = kc._fsm(
        "Lead",
        "launch",
        launch_state(**{"as": member}),
        chat,
        notify,
        join_state(),
        *_endings(),
        handler_only_keys=["child"],
    )
    return envelope(ident, fsm, inputs=("msg",), outputs=("worker_out", "sent"))


def idle(ident: str = "idle") -> dict[str, Any]:
    """A root that does nothing but wait for a notice nobody in a row sends."""
    fsm = kc._fsm(
        "Idle",
        "hold",
        kc._state(
            "hold",
            wait={"notice": "never", "on_failure": "failed"},
            transitions=[
                kc._go(
                    "done",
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
        ),
        *_endings(),
    )
    return envelope(ident, fsm)


def crew(ident: str = "crew", target: str = "worker", member: str = "scout") -> dict:
    """A root that spawns *target* as *member* and then waits for a notice nobody sends."""
    hold = idle()["body"]["fsm"]["states"]["hold"]
    launch = launch_state(target=target, **{"as": member})
    launch["transitions"][0]["target_state"] = "hold"
    fsm = kc._fsm(
        "Crew",
        "launch",
        launch,
        hold,
        *_endings(),
        handler_only_keys=["child"],
    )
    return envelope(ident, fsm)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def team_runner(
    reg: ExecutableRegistry, log: EventLog, llm: Any = None, **context: Any
) -> Runner:
    ctx = RunContext(
        llm_interface=llm or Gated(block=None), event_log=log, registry=reg, **context
    )
    return Runner(reg, context=ctx, team=True)


def tools_of(runner: Runner, handle: str) -> Any:
    """The tool source the run *handle* gets."""
    return runner._tree.context_for(runner._context, handle, None).tools


def use(runner: Runner, handle: str, name: str, **parameters: Any) -> Any:
    outcome = tools_of(runner, handle).execute(
        ToolCall(tool_name=name, parameters=parameters)
    )
    assert outcome.success, outcome.error
    return outcome.result


def members(runner: Runner, handle: str) -> dict[str, str]:
    return runner._board.roster(handle)


def until(condition: Any) -> None:
    deadline = time.monotonic() + BOUND
    while not condition():
        assert time.monotonic() < deadline, "the row's condition never held"
        time.sleep(0.02)


@pytest.fixture
def warnings_seen():
    seen: list[str] = []
    logger.enable("fsm_llm")
    sink = logger.add(lambda message: seen.append(str(message)), level="WARNING")
    yield seen
    logger.remove(sink)
    logger.disable("fsm_llm")


@pytest.fixture
def crewed(tmp_path: Path):
    """``(runner, log, root, scout)``: a root that spawned a held worker as ``scout``; both are
    open and idle, the worker waiting for the notice ``go``."""
    with EventLog(tmp_path / "log") as log:
        runner = team_runner(registry(crew(), worker(hold=True)), log)
        first = runner.start("crew")
        assert first.status is Status.RUNNING, first
        wait_children(runner)
        root = first.handle
        scout = members(runner, root)["scout"]
        yield runner, log, root, scout
        wait_children(runner)
        runner.close()


# --------------------------------------------------------------------------------------


class TestNotify:
    def test_a_name_outside_the_roster_is_refused_as_a_value(self, crewed: Any) -> None:
        """Kills: an unknown name raising, or reaching some run."""
        runner, log, root, scout = crewed
        answer = use(runner, root, "team_notify", to="stranger", notice="go")
        assert answer == {"sent": False, "reason": "unknown_member"}
        assert sends(log, scout, "go") == []

    def test_a_notice_no_wait_could_hold_is_invalid(self, crewed: Any) -> None:
        """Kills: a bad notice name reaching the receiver's inbox or raising."""
        runner, log, root, scout = crewed
        answer = use(runner, root, "team_notify", to="scout", notice="not a name!")
        assert answer == {"sent": False, "reason": "invalid"}
        assert [e for e in log.read(scout) if e["type"] == "notice/send"] == []


def _gated_member() -> tuple[ExecutableRegistry, ToolRegistry]:
    """A registry whose ``careful`` applies a flagged tool its approver leaves pending."""
    tools = ToolRegistry()

    def mail() -> str:
        """Mail."""
        return "sent"

    tools.register_function(
        mail, name="mail", description="mail", requires_approval=True
    )
    fsm = kc._fsm(
        "Careful",
        "start",
        kc._state("start", response_instructions="Start.", transitions=[kc._go("act")]),
        tool_state("act", "mail", [], "done"),
        *_endings(),
    )
    reg = registry(crew(target="careful"))
    reg.register(
        GraphExecutable(
            ExecutableEnvelope.model_validate(envelope("careful", fsm)),
            tools=tools,
            approver=HumanInTheLoop(
                approval_callback=lambda request: Reason.AWAITING_APPROVAL
            ),
        )
    )
    return reg, tools


class TestWhoIsNotToBeAnswered:
    def test_a_notice_to_a_member_that_waits_for_its_approver_is_refused_and_logged(
        self, tmp_path: Path, warnings_seen: list[str]
    ) -> None:
        """Kills: a team notice queued for a run whose next word belongs to its approver."""
        reg, _tools = _gated_member()
        with EventLog(tmp_path / "log") as log:
            runner = team_runner(reg, log)
            first = runner.start("crew")
            wait_children(runner)
            scout = members(runner, first.handle)["scout"]
            assert runner.list_waiting()[scout]["reason"] is Reason.AWAITING_APPROVAL
            answer = use(runner, first.handle, "team_notify", to="scout", notice="yes")
            assert answer == {"sent": False, "reason": "refused"}
            assert [e for e in log.read(scout) if e["type"] == "notice/send"] == []
            assert any("waits for its approver" in line for line in warnings_seen)
            runner.close()

    def test_a_notice_to_a_member_that_waits_for_its_user_is_refused(
        self, tmp_path: Path, warnings_seen: list[str]
    ) -> None:
        """Kills: a team notice standing in for a user's message."""
        asker = kc._fsm(
            "Asker",
            "chat",
            chat_state(),
            kc._state("join", response_instructions="Bye."),
        )
        reg = registry(crew(target="asker"), envelope("asker", asker))
        with EventLog(tmp_path / "log") as log:
            runner = team_runner(reg, log)
            first = runner.start("crew")
            wait_children(runner)
            scout = members(runner, first.handle)["scout"]
            assert runner.list_waiting()[scout]["reason"] is Reason.NEEDS_USER_INPUT
            answer = use(runner, first.handle, "team_notify", to="scout", notice="go")
            assert answer == {"sent": False, "reason": "refused"}
            assert [e for e in log.read(scout) if e["type"] == "notice/send"] == []
            assert any("waits for its user" in line for line in warnings_seen)
            runner.close()


class TestMemory:
    def test_the_recall_is_labelled_in_the_next_model_request(
        self, tmp_path: Path
    ) -> None:
        """End to end: remember, recall into a context key, speak. Kills: a label that is dropped
        between the tool result and the prompt."""
        fsm = kc._fsm(
            "Reader",
            "keep",
            tool_state(
                "keep", "team_remember", {"entry": "colour", "value": "teal"}, "look"
            ),
            tool_state(
                "look", "team_recall", {"query": "colour"}, "say", notes="value"
            ),
            kc._state("say", response_instructions="Tell them what the team noted."),
            kc._state(
                "failed", response_instructions="Sorry.", result={"status": "failed"}
            ),
        )
        llm = ScriptedLLM(default_response="told")
        with EventLog(tmp_path / "log") as log:
            runner = team_runner(registry(envelope("reader", fsm)), log, llm)
            result = runner.start("reader")
            runner.close()
        assert result.status is Status.OK, result
        spoken = [
            json.dumps(request.model_dump(mode="json"))
            for name, request in llm.call_history
            if name == "generate_response"
        ]
        assert spoken and "teal" in spoken[-1]
        assert RUN_UNTRUSTED_LABEL in spoken[-1]

    def test_a_secret_is_not_written_to_the_log(self, crewed: Any) -> None:
        """Kills: a memory snapshot stored without the filters of context values."""
        runner, log, root, _scout = crewed
        secret = "sk-proj-" + "a1B2c3D4" * 6
        use(runner, root, "team_remember", entry="api_key", value=secret)
        kept = load_team_memory(log, root).get("core", "api_key")
        assert kept != secret
        stored = [p for p in Path(log.root).rglob("*") if p.is_file()]
        assert stored
        assert not any(secret.encode() in p.read_bytes() for p in stored)


class TestStatusAndCancel:
    def test_an_unknown_member_has_no_status(self, crewed: Any) -> None:
        """Kills: a status of a run the roster does not name."""
        runner, _log, root, scout = crewed
        assert use(runner, root, "team_status", member=scout)["status"] == (
            "unknown_member"
        )

    def test_cancel_ends_an_idle_member_and_owes_its_spawner_the_end(
        self, crewed: Any
    ) -> None:
        """Kills: a cancel that leaves the run open (a join on it would wait for ever)."""
        runner, log, root, scout = crewed
        answer = use(runner, root, "team_cancel", member="scout")
        assert answer == {"cancelled": True, "reason": None}
        _start, end = run_marks(log.read(scout))
        assert (end["status"], end["reason"]) == ("aborted", "cancelled")
        assert runner._table.owed == {scout: root}
        assert scout not in runner.list_waiting()
        assert use(runner, root, "team_status", member="scout") == {
            "status": "aborted",
            "reason": "cancelled",
        }
        again = use(runner, root, "team_cancel", member="scout")
        assert again == {"cancelled": False, "reason": "ended"}

    def test_cancel_stops_a_running_member_between_its_steps_and_ends_it(
        self, tmp_path: Path
    ) -> None:
        """Kills: a cancel that only works for an idle run."""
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
            _start, end = run_marks(log.read(scout))
            assert end is not None
            assert (end["status"], end["reason"]) == ("aborted", "cancelled")
            runner.close()


class TestATreeWithNoNamedMember:
    """No run was spawned with ``as``, so the roster buffer was never created. Kills: a roster
    read that raises ``KeyError`` on the absent buffer."""


class TestWhatTheRunnerKeeps:
    """A long-lived Runner keeps the tree roots and the team memories of the runs it still
    serves and nothing of the trees that ended."""

    @staticmethod
    def _kept(runner: Runner) -> tuple[int, int]:
        gc.collect()
        return len(runner._tree._roots), len(runner._tree._trees)


class TestTheDefinition:
    def test_recall_into_a_role_with_a_side_effecting_tool_is_a_taint_note(
        self, crewed: Any
    ) -> None:
        """Kills: a taint rule that reads roles only (a ``call`` to ``team_recall`` wears none)."""
        runner, _log, root, _scout = crewed
        tools = ToolRegistry()
        for definition in tools_of(runner, root).list_tools():
            tools.register(definition)

        def wire(notes: str) -> str:
            """Send money."""
            return "sent"

        tools.register_function(wire, name="wire", description="wire")
        act = tool_state("act", "payer", ["notes"], "done")
        act["role"] = "clerk"
        fsm = kc._fsm(
            "Flow",
            "look",
            tool_state("look", "team_recall", {"query": "plan"}, "act", notes="value"),
            act,
            *_endings(),
        )
        fsm["roles"] = {"clerk": {"tools": ["wire"]}}
        report = check_fsm(fsm, catalog=RoleCatalog(tools=tools))
        (finding,) = [f for f in report.findings if f.code == "role-taint"]
        assert finding.state == "act" and "team_recall" in finding.message


# --------------------------------------------------------------------------------------
def _vote_definition(aggregate: str) -> dict[str, Any]:
    status = {"var": "parallel_result.status"}
    branches = [
        {"target": "say", "inputs": {"word": word}} for word in ("no", "yes", "yes")
    ]
    fan = kc._state(
        "fan",
        parallel={
            "branches": branches,
            "aggregate": aggregate,
            "returns": {"out": "aggregate"},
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
    return kc._fsm("Vote", "fan", fan, *_endings())


class TestAggregation:
    def _run(self, aggregate: str) -> Any:
        tools = ToolRegistry()

        def say(word: str) -> str:
            """Say a word."""
            return word

        tools.register_function(say, name="say", description="say")
        for definition in create_aggregation_tools():
            tools.register(definition)
        api = API.from_definition(
            _vote_definition(aggregate),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=tools,
        )
        cid, _ = api.start_conversation()
        api.advance(cid)
        return api.get_data(cid)["out"]
