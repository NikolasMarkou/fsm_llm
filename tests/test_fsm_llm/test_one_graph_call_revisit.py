"""A ``call`` state entered again applies the call again (plan b6b24aef, D-011 and D-012).

A call state used to keep its own final record on a revisit (``record_belongs`` matches its own
state id), and the loader refuses a ``set`` or ``clear`` of a result key, so a graph that loops through
a primitive call state replayed the first result and a denied call was never asked again. The rule
now: entering the state by a TRANSITION starts a new call (the transition blanks a record the state
itself wrote on an earlier visit); a turn that BEGINS in the state (a start, a restore) is judged as
before. The rows run on a bare ``API`` with a counting tool and a scripted approver, no agent, no model.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import (
    API,
    FileSessionStore,
    clear_keys_on_entry,
)
from fsm_llm.policy import ApprovalRequest, HumanInTheLoop
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry

_VISITS = 3
_STATUS = {"var": "call_result.status"}


def _edge(target: str, priority: int, logic: Any = None) -> dict[str, Any]:
    edge: dict[str, Any] = {
        "target_state": target,
        "description": f"to {target}",
        "priority": priority,
    }
    if logic is not None:
        edge["conditions"] = [
            {
                "description": "gate",
                "requires_context_keys": ["call_result"],
                "logic": logic,
            }
        ]
    return edge


def _router(name: str, loops: int) -> dict[str, Any]:
    """A silent state that goes back to ``work`` until it was visited ``loops`` times."""
    return {
        "id": name,
        "description": "loop back or finish",
        "purpose": "route",
        "transitions": [
            {
                "target_state": "work",
                "description": "again",
                "priority": 1,
                "conditions": [
                    {
                        "description": "fewer visits than the cap",
                        "logic": {"<": [{"var": "visits.work"}, loops]},
                    }
                ],
            },
            {"target_state": "done", "description": "finish", "priority": 2},
        ],
    }


def _definition(*, loops: int = _VISITS, tool: str = "tick") -> dict[str, Any]:
    return {
        "name": "Loop",
        "description": "Loops through one primitive call state",
        "initial_state": "work",
        "states": {
            "work": {
                "id": "work",
                "description": "Call the tool",
                "purpose": "Run the tool",
                "call": {
                    "target": tool,
                    "inputs": [],
                    "returns": {"last": "value"},
                    "on_failure": "check_failed",
                },
                "transitions": [
                    _edge("check_ok", 1, {"==": [_STATUS, "ok"]}),
                    _edge("check_failed", 2, {"in": [_STATUS, ["failed", "aborted"]]}),
                ],
            },
            "check_ok": _router("check_ok", loops),
            "check_failed": _router("check_failed", loops),
            "done": {"id": "done", "description": "finished", "purpose": "wrap up"},
        },
    }


class _Tools(ToolRegistry):
    """A registry whose ``tick`` returns a different value on every call (``v1``, ``v2``, ...)."""

    def __init__(self, *, flagged: bool = False, fail_first: int = 0) -> None:
        super().__init__()
        self.ran: list[str] = []
        self._fail_first = fail_first

        def tick() -> str:
            """Return a new value each call."""
            if len(self.ran) < self._fail_first:
                self.ran.append("failed")
                raise RuntimeError("scripted failure")
            value = f"v{len(self.ran) + 1}"
            self.ran.append(value)
            return value

        self.register_function(
            tick, name="tick", description="tick", requires_approval=flagged
        )


class _Approver:
    def __init__(self, answer: Callable[[ApprovalRequest], bool]) -> None:
        self.asks: list[ApprovalRequest] = []

        def callback(request: ApprovalRequest) -> bool:
            self.asks.append(request)
            return answer(request)

        self.hitl = HumanInTheLoop(approval_callback=callback)


async def _start(
    tools: ToolRegistry,
    *,
    approver: Any = None,
    definition: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
    session_store: Any = None,
):
    kwargs: dict[str, Any] = {"tools": tools, "approver": approver}
    if session_store is not None:
        kwargs["session_store"] = session_store
    api = API.from_definition(
        definition or _definition(),
        llm_interface=ScriptedLLM(default_response="r"),
        **kwargs,
    )
    cid, _ = await api.astart_conversation(context or {})
    frame = api.conversation_stacks[cid][0].conversation_id
    return api, cid, frame


def _data(api: Any, frame: str) -> dict[str, Any]:
    return api.fsm_manager.copy_raw_context_data(frame)


async def _walk(api: Any, cid: str, frame: str, *, steps: int = 40):
    """Advance to the end; return the final record of each visit of the call state (read in the
    step that leaves it)."""
    visits: list[dict[str, Any]] = []
    for _ in range(steps):
        result = await api.aadvance(cid)
        if result.state_before == "work" and result.state_after != "work":
            visits.append(_data(api, frame)["call_result"])
        if result.ended:
            return visits
    raise AssertionError("the loop did not end")


def _final_records(seen: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One final record per visit, in order (``_walk`` already returns exactly that)."""
    return seen


class TestEachVisitAppliesTheCallAgain:
    async def test_the_tool_runs_afresh_on_every_visit(self):
        tools = _Tools()
        api, cid, frame = await _start(tools)
        seen = await _walk(api, cid, frame)
        assert tools.ran == ["v1", "v2", "v3"]
        assert [r["value"] for r in _final_records(seen)] == ["v1", "v2", "v3"]
        data = _data(api, frame)
        assert data["last"] == "v3"
        assert api.fsm_manager.get_conversation_state(frame) == "done"

    async def test_the_arrival_leaves_no_record_of_the_last_visit_in_the_new_one(self):
        tools = _Tools()
        api, cid, frame = await _start(tools)
        await api.aadvance(cid)  # visit 1: decide and apply
        assert _data(api, frame)["call_result"]["value"] == "v1"
        await api.aadvance(cid)  # work -> check_ok
        assert api.fsm_manager.get_conversation_state(frame) == "check_ok"
        await api.aadvance(cid)  # check_ok -> work: the transition starts a NEW call
        assert api.fsm_manager.get_conversation_state(frame) == "work"
        record = _data(api, frame)["call_result"]
        assert record["status"] == "ok" and record["value"] == "v2"
        assert tools.ran == ["v1", "v2"]

    async def test_a_failed_record_of_a_prior_visit_does_not_short_circuit_the_next(
        self,
    ):
        tools = _Tools(fail_first=1)
        api, cid, frame = await _start(tools)
        seen = await _walk(api, cid, frame)
        finals = _final_records(seen)
        assert [r["status"] for r in finals] == ["failed", "ok", "ok"]
        assert finals[0]["reason"] == "unexpected_error"
        assert tools.ran == ["failed", "v2", "v3"]

    async def test_an_on_failure_loop_applies_the_call_on_each_pass(self):
        tools = _Tools(fail_first=3)
        api, cid, frame = await _start(tools, definition=_definition(loops=3))
        seen = await _walk(api, cid, frame)
        assert [r["status"] for r in _final_records(seen)] == ["failed"] * 3
        assert tools.ran == ["failed"] * 3
        assert api.fsm_manager.get_conversation_state(frame) == "done"


class TestADeniedCallIsAskedOnEveryVisit:
    async def test_three_visits_three_asks_and_the_tool_never_runs(self):
        tools = _Tools(flagged=True)
        approver = _Approver(lambda request: False)
        api, cid, frame = await _start(tools, approver=approver.hitl)
        seen = await _walk(api, cid, frame)
        assert len(approver.asks) == _VISITS
        assert tools.ran == []
        finals = _final_records(seen)
        assert [(r["status"], r["reason"]) for r in finals] == [
            ("failed", "approval_denied")
        ] * _VISITS

    async def test_a_granted_call_is_asked_again_on_each_visit(self):
        tools = _Tools(flagged=True)
        approver = _Approver(lambda request: True)
        api, cid, frame = await _start(tools, approver=approver.hitl)
        await _walk(api, cid, frame)
        assert len(approver.asks) == _VISITS
        assert tools.ran == ["v1", "v2", "v3"]

    async def test_a_no_then_a_yes_runs_the_tool_once(self):
        tools = _Tools(flagged=True)
        approver = _Approver(lambda request: len(approver.asks) > 1)
        api, cid, frame = await _start(tools, approver=approver.hitl)
        await _walk(api, cid, frame)
        assert len(approver.asks) == _VISITS
        assert tools.ran == ["v1", "v2"]  # the first ask was a no, the other two yes


class TestAFirstVisitAndAStartInTheStateAreAsBefore:
    async def test_one_visit_runs_the_tool_once(self):
        tools = _Tools()
        api, cid, frame = await _start(tools, definition=_definition(loops=1))
        await _walk(api, cid, frame)
        assert tools.ran == ["v1"]

    async def test_a_final_record_of_its_own_state_in_the_seed_is_not_replaced(self):
        """A conversation that BEGINS in the call state with a record of its own state skips
        the call (no arrival, no transition): the rule is for a state entered by a transition."""
        tools = _Tools()
        seed = {
            "status": "ok",
            "state": "work",
            "reason": None,
            "target": "tick",
            "template_identity": None,
            "instance_identity": None,
            "value": "seeded",
        }
        api, cid, frame = await _start(
            tools, definition=_definition(loops=1), context={"call_result": seed}
        )
        await api.aadvance(
            cid
        )  # the record is skipped and its edge is taken in this step
        assert tools.ran == []
        assert _data(api, frame)["call_result"]["value"] == "seeded"
        assert api.fsm_manager.get_conversation_state(frame) == "check_ok"

    async def test_a_record_of_another_state_is_replaced_as_before(self):
        tools = _Tools()
        other = {"status": "ok", "state": "elsewhere", "reason": None, "value": "x"}
        api, cid, frame = await _start(
            tools, definition=_definition(loops=1), context={"call_result": other}
        )
        await api.aadvance(cid)
        assert tools.ran == ["v1"]
        assert _data(api, frame)["call_result"]["value"] == "v1"

    async def test_a_restore_into_the_call_state_does_not_run_the_tool_again(
        self, tmp_path: Path
    ):
        """A crash after settle wrote the record and before the transition: the snapshot
        holds the final record of its own state and the restored turn begins in the state."""
        store = FileSessionStore(tmp_path / "sessions")
        tools = _Tools()
        api, cid, frame = await _start(tools, session_store=store)
        await api.aadvance(cid)
        assert tools.ran == ["v1"]
        assert api.fsm_manager.get_conversation_state(frame) == "work"
        api.save_session(cid)

        again = _Tools()
        api2 = API.from_definition(
            _definition(),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=again,
            session_store=store,
        )
        restored = api2.restore_session(cid)
        assert restored is not None
        cid2, _state = restored
        frame2 = api2.conversation_stacks[cid2][0].conversation_id
        assert _data(api2, frame2)["call_result"]["value"] == "v1"
        await api2.aadvance(cid2)
        assert again.ran == []  # the final record of its own state: not applied again
        assert api2.fsm_manager.get_conversation_state(frame2) == "check_ok"
        seen = await _walk(
            api2, cid2, frame2
        )  # the loop goes on: the next visits apply
        assert again.ran == ["v1", "v2"]
        assert _final_records(seen)[-1]["value"] == "v2"


class TestHandlersAreUnaffected:
    async def test_the_old_workaround_a_clear_handler_on_entry_still_works(self):
        """``clear_keys_on_entry`` of the result key (the way a host asked again before) clears the
        record first, the transition then finds nothing to blank, and the run is the same."""
        tools = _Tools()
        api = API.from_definition(
            _definition(),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=tools,
            handlers=[clear_keys_on_entry(["call_result"], state="work")],
        )
        cid, _ = await api.astart_conversation({})
        frame = api.conversation_stacks[cid][0].conversation_id
        await _walk(api, cid, frame)
        assert tools.ran == ["v1", "v2", "v3"]


class TestNothingNewInTheRecord:
    async def test_the_record_of_a_revisit_has_the_keys_of_the_first_visit(self):
        tools = _Tools()
        api, cid, frame = await _start(tools)
        seen = await _walk(api, cid, frame)
        finals = _final_records(seen)
        assert len({tuple(r) for r in finals}) == 1  # one key order, no new field
        assert set(finals[0]) == {
            "status",
            "state",
            "reason",
            "target",
            "template_identity",
            "instance_identity",
            "value",
        }


@pytest.mark.parametrize("loops", [2, 4])
async def test_the_visit_cap_is_the_number_of_calls(loops: int):
    tools = _Tools()
    api, cid, frame = await _start(tools, definition=_definition(loops=loops))
    await _walk(api, cid, frame)
    assert tools.ran == [f"v{n}" for n in range(1, loops + 1)]
