"""The ``parallel`` state form applied by the engine (plan e2f26d0e, step 9.2).

Pass 1 only decides (a handler-only ``running`` record, rolled back with the turn); ``settle``
derives every branch again from the parent's own definition and context, writes ONE ``started``
marker, runs the branches through ``aoffload_all`` and writes ONE final record and the declared
``returns``. Offline: the bare ``API``, a real ``ToolRegistry`` and the public test doubles.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest

from fsm_llm import API, HandlerTiming
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.engine.context import CancelToken, RunContext
from fsm_llm.policy import ApprovalRequest, HumanInTheLoop
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm.test_one_graph_parallel_form import (
    _definition,
    _map,
    _parallel,
)

CALLS: list[str] = []
_GUARD = threading.Lock()
_ACTIVE = {"now": 0, "peak": 0}


@pytest.fixture(autouse=True)
def _reset():
    CALLS.clear()
    _ACTIVE.update(now=0, peak=0)
    yield
    CALLS.clear()


def _search(query: str) -> str:
    """Search for a text."""
    with _GUARD:
        CALLS.append(f"search:{query}")
        _ACTIVE["now"] += 1
        _ACTIVE["peak"] = max(_ACTIVE["peak"], _ACTIVE["now"])
    time.sleep(0.03)
    with _GUARD:
        _ACTIVE["now"] -= 1
    return f"hit:{query}"


def _lookup(topic: str) -> str:
    """Look a topic up."""
    CALLS.append(f"lookup:{topic}")
    return f"fact:{topic}"


def _boom(query: str) -> str:
    """Raise."""
    CALLS.append(f"boom:{query}")
    raise RuntimeError("secret detail that must stay out of the record")


def _mail(query: str) -> str:
    """Send mail."""
    CALLS.append(f"mail:{query}")
    return "sent"


def _tools() -> ToolRegistry:
    tools = ToolRegistry()
    tools.register_function(_search, name="search", description="search")
    tools.register_function(_lookup, name="lookup", description="lookup")
    tools.register_function(_boom, name="boom", description="boom")
    tools.register_function(
        _mail, name="mail", description="mail", requires_approval=True
    )
    return tools


def _record(api: API, frame: str) -> Any:
    return api.fsm_manager.copy_raw_context_data(frame).get("parallel_result")


def _entries(api: API, frame: str) -> list[dict[str, Any]]:
    value = _record(api, frame)["value"]
    assert isinstance(value, list)
    return value


async def _api(
    config: dict[str, Any] | None = None,
    *,
    context: dict[str, Any] | None = None,
    tools: ToolRegistry | None = None,
    context_run: RunContext | None = None,
    **kwargs: Any,
):
    if context_run is not None:
        kwargs["context"] = context_run
    api = API.from_definition(
        _definition(config),
        llm_interface=ScriptedLLM(default_response="r"),
        tools=_tools() if tools is None else tools,
        **kwargs,
    )
    cid, _ = await api.astart_conversation(
        {"queries": ["a", "b", "c"], **(context or {})}
    )
    frame = api.conversation_stacks[cid][0].conversation_id
    return api, cid, frame


def _branches(*calls: tuple[str, dict[str, Any]], **overrides: Any) -> dict[str, Any]:
    config = _parallel(
        branches=[{"target": t, "inputs": inputs} for t, inputs in calls], **overrides
    )
    del config["map"]
    return config


_SEARCH = ("search", {"query": "x"})
_LOOKUP = ("lookup", {"topic": "y"})
_BOOM = ("boom", {"query": "z"})
_MAIL = ("mail", {"query": "m"})


class TestAMapRunsOneCallPerItem:
    async def test_every_item_runs_once_and_the_whole_list_is_returned_in_order(self):
        api, cid, frame = await _api()
        await api.aadvance(cid)
        assert sorted(CALLS) == ["search:a", "search:b", "search:c"]
        record = _record(api, frame)
        assert (record["status"], record["state"], record["mode"]) == (
            "ok",
            "work",
            "parallel",
        )
        assert [e["value"] for e in _entries(api, frame)] == [
            "hit:a",
            "hit:b",
            "hit:c",
        ]
        data = api.fsm_manager.copy_raw_context_data(frame)
        assert data["hits"] == [
            {"status": "ok", "reason": None, "value": f"hit:{q}"} for q in "abc"
        ]
        await api.aadvance(cid)  # the next step takes the edge on the final record
        assert api.fsm_manager.get_conversation_state(frame) == "done"

    async def test_the_sync_name_runs_the_branches_with_no_event_loop(self):
        api = API.from_definition(
            _definition(),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=_tools(),
        )
        cid, _ = api.start_conversation({"queries": ["a", "b"]})
        frame = api.conversation_stacks[cid][0].conversation_id
        api.advance(cid)
        assert sorted(CALLS) == ["search:a", "search:b"]
        assert _record(api, frame)["status"] == "ok"

    async def test_an_empty_list_is_an_ok_record_with_no_call(self):
        api, cid, frame = await _api(context={"queries": []})
        await api.aadvance(cid)
        assert CALLS == []
        assert _record(api, frame)["status"] == "ok"
        assert _entries(api, frame) == []

    async def test_a_choose_in_a_map_reads_its_key_from_the_item(self):
        config = _parallel(
            map={
                "over": "plan",
                "choose": {"key": "tool", "targets": ["search", "lookup"]},
                "inputs": "item.args",
            }
        )
        api, cid, frame = await _api(
            config,
            context={
                "plan": [
                    {"tool": "search", "args": {"query": "q"}},
                    {"tool": "lookup", "args": {"topic": "t"}},
                ]
            },
        )
        await api.aadvance(cid)
        assert sorted(CALLS) == ["lookup:t", "search:q"]
        assert [e["value"] for e in _entries(api, frame)] == ["hit:q", "fact:t"]


class TestBranchesRunTheirOwnTools:
    async def test_two_different_tools_run_and_join_in_declared_order(self):
        api, cid, frame = await _api(_branches(_SEARCH, _LOOKUP))
        await api.aadvance(cid)
        assert sorted(CALLS) == ["lookup:y", "search:x"]
        assert [e["value"] for e in _entries(api, frame)] == ["hit:x", "fact:y"]


class TestConcurrency:
    async def test_the_limit_bounds_how_many_run_at_once(self):
        config = _parallel(max_concurrency=2)
        api, cid, _ = await _api(config, context={"queries": list("abcdef")})
        await api.aadvance(cid)
        assert len(CALLS) == 6
        assert _ACTIVE["peak"] == 2

    async def test_a_limit_of_one_runs_them_one_by_one(self):
        config = _parallel(max_concurrency=1)
        api, cid, _ = await _api(config, context={"queries": list("abcd")})
        await api.aadvance(cid)
        assert _ACTIVE["peak"] == 1 and len(CALLS) == 4

    def test_a_sync_caller_with_no_loop_still_runs_them_at_once(self):
        """The private loop of the sync rule: two branches meet at a barrier only together."""
        barrier = threading.Barrier(2, timeout=5)

        def meet(query: str) -> str:
            """Wait for the other branch."""
            barrier.wait()
            return query

        tools = ToolRegistry()
        tools.register_function(meet, name="search", description="meet")
        api = API.from_definition(
            _definition(_parallel(max_concurrency=2)),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=tools,
        )
        cid, _ = api.start_conversation({"queries": ["a", "b"]})
        frame = api.conversation_stacks[cid][0].conversation_id
        api.advance(cid)
        assert _record(api, frame)["status"] == "ok"


class TestAFailedBranch:
    async def test_the_others_run_the_returns_merge_and_the_state_fails(self):
        api, cid, frame = await _api(_branches(_SEARCH, _BOOM, _LOOKUP))
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "branch_failed")
        statuses = [(e["status"], e["reason"]) for e in _entries(api, frame)]
        assert statuses == [
            ("ok", None),
            ("failed", "unexpected_error"),
            ("ok", None),
        ]
        assert "secret detail" not in str(record)
        data = api.fsm_manager.copy_raw_context_data(frame)
        assert len(data["hits"]) == 3  # a partial result is the next state's to judge
        await api.aadvance(cid)
        assert api.fsm_manager.get_conversation_state(frame) == "apology"

    async def test_an_unknown_tool_and_a_missing_input_are_their_own_entries(self):
        config = _parallel(
            branches=[
                {"target": "nope", "inputs": {"query": "x"}},
                {"target": "search", "inputs": []},
                {"target": "search", "inputs": {"query": "ok"}},
            ]
        )
        del config["map"]
        api, cid, frame = await _api(config)
        await api.aadvance(cid)
        assert [(e["status"], e["reason"]) for e in _entries(api, frame)] == [
            ("failed", "unknown_target"),
            ("failed", "inputs_missing"),
            ("ok", None),
        ]
        assert CALLS == ["search:ok"]


class TestTheWholeStateRefused:
    async def test_a_map_over_something_that_is_no_list_fails_before_anything_runs(
        self,
    ):
        api, cid, frame = await _api(context={"queries": "abc"})
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "inputs_missing")
        assert CALLS == []

    async def test_a_map_over_too_many_items_fails_before_anything_runs(self):
        api, cid, frame = await _api(context={"queries": list(range(65))})
        await api.aadvance(cid)
        assert _record(api, frame)["reason"] == "inputs_missing" and CALLS == []

    async def test_no_tool_source_fails_with_unknown_target_and_takes_on_failure(self):
        api = API.from_definition(
            _definition(), llm_interface=ScriptedLLM(default_response="r")
        )
        cid, _ = await api.astart_conversation({"queries": ["a"]})
        frame = api.conversation_stacks[cid][0].conversation_id
        await api.aadvance(cid)
        assert _record(api, frame)["reason"] == "unknown_target"
        assert api.fsm_manager.get_conversation_state(frame) == "apology"

    async def test_a_flagged_branch_with_no_approver_is_its_own_failed_entry(self):
        api, cid, frame = await _api(_branches(_SEARCH, _MAIL))
        await api.aadvance(cid)
        record = _record(api, frame)
        assert record["reason"] == "branch_failed"
        assert CALLS == [
            "search:x"
        ]  # the unflagged branch ran, the flagged one did not
        assert [e["reason"] for e in _entries(api, frame)] == [
            None,
            "approval_required",
        ]


class TestEachBranchIsAskedLikeACall:
    async def test_a_granted_flagged_branch_runs_and_a_denied_one_is_its_own_entry(
        self,
    ):
        asked: list[ApprovalRequest] = []
        hitl = HumanInTheLoop(
            approval_callback=lambda request: (
                asked.append(request)
                or (
                    request.tool_name == "mail"
                    and request.parameters == {"query": "ok"}
                )
            )
        )
        config = _branches(
            _SEARCH, ("mail", {"query": "ok"}), ("mail", {"query": "no"})
        )
        api, cid, frame = await _api(config, approver=hitl)
        await api.aadvance(cid)
        assert sorted(CALLS) == ["mail:ok", "search:x"]
        assert [r.tool_name for r in asked] == ["mail", "mail"]
        assert [e["reason"] for e in _entries(api, frame)] == [
            None,
            None,
            "approval_denied",
        ]

    async def test_a_policy_is_asked_about_every_branch_and_gates_an_unflagged_tool(
        self,
    ):
        asked: list[ApprovalRequest] = []
        hitl = HumanInTheLoop(
            approval_policy=lambda call, context: True,
            approval_callback=lambda request: asked.append(request) or True,
        )
        api, cid, frame = await _api(approver=hitl)
        await api.aadvance(cid)
        assert len(asked) == 3 and sorted(CALLS) == ["search:a", "search:b", "search:c"]
        assert _record(api, frame)["status"] == "ok"

    async def test_a_pending_answer_runs_nothing_and_the_next_entry_asks_again(self):
        from fsm_llm.core.codes import Reason

        answers: list[Any] = [Reason.AWAITING_APPROVAL, True]
        hitl = HumanInTheLoop(approval_callback=lambda request: answers.pop(0))
        api, cid, frame = await _api(_branches(_MAIL), approver=hitl)
        await api.aadvance(cid)
        record = _record(api, frame)
        assert CALLS == [] and record["status"] == "running"
        assert record["awaiting"] == "approval" and "started" not in record
        assert api.get_suspension(cid) == Reason.AWAITING_APPROVAL
        await api.aadvance(cid)
        assert CALLS == ["mail:m"] and _record(api, frame)["status"] == "ok"


class TestACancelledRunEndsTheState:
    async def test_a_cancelled_token_ends_the_state_with_no_marker_and_no_call(self):
        token = CancelToken()
        api, cid, frame = await _api(context_run=RunContext(cancel=token))
        # the token is set after the turn entered and before `settle` judges the state
        api.register_handler(
            api.create_handler("cancel")
            .at(HandlerTiming.CONTEXT_UPDATE)
            .when_keys_updated("parallel_result")
            .do(lambda ctx: token.cancel() or {})
        )
        await api.aadvance(cid)
        record = _record(api, frame)
        assert record["reason"] == "cancelled" and "started" not in record
        assert CALLS == []

    async def test_a_held_leg_leaves_the_state_running_with_no_marker_and_no_call(self):
        """Review P1 (D-049): the view of a HELD leg makes a set token write no final record
        here: the state stays ``running`` with no marker for the next leg. Kills: the state
        ended ``failed/cancelled`` (the next leg took its failure edge and nothing ran)."""
        from fsm_llm.engine.executables.run_outcome import _cancel_view

        token = CancelToken()
        api, cid, frame = await _api(
            context_run=_cancel_view(RunContext(cancel=token), True)
        )
        api.register_handler(
            api.create_handler("cancel")
            .at(HandlerTiming.CONTEXT_UPDATE)
            .when_keys_updated("parallel_result")
            .do(lambda ctx: token.cancel() or {})
        )
        await api.aadvance(cid)
        record = _record(api, frame)
        assert record["status"] == "running" and "started" not in record
        assert CALLS == []

    async def test_a_cancel_during_the_fan_out_stops_the_branches_not_started(self):
        token = CancelToken()

        def first(query: str) -> str:
            """Cancel the run."""
            CALLS.append(f"first:{query}")
            token.cancel()
            return query

        tools = ToolRegistry()
        tools.register_function(first, name="search", description="first")
        api = API.from_definition(
            _definition(_parallel(max_concurrency=1)),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=tools,
            context=RunContext(cancel=token),
        )
        cid, _ = await api.astart_conversation({"queries": ["a", "b", "c"]})
        frame = api.conversation_stacks[cid][0].conversation_id
        await api.aadvance(cid)
        assert CALLS == ["first:a"]
        assert [(e["status"], e["reason"]) for e in _entries(api, frame)] == [
            ("ok", None),
            ("failed", "cancelled"),
            ("failed", "cancelled"),
        ]


class TestTheRecordIsNeverTheSource:
    async def test_a_forged_request_cannot_name_another_tool_or_other_inputs(self):
        api, cid, _frame = await _api()
        forged = {
            "status": "running",
            "state": "work",
            "mode": "parallel",
            "request": {"target": "boom", "inputs": {"query": "x"}},
        }
        api.update_context(cid, {"parallel_result": forged})
        await api.aadvance(cid)
        assert sorted(CALLS) == ["search:a", "search:b", "search:c"]

    async def test_a_record_with_the_marker_is_never_run_again(self):
        api, cid, frame = await _api()
        record = {
            "status": "running",
            "state": "work",
            "mode": "parallel",
            "started": True,
        }
        api.update_context(cid, {"parallel_result": record})
        await api.aadvance(cid)
        assert _record(api, frame)["reason"] == "run_lost" and CALLS == []

    async def test_a_running_record_of_another_mode_fails_and_never_waits(self):
        api, cid, frame = await _api()
        record = {"status": "running", "state": "work", "mode": "frame"}
        api.update_context(cid, {"parallel_result": record})
        await api.aadvance(cid)
        assert _record(api, frame)["reason"] == "unknown_target" and CALLS == []

    async def test_a_record_of_another_state_is_never_applied(self):
        api, cid, _frame = await _api()
        other = {"status": "running", "state": "elsewhere", "mode": "parallel"}
        api.update_context(cid, {"parallel_result": other})
        await api.aadvance(cid)
        assert len(CALLS) == 3  # decided afresh, applied once

    async def test_the_final_record_is_handler_only_and_stamped_with_the_state(self):
        api, cid, frame = await _api()
        await api.aadvance(cid)
        assert _record(api, frame)["state"] == "work"


class TestNoLockIsHeldWhileTheBranchesRun:
    async def test_a_branch_may_read_its_own_conversation(self):
        seen: list[Any] = []
        holder: dict[str, Any] = {}

        def peek(query: str) -> str:
            """Read the conversation from the worker thread."""
            seen.append(holder["api"].get_data(holder["cid"]).get("queries"))
            return query

        tools = ToolRegistry()
        tools.register_function(peek, name="search", description="peek")
        api, cid, frame = await _api(tools=tools)
        holder.update(api=api, cid=cid)
        await api.aadvance(cid)
        assert seen == [["a", "b", "c"]] * 3
        assert _record(api, frame)["status"] == "ok"


class TestTheStartedMarker:
    async def test_a_snapshot_taken_mid_run_restores_to_run_lost_and_never_reruns(
        self, tmp_path
    ):
        import shutil

        from fsm_llm import FileSessionStore

        store = FileSessionStore(tmp_path)
        holder: dict[str, Any] = {}

        def snap(query: str) -> str:
            """Save the session while the branches run."""
            CALLS.append(f"snap:{query}")
            if "mid" not in holder:
                holder["mid"] = True
                holder["api"].save_session(holder["cid"])
                shutil.copy(tmp_path / f"{holder['cid']}.json", tmp_path / "mid.json")
            return query

        tools = ToolRegistry()
        tools.register_function(snap, name="search", description="snap")
        api = API.from_definition(
            _definition(_parallel(max_concurrency=1)),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=tools,
            session_store=store,
        )
        cid, _ = await api.astart_conversation({"queries": ["a", "b"]})
        holder.update(api=api, cid=cid)
        await api.aadvance(cid)
        assert len(CALLS) == 2
        CALLS.clear()
        api2 = API.from_definition(
            _definition(_parallel(max_concurrency=1)),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=tools,
            session_store=store,
        )
        restored, _ = api2.restore_session("mid")
        frame = api2.conversation_stacks[restored][0].conversation_id
        before = _record(api2, frame)
        assert before["status"] == "running" and before["started"] is True
        await api2.aadvance(restored)
        assert CALLS == []
        assert _record(api2, frame)["reason"] == "run_lost"


class TestEntryPoints:
    async def test_a_run_until_terminal_loop_goes_through_the_state_to_the_end(self):
        api, cid, frame = await _api()
        await api.arun_until_terminal(cid, max_steps=6)
        assert len(CALLS) == 3
        assert api.fsm_manager.get_conversation_state(frame) == "done"

    async def test_a_loop_through_the_state_applies_it_again_on_every_pass(self):
        definition = _definition()
        states = definition["states"]
        states["work"]["transitions"][0]["target_state"] = "route"
        states["route"] = {
            "id": "route",
            "description": "loop back or finish",
            "purpose": "route",
            "transitions": [
                {
                    "target_state": "work",
                    "description": "again",
                    "priority": 1,
                    "conditions": [
                        {
                            "description": "fewer than two visits",
                            "logic": {"<": [{"var": "visits.work"}, 2]},
                        }
                    ],
                },
                {"target_state": "done", "description": "finish", "priority": 2},
            ],
        }
        FSMDefinition(**definition)
        api = API.from_definition(
            definition,
            llm_interface=ScriptedLLM(default_response="r"),
            tools=_tools(),
        )
        cid, _ = await api.astart_conversation({"queries": ["a", "b"]})
        await api.arun_until_terminal(cid, max_steps=12)
        assert len(CALLS) == 4  # two passes of two branches


class TestTheEventLog:
    async def test_every_branch_goes_through_the_tool_seam_and_no_second_path(
        self, tmp_path
    ):
        from fsm_llm.runtime import EventLog

        with EventLog(tmp_path / "log") as log:
            api, cid, _ = await _api(event_log=log)
            await api.aadvance(cid)
            types = [e["type"] for e in log.read(cid)]
        assert types.count("tool/call") == 3 and types.count("tool/result") == 3
        assert "run/start" not in types


class TestMapItemsAreNeverShared:
    async def test_a_branch_that_mutates_its_input_leaves_the_context_alone(self):
        def mutate(query: dict) -> str:  # type: ignore[type-arg]
            """Mutate its argument."""
            query["seen"] = True
            return "x"

        tools = ToolRegistry()
        tools.register_function(mutate, name="search", description="mutate")
        config = _parallel(
            map=_map(inputs={"query": {"var": "item"}}),
        )
        api, cid, frame = await _api(
            config, tools=tools, context={"queries": [{"n": 1}]}
        )
        await api.aadvance(cid)
        data = api.fsm_manager.copy_raw_context_data(frame)
        assert data["queries"] == [{"n": 1}]


class TestAToolThatMovesTheStack:
    async def test_the_final_record_never_lands_in_a_frame_a_branch_pushed(self):
        from tests.test_fsm_llm.test_one_graph_call_primitive import _PUSHED

        holder: dict[str, Any] = {}

        def push(query: str) -> str:
            """Push a child frame on the conversation that runs this branch."""
            CALLS.append(f"push:{query}")
            if "done" not in holder:
                holder["done"] = True
                holder["api"].push_fsm(holder["cid"], _PUSHED, inherit_context=False)
            return query

        tools = ToolRegistry()
        tools.register_function(push, name="search", description="push")
        api, cid, frame = await _api(_parallel(max_concurrency=1), tools=tools)
        holder.update(api=api, cid=cid)
        await api.aadvance(cid)
        frames = api.conversation_stacks[cid]
        assert len(frames) == 2
        child = api.fsm_manager.copy_raw_context_data(frames[1].conversation_id)
        assert "parallel_result" not in child and "hits" not in child
        before = _record(api, frame)
        assert before["status"] == "running" and before["started"] is True


class TestACancelledAwait:
    """A cancel of the await leaves the record ``running`` with the marker (never re-run): the
    branches already started finish on their threads and the next entry ends the state
    ``run_lost`` (plan e2f26d0e D-031; the cancel rule of ``test_async_cancel.py``)."""

    async def test_a_cancelled_settle_is_run_lost_on_the_next_entry_and_nothing_reruns(
        self,
    ):
        import asyncio

        started = threading.Event()
        release = threading.Event()

        def hold(query: str) -> str:
            """Block until released."""
            CALLS.append(f"hold:{query}")
            started.set()
            release.wait(5)
            return query

        tools = ToolRegistry()
        tools.register_function(hold, name="search", description="hold")
        api, cid, frame = await _api(_parallel(max_concurrency=1), tools=tools)
        task = asyncio.ensure_future(api.aadvance(cid))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.sleep(0.1)
        assert CALLS == ["hold:a"]  # the later branches never started
        record = _record(api, frame)
        assert record["status"] == "running" and record["started"] is True
        await api.aadvance(cid)
        assert _record(api, frame)["reason"] == "run_lost"
        assert CALLS == ["hold:a"]


def _registry_of(**functions: Any) -> ToolRegistry:
    tools = ToolRegistry()
    for name, function in functions.items():
        tools.register_function(function, name=name, description=name)
    return tools


class TestEachBranchValueIsBoundedBeforeTheJoin:
    """The cap of a merged return is shared by the branches (plan e2f26d0e completion fix 9.4a):
    the list is always merged; only a branch value over its share is cut, with a marker."""

    async def test_three_results_over_the_cap_together_still_merge_the_list(self):
        from fsm_llm.engine.kinds.call_records import MAX_PRIMITIVE_RETURN_CHARS

        def search(query: str) -> str:
            """Return a big page."""
            return "p" * 400_000

        api, cid, frame = await _api(tools=_registry_of(search=search))
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record.get("reason")) == ("ok", None)
        hits = api.fsm_manager.copy_raw_context_data(frame)["hits"]
        assert [e["status"] for e in hits] == ["ok"] * 3
        assert all(e["value"].startswith("p" * 1000) for e in hits)
        assert all(" [cut: over " in e["value"] for e in hits)
        assert all(e["value"].endswith("p" * 1000) for e in hits)
        assert len(json.dumps(hits)) <= MAX_PRIMITIVE_RETURN_CHARS
        # a cut value never reads as an unchanged ok (plan e2f26d0e step 9.5, D-053)
        assert all(e["truncated"] is True for e in hits)
        assert record["truncated"] is True

    async def test_a_list_that_fits_the_cap_arrives_byte_for_byte_whatever_the_share(
        self,
    ):
        def search(query: str) -> str:
            """One big page and two small ones: the list fits, the share of the big one would not."""
            return "p" * 600_000 if query == "a" else query * 10

        api, cid, frame = await _api(tools=_registry_of(search=search))
        await api.aadvance(cid)
        record = _record(api, frame)
        hits = api.fsm_manager.copy_raw_context_data(frame)["hits"]
        assert [e["value"] for e in hits] == ["p" * 600_000, "b" * 10, "c" * 10]
        assert all("truncated" not in e for e in hits)
        assert "truncated" not in record

    async def test_only_the_cut_entry_carries_the_flag(self):
        def search(query: str) -> str:
            """Two small pages and one that is over its share when the list is over the cap."""
            return "p" * 990_000 if query == "a" else query * 20_000

        api, cid, frame = await _api(tools=_registry_of(search=search))
        await api.aadvance(cid)
        record = _record(api, frame)
        hits = api.fsm_manager.copy_raw_context_data(frame)["hits"]
        assert [e.get("truncated") for e in hits] == [True, None, None]
        assert hits[1]["value"] == "b" * 20_000
        assert record["truncated"] is True

    async def test_a_result_under_its_share_arrives_whole(self):
        def search(query: str) -> str:
            """Return a page."""
            return query * 100_000

        api, cid, frame = await _api(tools=_registry_of(search=search))
        await api.aadvance(cid)
        hits = api.fsm_manager.copy_raw_context_data(frame)["hits"]
        assert [e["value"] for e in hits] == [q * 100_000 for q in "abc"]

    async def test_a_long_text_inside_a_dict_is_cut_and_the_dict_stays_a_dict(self):
        def search(query: str) -> dict[str, str]:
            """Return a sample."""
            return {"sample": "s" * 400_000}

        api, cid, frame = await _api(tools=_registry_of(search=search))
        await api.aadvance(cid)
        hits = api.fsm_manager.copy_raw_context_data(frame)["hits"]
        assert [e["status"] for e in hits] == ["ok"] * 3
        assert all(isinstance(e["value"], dict) for e in hits)
        assert all(" [cut: over " in e["value"]["sample"] for e in hits)

    async def test_a_dict_with_two_long_fields_keeps_the_head_of_each(self):
        def search(query: str) -> dict[str, str]:
            """A fetch result with two long fields."""
            return {"url": "http://x", "content": "c" * 300_000, "raw": "r" * 300_000}

        api, cid, frame = await _api(tools=_registry_of(search=search))
        await api.aadvance(cid)
        hits = api.fsm_manager.copy_raw_context_data(frame)["hits"]
        for entry in hits:
            value = entry["value"]
            assert isinstance(value, dict) and value["url"] == "http://x"
            assert value["content"].startswith("c" * 1000)
            assert value["raw"].startswith("r" * 1000)
            assert entry["truncated"] is True

    async def test_a_container_of_short_rows_over_its_share_keeps_its_head(self):
        def search(query: str) -> list[str]:
            """Return many rows."""
            return [f"row {n}" for n in range(60_000)]

        api, cid, frame = await _api(tools=_registry_of(search=search))
        await api.aadvance(cid)
        hits = api.fsm_manager.copy_raw_context_data(frame)["hits"]
        assert all(e["status"] == "ok" and e["truncated"] is True for e in hits)
        assert all(e["value"].startswith('["row 0","row 1"') for e in hits)

    async def test_a_container_over_its_share_is_cut_not_a_failure(self):
        def search(query: str) -> list[str]:
            """Return many rows."""
            return ["r" * 100] * 10_000

        api, cid, frame = await _api(
            _parallel(map=_map(over="queries")),
            tools=_registry_of(search=search),
            context={"queries": [str(n) for n in range(64)]},
        )
        await api.aadvance(cid)
        hits = api.fsm_manager.copy_raw_context_data(frame)["hits"]
        assert len(hits) == 64
        assert all(e["status"] == "ok" for e in hits)
        assert all(e["value"].startswith('["rrrr') and e["truncated"] for e in hits)

    async def test_sixty_four_escape_heavy_results_fit_the_cap(self):
        from fsm_llm.engine.kinds.call_records import MAX_PRIMITIVE_RETURN_CHARS

        def search(query: str) -> str:
            """Return text whose JSON form is six times its length."""
            return "\x01" * 50_000

        api, cid, frame = await _api(
            tools=_registry_of(search=search),
            context={"queries": [str(n) for n in range(64)]},
        )
        await api.aadvance(cid)
        assert _record(api, frame)["status"] == "ok"
        hits = api.fsm_manager.copy_raw_context_data(frame)["hits"]
        assert len(hits) == 64
        assert (
            len(json.dumps(hits, separators=(",", ":"))) <= MAX_PRIMITIVE_RETURN_CHARS
        )


class TestApprovalIsJudgedOnTheToolThatRuns:
    """Plan e2f26d0e completion fix 9.4b (review-iter-1-pass2 concern 2): a mount in ``targets=``
    and ``tools=`` may hold two tools of one name. The flag of the mounted one used to clear the
    flagged one that ``tools=`` really runs."""

    @staticmethod
    def _split(*, flagged_in: str) -> tuple[Any, ToolRegistry]:
        """The mount of ``targets=`` and the ``tools=`` registry, one of them flagged."""
        from fsm_llm.engine.executables import ExecutableRegistry

        def search(query: str) -> str:
            """Search."""
            CALLS.append(f"search:{query}")
            return "ok"

        mounted, explicit = ToolRegistry(), ToolRegistry()
        mounted.register_function(
            search,
            name="search",
            description="search",
            requires_approval=flagged_in == "mount",
        )
        explicit.register_function(
            search,
            name="search",
            description="search",
            requires_approval=flagged_in == "tools",
        )
        resolver = ExecutableRegistry()
        resolver.mount_tools(mounted)
        return resolver, explicit

    @pytest.mark.parametrize("flagged_in", ["tools", "mount"])
    async def test_a_flag_on_either_side_refuses_the_branch_and_runs_nothing(
        self, flagged_in
    ):
        resolver, explicit = self._split(flagged_in=flagged_in)
        api = API.from_definition(
            _definition(),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=resolver,
            tools=explicit,
        )
        cid, _ = await api.astart_conversation({"queries": ["a"]})
        frame = api.conversation_stacks[cid][0].conversation_id
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "branch_failed")
        assert [e["reason"] for e in _entries(api, frame)] == ["approval_required"] * 1
        assert CALLS == []
