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
    async def test_an_empty_list_is_an_ok_record_with_no_call(self):
        api, cid, frame = await _api(context={"queries": []})
        await api.aadvance(cid)
        assert CALLS == []
        assert _record(api, frame)["status"] == "ok"
        assert _entries(api, frame) == []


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
