"""``parallel`` ``join`` and ``aggregate`` for tool branches (plan b437dce8, step 8).

``join`` is ``all`` (the default), ``any`` or ``{"quorum": n}``: once an ``any`` or a quorum join is
met no branch starts, and a branch that never started is ``aborted/cancelled``; a branch that had
started runs to its end (a thread is never interrupted). ``aggregate`` names a tool that runs ONCE
after the join with the whole list of entries as its one parameter ``entries``. The base form is
``test_one_graph_parallel.py``; core's side is the first class. Offline.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.definitions import ParallelStateConfig
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm.test_one_graph_parallel import (
    CALLS,
    _api,
    _boom,
    _entries,
    _lookup,
    _mail,
    _record,
    _search,
)
from tests.test_fsm_llm.test_one_graph_parallel_form import (
    _parallel,
)

_SLOW_DONE: list[str] = []


def _slow(query: str) -> str:
    """Take its time."""
    CALLS.append(f"slow:{query}")
    time.sleep(0.15)
    _SLOW_DONE.append(query)
    return f"slow:{query}"


def _tally(entries: list) -> dict[str, Any]:
    """Count the entries."""
    CALLS.append(f"tally:{len(entries)}")
    return {
        "ok": sum(e["status"] == "ok" for e in entries),
        "states": [f"{e['status']}/{e['reason']}" for e in entries],
        "values": [e["value"] for e in entries],
    }


def _bad_tally(entries: list) -> str:
    """Raise."""
    CALLS.append("bad_tally")
    raise RuntimeError("secret detail that must stay out of the record")


def _nothing(entries: list) -> None:
    """Return nothing."""
    CALLS.append("nothing")


def _tools() -> ToolRegistry:
    tools = ToolRegistry()
    for fn, name in (
        (_nothing, "nothing"),
        (_search, "search"),
        (_lookup, "lookup"),
        (_boom, "boom"),
        (_slow, "slow"),
        (_tally, "tally"),
        (_bad_tally, "bad_tally"),
    ):
        tools.register_function(fn, name=name, description=name)
    tools.register_function(
        _mail, name="mail", description="mail", requires_approval=True
    )
    return tools


@pytest.fixture(autouse=True)
def _reset():
    CALLS.clear()
    _SLOW_DONE.clear()
    yield
    CALLS.clear()


def _branches(*targets: str, **overrides: Any) -> dict[str, Any]:
    names = {"search": "query", "lookup": "topic", "boom": "query", "slow": "query"}
    config = _parallel(
        branches=[{"target": t, "inputs": {names[t]: "x"}} for t in targets],
        **overrides,
    )
    del config["map"]
    return config


def _statuses(api: API, frame: str) -> list[str]:
    return [f"{e['status']}/{e['reason']}" for e in _entries(api, frame)]


def _map(**overrides: Any) -> dict[str, Any]:
    return _parallel(**overrides)


async def _run(config: dict[str, Any], **context: Any):
    api, cid, frame = await _api(config, tools=_tools(), context=context or None)
    await api.aadvance(cid)
    return api, cid, frame


class TestCoreLoadsTheFields:
    def test_a_quorum_above_the_number_of_branches_is_refused(self) -> None:
        """A fixed list knows its size at load; a ``map`` does not (runtime)."""
        config = _branches("search", "lookup")
        config["join"] = {"quorum": 3}
        with pytest.raises(ValidationError, match="quorum"):
            ParallelStateConfig.model_validate(config)
        config["join"] = {"quorum": 2}
        ParallelStateConfig.model_validate(config)
        ParallelStateConfig.model_validate(_map(join={"quorum": 9}))


class TestAnyStopsTheLaunching:
    async def test_a_failure_before_the_first_ok_does_not_end_the_launching(
        self,
    ) -> None:
        config = _branches("boom", "boom", "search", "search", join="any")
        config["max_concurrency"] = 1
        api, _, frame = await _run(config)
        assert CALLS == ["boom:x", "boom:x", "search:x"]
        assert _record(api, frame)["status"] == "ok"
        assert _statuses(api, frame) == [
            "failed/unexpected_error",
            "failed/unexpected_error",
            "ok/None",
            "aborted/cancelled",
        ]

    async def test_no_ok_at_all_fails_the_state_and_every_entry_is_its_own(
        self,
    ) -> None:
        config = _branches("boom", "boom", join="any")
        api, _, frame = await _run(config)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "branch_failed")
        assert _statuses(api, frame) == ["failed/unexpected_error"] * 2


class TestQuorum:
    async def test_failures_do_not_count_toward_the_quorum(self) -> None:
        config = _branches(
            "boom", "search", "boom", "search", "search", join={"quorum": 2}
        )
        config["max_concurrency"] = 1
        api, _, frame = await _run(config)
        assert CALLS == ["boom:x", "search:x", "boom:x", "search:x"]
        assert _record(api, frame)["status"] == "ok"
        assert _statuses(api, frame)[-1] == "aborted/cancelled"

    async def test_a_quorum_that_cannot_be_met_runs_everything_and_fails(self) -> None:
        config = _branches("search", "boom", "boom", join={"quorum": 2})
        api, _, frame = await _run(config)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "branch_failed")
        assert len(CALLS) == 3
        assert _statuses(api, frame) == [
            "ok/None",
            "failed/unexpected_error",
            "failed/unexpected_error",
        ]

    async def test_a_quorum_over_a_short_map_fails_not_hangs(self) -> None:
        config = _map(join={"quorum": 5})
        api, _, frame = await _run(config, queries=["a", "b"])
        assert _record(api, frame)["reason"] == "branch_failed"
        assert len(_entries(api, frame)) == 2


class TestAllLowersTheStatus:
    async def test_a_cancel_token_stays_failed_cancelled_under_the_default(
        self,
    ) -> None:
        """The loser of a cancel token is not a loser of the join: its wire shape is unchanged."""
        from fsm_llm.engine.context import CancelToken, RunContext

        token = CancelToken()
        started = threading.Event()

        def stop_after_first(query: str) -> str:
            """Set the token."""
            CALLS.append(query)
            token.cancel()
            started.set()
            return query

        tools = ToolRegistry()
        tools.register_function(stop_after_first, name="search", description="s")
        api, cid, frame = await _api(
            _map(max_concurrency=1),
            tools=tools,
            context_run=RunContext(cancel=token),
        )
        await api.aadvance(cid)
        assert CALLS == ["a"]
        assert _statuses(api, frame) == [
            "ok/None",
            "failed/cancelled",
            "failed/cancelled",
        ]


class TestAStartedBranchKeepsRunning:
    """Known limit (the cancel hazard of ``aoffload``): a thread is never interrupted."""


class TestAggregate:
    async def test_it_runs_after_a_failed_join_on_what_came(self) -> None:
        config = _branches(
            "search", "boom", aggregate="tally", returns={"n": "aggregate.ok"}
        )
        api, _, frame = await _run(config)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "branch_failed")
        assert record["aggregate"]["value"]["ok"] == 1
        assert api.fsm_manager.copy_raw_context_data(frame)["n"] == 1

    async def test_an_unknown_aggregate_fails_the_state_before_any_branch_runs(
        self,
    ) -> None:
        """The ``unknown_target`` rule of the call kind, for the whole state. Kills: branches that
        run first and fail afterwards, a marker written for a state that never started."""
        config = _map(aggregate="nosuchtool")
        api, _, frame = await _run(config)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "unknown_target")
        assert "started" not in record
        assert CALLS == []

    async def test_a_failed_aggregate_fails_the_state_with_its_reason_only(
        self,
    ) -> None:
        config = _map(
            aggregate="bad_tally", returns={"hits": "value", "n": "aggregate.ok"}
        )
        api, _, frame = await _run(config)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "unexpected_error")
        assert record["aggregate"] == {
            "status": "failed",
            "reason": "unexpected_error",
            "value": None,
        }
        assert "secret detail" not in repr(record)
        data = api.fsm_manager.copy_raw_context_data(frame)
        assert (
            "hits" in data and "n" not in data
        )  # the whole list merged, the aggregate not
        assert CALLS.count("bad_tally") == 1

    async def test_an_aggregate_field_that_is_missing_is_return_keys_missing(
        self,
    ) -> None:
        config = _map(aggregate="tally", returns={"n": "aggregate.nope"})
        api, _, frame = await _run(config)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "return_keys_missing")
        assert "n" not in api.fsm_manager.copy_raw_context_data(frame)

    async def test_an_aggregate_that_returns_null_and_is_not_read_leaves_the_state_ok(
        self,
    ) -> None:
        config = _branches(
            "search", "lookup", aggregate="nothing", returns={"all": "value"}
        )
        api, _, frame = await _run(config)
        assert _record(api, frame)["status"] == "ok"

    async def test_a_flagged_aggregate_refuses_the_state_and_runs_nothing(self) -> None:
        tools = _tools()
        tools.register_function(
            _tally,
            name="gated_tally",
            description="gated",
            requires_approval=True,
        )
        api, cid, frame = await _api(_map(aggregate="gated_tally"), tools=tools)
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "approval_required")
        assert CALLS == []
