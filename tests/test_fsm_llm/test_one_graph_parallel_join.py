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
from fsm_llm.core.definitions import FSMDefinition, ParallelStateConfig
from fsm_llm.core.definitions.fsm import definition_canonical
from fsm_llm.core.definitions.schema import FIELD_VERSIONS, newer_fields
from fsm_llm.testing import ScriptedLLM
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
    _definition,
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
    def test_join_and_aggregate_are_registered_at_5_0(self) -> None:
        """Kills: a field missing from the table (a definition at 4.4 would load it)."""
        assert FIELD_VERSIONS["ParallelStateConfig.join"] == "5.0"
        assert FIELD_VERSIONS["ParallelStateConfig.aggregate"] == "5.0"
        data = _definition(
            _parallel(join="any", aggregate="tally", returns={"n": "aggregate.ok"})
        )
        data["version"] = "4.4"
        findings = newer_fields(FSMDefinition(**data))
        assert ("State", "parallel") in {(f.model, f.field) for f in findings}

    @pytest.mark.parametrize(
        "join", ["all", "any", {"quorum": 1}, {"quorum": 3}], ids=str
    )
    def test_the_three_join_forms_load(self, join: Any) -> None:
        config = ParallelStateConfig.model_validate(_map(join=join))
        assert config.join == join

    @pytest.mark.parametrize(
        "join",
        [
            "first",
            "",
            {"quorum": 0},
            {"quorum": -1},
            {"quorum": True},
            {"quorum": 1.5},
            {"count": 2},
            {"quorum": 2, "extra": 1},
            2,
            [],
        ],
        ids=repr,
    )
    def test_any_other_join_is_refused(self, join: Any) -> None:
        with pytest.raises(ValidationError, match="join"):
            ParallelStateConfig.model_validate(_map(join=join))

    def test_a_quorum_above_the_number_of_branches_is_refused(self) -> None:
        """A fixed list knows its size at load; a ``map`` does not (runtime)."""
        config = _branches("search", "lookup")
        config["join"] = {"quorum": 3}
        with pytest.raises(ValidationError, match="quorum"):
            ParallelStateConfig.model_validate(config)
        config["join"] = {"quorum": 2}
        ParallelStateConfig.model_validate(config)
        ParallelStateConfig.model_validate(_map(join={"quorum": 9}))

    def test_aggregate_outputs_need_an_aggregate_and_a_real_output_name(self) -> None:
        with pytest.raises(ValidationError, match="aggregate"):
            ParallelStateConfig.model_validate(_map(returns={"n": "aggregate.ok"}))
        for bad in ("aggregate.", "value.x", "aggregates", "entries"):
            with pytest.raises(ValidationError, match="outputs"):
                ParallelStateConfig.model_validate(
                    _map(aggregate="tally", returns={"n": bad})
                )
        ok = ParallelStateConfig.model_validate(
            _map(
                aggregate="tally",
                returns={"a": "value", "b": "aggregate", "c": "aggregate.ok"},
            )
        )
        assert ok.aggregate == "tally"

    def test_the_aggregate_name_is_an_executable_id(self) -> None:
        with pytest.raises(ValidationError):
            ParallelStateConfig.model_validate(_map(aggregate="two words"))
        with pytest.raises(ValidationError):
            ParallelStateConfig.model_validate(_map(aggregate=""))

    def test_a_state_that_omits_them_keeps_its_identity(self) -> None:
        """Both default to ``None``, so the canonical text (the ``fsm_id``) is the old one.
        Kills: a default of ``"all"``, which would move every parallel definition."""
        fsm = FSMDefinition.model_validate(_definition())
        _, text = definition_canonical(fsm)
        assert "join" not in text and "aggregate" not in text
        dump = fsm.model_dump(exclude_defaults=True)["states"]["work"]["parallel"]
        assert "join" not in dump and "aggregate" not in dump

    def test_the_loader_edge_rule_holds_for_a_state_that_joins_and_aggregates(
        self,
    ) -> None:
        """The records are the old shapes (``ok``, ``failed/branch_failed``,
        ``aborted/cancelled``), so the rule is the same and still bites."""
        config = _parallel(join="any", aggregate="tally", returns={"n": "aggregate.ok"})
        FSMDefinition.model_validate(_definition(config))
        early = {
            "target_state": "done",
            "description": "too early",
            "priority": 0,
            "conditions": [
                {
                    "description": "x",
                    "requires_context_keys": ["parallel_result"],
                    "logic": {"!=": [{"var": "parallel_result.status"}, "x"]},
                }
            ],
        }
        raw = _definition(config)
        raw["states"]["work"]["transitions"].insert(0, early)
        with pytest.raises(ValueError, match="fires before"):
            FSMDefinition.model_validate(raw)


class TestAnyStopsTheLaunching:
    async def test_the_first_ok_ends_the_launching_and_the_rest_are_aborted(
        self,
    ) -> None:
        """Kills: a join that never stops the launching (all four would run), a loser recorded
        ``failed``, a missing entry."""
        config = _map(join="any", max_concurrency=1)
        api, cid, frame = await _run(config, queries=list("abcd"))
        assert CALLS == ["search:a"]
        record = _record(api, frame)
        assert (record["status"], record.get("reason")) == ("ok", None)
        assert _statuses(api, frame) == [
            "ok/None",
            "aborted/cancelled",
            "aborted/cancelled",
            "aborted/cancelled",
        ]
        assert [e["value"] for e in _entries(api, frame)] == ["hit:a", None, None, None]
        await api.aadvance(cid)  # the next step takes the edge of an ok record
        assert api.fsm_manager.get_conversation_state(frame) == "done"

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

    async def test_a_branch_that_cannot_run_counts_as_no_ok(self) -> None:
        config = _parallel(
            branches=[
                {"target": "nosuchtool", "inputs": ["queries"]},
                {"target": "search", "inputs": {"query": "x"}},
                {"target": "search", "inputs": {"query": "y"}},
            ],
            join="any",
            max_concurrency=1,
        )
        del config["map"]
        api, _, frame = await _run(config)
        assert CALLS == ["search:x"]
        assert _statuses(api, frame) == [
            "failed/unknown_target",
            "ok/None",
            "aborted/cancelled",
        ]
        assert _record(api, frame)["status"] == "ok"

    async def test_a_sync_caller_stops_the_launching_too(self) -> None:
        """The inline sync path and the private-loop path both read the one predicate."""
        for limit in (1, 3):
            CALLS.clear()
            api = API.from_definition(
                _definition(_map(join="any", max_concurrency=limit)),
                llm_interface=ScriptedLLM(default_response="r"),
                tools=_tools(),
            )
            cid, _ = api.start_conversation({"queries": list("abcdef")})
            frame = api.conversation_stacks[cid][0].conversation_id
            api.advance(cid)
            assert _record(api, frame)["status"] == "ok"
            entries = _entries(api, frame)
            assert len(entries) == 6
            ran = [e for e in entries if e["status"] == "ok"]
            assert 1 <= len(ran) <= limit
            assert {e["reason"] for e in entries if e["status"] != "ok"} == {
                "cancelled"
            }
            assert len(CALLS) == len(ran)


class TestQuorum:
    async def test_the_nth_ok_ends_the_launching(self) -> None:
        config = _map(join={"quorum": 2}, max_concurrency=1)
        api, _, frame = await _run(config, queries=list("abcd"))
        assert CALLS == ["search:a", "search:b"]
        assert _record(api, frame)["status"] == "ok"
        assert _statuses(api, frame) == [
            "ok/None",
            "ok/None",
            "aborted/cancelled",
            "aborted/cancelled",
        ]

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
    @pytest.mark.parametrize("join", [None, "all"])
    async def test_one_failure_fails_the_whole_and_every_branch_runs(
        self, join: Any
    ) -> None:
        """Kills: an early stop under ``all`` (the default must run every branch, as it always
        did), a status that reads one ok."""
        config = _branches("search", "boom", "lookup", "search", max_concurrency=1)
        if join is not None:
            config["join"] = join
        api, _, frame = await _run(config)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "branch_failed")
        assert len(CALLS) == 4
        assert _statuses(api, frame) == [
            "ok/None",
            "failed/unexpected_error",
            "ok/None",
            "ok/None",
        ]

    async def test_every_ok_is_ok_and_there_is_one_entry_per_branch(self) -> None:
        config = _map(join="all")
        api, _, frame = await _run(config)
        assert _record(api, frame)["status"] == "ok"
        assert len(_entries(api, frame)) == 3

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

    async def test_a_branch_started_before_the_join_was_met_runs_to_its_end(
        self,
    ) -> None:
        """A slow branch and a fast one start together; the fast one meets ``any``. The slow one
        was already running, so it ends its work and its entry is recorded as it came (ok), while
        the branch that had not started is the one aborted. Kills: an entry for a started branch
        that is dropped or marked aborted, a join that returns before its started threads end."""
        config = _branches("slow", "lookup", "search", join="any", max_concurrency=2)
        api, _, frame = await _run(config)
        assert _SLOW_DONE == ["x"]  # the slow thread was not interrupted
        assert sorted(CALLS) == ["lookup:x", "slow:x"]
        assert _statuses(api, frame) == ["ok/None", "ok/None", "aborted/cancelled"]
        assert _record(api, frame)["status"] == "ok"


class TestAggregate:
    async def test_it_runs_once_with_every_entry_and_its_value_is_returned(
        self,
    ) -> None:
        config = _map(
            aggregate="tally",
            returns={"hits": "value", "summary": "aggregate", "n": "aggregate.ok"},
        )
        api, _, frame = await _run(config)
        assert CALLS.count("tally:3") == 1 and len(CALLS) == 4
        record = _record(api, frame)
        assert record["status"] == "ok"
        assert record["aggregate"] == {
            "status": "ok",
            "reason": None,
            "value": {
                "ok": 3,
                "states": ["ok/None"] * 3,
                "values": ["hit:a", "hit:b", "hit:c"],
            },
        }
        data = api.fsm_manager.copy_raw_context_data(frame)
        assert data["n"] == 3
        assert data["summary"]["ok"] == 3
        assert [e["value"] for e in data["hits"]] == ["hit:a", "hit:b", "hit:c"]
        assert len(record["value"]) == 3  # the entries stay one per branch

    async def test_it_sees_the_dropped_entries_after_a_join(self) -> None:
        config = _map(join="any", max_concurrency=1, aggregate="tally")
        api, _, frame = await _run(config)
        record = _record(api, frame)
        assert record["aggregate"]["value"]["states"] == [
            "ok/None",
            "aborted/cancelled",
            "aborted/cancelled",
        ]
        assert CALLS == ["search:a", "tally:3"]

    async def test_it_runs_after_a_failed_join_on_what_came(self) -> None:
        config = _branches(
            "search", "boom", aggregate="tally", returns={"n": "aggregate.ok"}
        )
        api, _, frame = await _run(config)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "branch_failed")
        assert record["aggregate"]["value"]["ok"] == 1
        assert api.fsm_manager.copy_raw_context_data(frame)["n"] == 1

    async def test_the_sync_name_runs_it_with_no_event_loop(self) -> None:
        api = API.from_definition(
            _definition(
                _map(aggregate="tally", returns={"n": "aggregate.ok"}),
            ),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=_tools(),
        )
        cid, _ = api.start_conversation({"queries": ["a", "b"]})
        frame = api.conversation_stacks[cid][0].conversation_id
        api.advance(cid)
        assert _record(api, frame)["aggregate"]["status"] == "ok"
        assert api.fsm_manager.copy_raw_context_data(frame)["n"] == 2
        assert CALLS.count("tally:2") == 1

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

    @pytest.mark.parametrize("output", ["aggregate", "aggregate.ok"])
    async def test_an_aggregate_that_returns_null_is_return_keys_missing(
        self, output: str
    ) -> None:
        """The same rule as a primitive call that returns null. Kills: a null value read as
        "the aggregate failed", which left the state ``ok`` with the return silently missing."""
        config = _branches(
            "search",
            "lookup",
            aggregate="nothing",
            returns={"all": "value", "best": output},
        )
        api, _, frame = await _run(config)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "return_keys_missing")
        assert record["aggregate"] == {"status": "ok", "reason": None, "value": None}
        data = api.fsm_manager.copy_raw_context_data(frame)
        assert "best" not in data and "all" not in data
        assert CALLS.count("nothing") == 1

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

    async def test_a_record_with_the_marker_never_runs_the_aggregate_again(
        self,
    ) -> None:
        """One ``started`` marker covers the aggregate: a state that carries it ends
        ``run_lost`` and neither a branch nor the aggregate runs."""
        api, cid, frame = await _api(_map(aggregate="tally"), tools=_tools())
        data = api.fsm_manager.copy_raw_context_data(frame)
        assert data.get("parallel_result") is None
        api.fsm_manager.update_conversation_context(
            frame,
            {
                "parallel_result": {
                    "status": "running",
                    "state": "work",
                    "mode": "parallel",
                    "started": True,
                }
            },
        )
        await api.aadvance(cid)
        assert _record(api, frame)["reason"] == "run_lost"
        assert CALLS == []
