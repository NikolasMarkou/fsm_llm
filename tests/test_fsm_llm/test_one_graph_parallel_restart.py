"""A ``parallel`` state across a restart, a resume, a fork and the event log (plan e2f26d0e, 9.3).

The restart rule is the call kind's: the record carries ONE ``started`` marker for the whole
fan-out, and a record with the marker is never run again (``failed/run_lost``), whatever ended
the run (a cancel, a snapshot taken mid-run, a crash that left the log). The event log sees each
branch through the tool seam and nothing else. Offline.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm.test_one_graph_parallel import (
    CALLS,
    _parallel,
    _record,
    _reset,  # noqa: F401  (autouse fixture of that module, re-used here)
    _tools,
)
from tests.test_fsm_llm.test_one_graph_parallel_form import _definition

_CONTEXT = {"queries": ["a", "b", "c"]}


def _api(log: EventLog | None, tools: ToolRegistry | None = None, **kwargs: Any) -> API:
    if log is not None:
        kwargs["event_log"] = log
    return API.from_definition(
        _definition(_parallel(max_concurrency=1)),
        llm_interface=ScriptedLLM(default_response="r"),
        tools=_tools() if tools is None else tools,
        **kwargs,
    )


class TestTheEventLogSeesEachBranchOnce:
    async def test_one_call_and_one_result_per_branch_under_the_parents_frame(
        self, tmp_path
    ):
        with EventLog(tmp_path / "log") as log:
            api = _api(log)
            cid, _ = await api.astart_conversation(dict(_CONTEXT))
            await api.aadvance(cid)
            events = list(log.read(cid))
        calls = [e for e in events if e["type"] == "tool/call"]
        results = [e for e in events if e["type"] == "tool/result"]
        assert len(calls) == len(results) == 3
        assert {e["frame"] for e in calls + results} == {0}
        assert "run/start" not in {e["type"] for e in events}
        # one marker write and one final write, each a context/record of the parent
        sources = [e.get("source") for e in events if e["type"] == "context/record"]
        assert sources.count("update_context") == 2

    async def test_a_logged_run_ends_with_the_same_data_as_an_unlogged_one(
        self, tmp_path
    ):
        plain = _api(None)
        pid, _ = await plain.astart_conversation(dict(_CONTEXT))
        await plain.aadvance(pid)
        plain_data = plain.fsm_manager.copy_raw_context_data(
            plain.conversation_stacks[pid][0].conversation_id
        )
        with EventLog(tmp_path / "log") as log:
            api = _api(log)
            cid, _ = await api.astart_conversation(dict(_CONTEXT))
            await api.aadvance(cid)
            data = api.fsm_manager.copy_raw_context_data(
                api.conversation_stacks[cid][0].conversation_id
            )
        for key in ("hits", "parallel_result"):
            assert data[key] == plain_data[key]

    async def test_a_sync_run_writes_the_same_events_as_an_async_one(self, tmp_path):
        def shape(events: list[dict[str, Any]]) -> list[str]:
            return [e["type"] for e in events]

        with EventLog(tmp_path / "a") as log:
            api = _api(log)
            cid, _ = await api.astart_conversation(dict(_CONTEXT))
            await api.aadvance(cid)
            asynchronous = shape(list(log.read(cid)))
        CALLS.clear()

        def sync_run() -> list[str]:
            with EventLog(tmp_path / "s") as log:
                api = _api(log)
                cid, _ = api.start_conversation(dict(_CONTEXT))
                api.advance(cid)
                return shape(list(log.read(cid)))

        synchronous = await asyncio.to_thread(sync_run)
        assert synchronous == asynchronous


class TestAResumeAfterACancelNeverRerunsABranch:
    async def test_the_log_restores_the_running_record_with_its_marker(self, tmp_path):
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
        with EventLog(tmp_path / "log") as log:
            api = _api(log, tools)
            cid, _ = await api.astart_conversation(dict(_CONTEXT))
            task = asyncio.ensure_future(api.aadvance(cid))
            await asyncio.to_thread(started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            await asyncio.sleep(0.1)  # the started branch ends on its thread
            api.close()
        assert CALLS == ["hold:a"]
        with EventLog(tmp_path / "log") as log2:
            again = _api(log2, tools)
            resumed, _ = again.resume(cid)
            frame = again.conversation_stacks[resumed][0].conversation_id
            before = _record(again, frame)
            assert before["status"] == "running" and before["started"] is True
            await again.aadvance(resumed)
            assert _record(again, frame)["reason"] == "run_lost"
            again.close()
        assert CALLS == ["hold:a"]  # nothing ran again


class TestAForkApplyingItsOwnBranches:
    async def test_a_fork_of_the_arrival_turn_runs_the_branches_once_in_the_fork(
        self, tmp_path
    ):
        with EventLog(tmp_path / "log") as log:
            api = _api(log)
            cid, _ = await api.astart_conversation(dict(_CONTEXT))
            await api.aadvance(cid)
            assert len(CALLS) == 3
            forked, _ = api.fork(cid, at_turn=1)
            frame = api.conversation_stacks[forked][0].conversation_id
            before = _record(api, frame)
            assert before["status"] == "running" and "started" not in before
            # one entry: the start-of-entry settle applies the request, the turn takes the edge
            await api.aadvance(forked)
            assert len(CALLS) == 6
            assert _record(api, frame)["status"] == "ok"
            assert api.has_conversation_ended(forked)
            assert len(CALLS) == 6  # applied once, not again


class TestACrashOffsetSweep:
    """The record a crash can leave is one of three, and each ends the same way."""

    @pytest.mark.parametrize(
        ("record", "ran", "reason"),
        [
            # decided, nothing started: the branches run, once
            ({"status": "running", "state": "work", "mode": "parallel"}, 3, None),
            # started, the final write never landed: never run again
            (
                {
                    "status": "running",
                    "state": "work",
                    "mode": "parallel",
                    "started": True,
                },
                0,
                "run_lost",
            ),
            # a final record already there: nothing to apply
            (
                {"status": "ok", "state": "work", "mode": "parallel", "value": []},
                0,
                None,
            ),
        ],
    )
    async def test_each_leftover_ends_once(
        self, record: dict[str, Any], ran: int, reason: str | None
    ):
        api = _api(None)
        cid, _ = await api.astart_conversation(dict(_CONTEXT))
        frame = api.conversation_stacks[cid][0].conversation_id
        api.update_context(cid, {"parallel_result": record})
        await api.aadvance(cid)
        assert len(CALLS) == ran
        if reason is not None:
            assert _record(api, frame)["reason"] == reason
        assert api.has_conversation_ended(cid)  # one entry ends it: nothing runs again
