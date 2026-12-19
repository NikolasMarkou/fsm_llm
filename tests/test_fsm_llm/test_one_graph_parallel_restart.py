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


class TestACrashOffsetSweep:
    """The record a crash can leave is one of three, and each ends the same way."""
