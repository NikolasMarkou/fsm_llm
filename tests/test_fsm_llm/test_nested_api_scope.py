"""An ``API`` run inside the logged turn of another writes its own log, never the outer one (plan e2f26d0e, step 9.3).

``update_context`` and the model seam read the turn scope from a ContextVar, and a tool that
runs on a worker thread copies the Context of the turn that started it. Offline.
"""

from __future__ import annotations

import pytest

from fsm_llm import API
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm.test_one_graph_call_primitive import (
    _PUSHED,
    CALLS,
    _config,
    _definition,
)


@pytest.fixture(autouse=True)
def _clear_calls():
    CALLS.clear()
    yield
    CALLS.clear()


class TestANestedApiKeepsItsOwnLog:
    """plan e2f26d0e D-034: a tool that runs a turn of its OWN ``API`` runs under the
    turn scope of the outer log (a ContextVar its worker copied), so the inner model calls were
    written into the outer conversation's log and ``resume`` then failed on them."""

    async def test_an_inner_turn_writes_nothing_into_the_outer_log_and_resume_works(
        self, tmp_path
    ):
        from fsm_llm.runtime import EventLog

        def nested(topic: str) -> str:
            """Run a whole conversation of another API on its own log."""
            inner = API.from_definition(
                _PUSHED, llm_interface=ScriptedLLM(default_response="r")
            )
            inner_id, _ = inner.start_conversation()
            inner.converse("hello", inner_id)
            return topic

        tools = ToolRegistry()
        tools.register_function(nested, name="nested", description="nested")
        with EventLog(tmp_path / "log") as log:
            api = API.from_definition(
                _definition(_config("nested")),
                llm_interface=ScriptedLLM(default_response="r"),
                tools=tools,
                event_log=log,
            )
            cid, _ = await api.astart_conversation({"topic": "why"})
            await api.aadvance(cid)
            types = [e["type"] for e in log.read(cid)]
            api.close()
        assert "llm/request" not in types and "llm/response" not in types
        assert types.count("tool/call") == 1
        with EventLog(tmp_path / "log") as log2:
            again = API.from_definition(
                _definition(_config("nested")),
                llm_interface=ScriptedLLM(default_response="r"),
                tools=tools,
                event_log=log2,
            )
            resumed, _ = again.resume(cid)
            assert resumed == cid
            again.close()
