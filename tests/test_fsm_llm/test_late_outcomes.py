"""The outcome of a call that outlived its conversation never reopens the log."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm.test_call_executor import _initial_call
from tests.test_fsm_llm.test_call_state import _call, _parent


class _Parked:
    """A host body that says it is in and waits to be let go."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.entered = threading.Event()
        self.gate = threading.Event()
        self.left = threading.Event()

    def __call__(self, *_: Any) -> Any:
        self.entered.set()
        self.gate.wait(10)
        self.left.set()
        return self.answer


async def _cancelled_inside(parked: _Parked, *, ask: bool, log: EventLog):
    """A conversation whose turn was cancelled while the tool, or the approver, was busy."""
    tools = ToolRegistry()
    tools.register_function(
        (lambda: "sent") if ask else (lambda: parked()),
        name="mail",
        description="mail",
        requires_approval=ask,
    )
    fsm = _initial_call(_parent(_call(target="mail", inputs=[])))
    api = API.from_definition(
        fsm,
        llm_interface=ScriptedLLM(default_response="r"),
        tools=tools,
        approver=HumanInTheLoop(approval_callback=parked) if ask else None,
        event_log=log,
    )
    conversation_id, _ = await api.astart_conversation({})
    turn = asyncio.create_task(api.aadvance(conversation_id))
    assert await asyncio.to_thread(parked.entered.wait, 10)
    turn.cancel()
    await asyncio.gather(turn, return_exceptions=True)
    return api, conversation_id


async def _let_go(parked: _Parked) -> None:
    parked.gate.set()
    assert await asyncio.to_thread(parked.left.wait, 10)
    await asyncio.sleep(0.2)  # the worker writes its outcome after the body returned


@pytest.mark.parametrize("ask", [False, True], ids=["tool", "approval"])
async def test_a_late_outcome_leaves_an_ended_conversation_ended(tmp_path, ask):
    log, parked = EventLog(tmp_path), _Parked(True)
    api, conversation_id = await _cancelled_inside(parked, ask=ask, log=log)
    api.end_conversation(conversation_id)
    assert conversation_id not in log._live
    await _let_go(parked)
    assert conversation_id not in log._live


@pytest.mark.parametrize("ask", [False, True], ids=["tool", "approval"])
async def test_a_detached_conversation_resumes_after_a_late_outcome(tmp_path, ask):
    log, parked = EventLog(tmp_path), _Parked(True)
    api, conversation_id = await _cancelled_inside(parked, ask=ask, log=log)
    api.detach(conversation_id)
    await _let_go(parked)
    api.resume(conversation_id)
    assert api.get_current_state(conversation_id)
