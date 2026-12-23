"""``end_conversation`` re-checks registration after the gate; a cancelled start leaves nothing.

Two threads that end one conversation while a turn holds it: both wait on the gate, the
first to get it removes the conversation, so the second must find the conversation gone
and raise the not-found error of a sequential second end (and, when the id was started
again meanwhile, no teardown of the NEW conversation). A start whose arrival effects or
greeting raise ``asyncio.CancelledError`` leaves no instance and no lock registered, like
an interrupt. Rows use events and bounded waits, never sleeps for ordering.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from fsm_llm.core.definitions import FSMDefinition, FSMError
from fsm_llm.engine.fsm.manager import FSMManager
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm.test_turn_gate import _FSM, _wait_queued

_BOUND = 10  # seconds: a wait that would hang fails instead


def _manager() -> FSMManager:
    definition = FSMDefinition(**_FSM)
    return FSMManager(
        fsm_loader=lambda _id: definition,
        llm_interface=ScriptedLLM(default_response="hi"),
    )


def _end(manager: FSMManager, conversation_id: str, results: dict, name: str) -> None:
    try:
        manager.end_conversation(conversation_id)
        results[name] = None
    except BaseException as error:  # the row reads what the thread saw
        results[name] = error


class TestConcurrentEnd:
    def test_the_second_end_raises_not_found_and_the_first_ends_once(self):
        manager = _manager()
        cid, _ = manager.start_conversation("fsm")
        gate = manager._conversation_locks[cid]
        assert gate.acquire(blocking=False)  # a turn holds the conversation
        results: dict = {}
        first = threading.Thread(
            target=_end, args=(manager, cid, results, "first"), name="first"
        )
        first.start()
        _wait_queued(gate, 1)
        second = threading.Thread(
            target=_end, args=(manager, cid, results, "second"), name="second"
        )
        second.start()
        _wait_queued(gate, 2)
        gate.release()  # the oldest waiter gets the gate
        first.join(_BOUND)
        second.join(_BOUND)
        assert not first.is_alive() and not second.is_alive()
        assert results["first"] is None
        assert isinstance(results["second"], FSMError)
        assert "not found" in str(results["second"])
        assert not manager.has_instance(cid)
        assert not manager._conversation_locks

    def test_a_sequential_second_end_still_raises_not_found(self):
        manager = _manager()
        cid, _ = manager.start_conversation("fsm")
        manager.end_conversation(cid)
        with pytest.raises(FSMError, match="not found"):
            manager.end_conversation(cid)


def _cancelling_manager() -> FSMManager:
    """A manager whose arrival effects of the initial state are cancelled."""
    manager = _manager()

    def boom(instance, conversation_id):
        raise asyncio.CancelledError()

    manager._pipeline.apply_arrival = boom  # type: ignore[method-assign]
    return manager


class TestCancelledStart:
    async def test_astart_conversation_leaves_nothing_and_re_raises(self):
        manager = _cancelling_manager()
        with pytest.raises(asyncio.CancelledError):
            await manager.astart_conversation("fsm")
        assert not manager.instances
        assert not manager._conversation_locks
        assert not manager._turn_budgets

    def test_start_conversation_leaves_nothing_and_re_raises(self):
        manager = _cancelling_manager()
        with pytest.raises(asyncio.CancelledError):
            manager.start_conversation("fsm", max_steps=3)
        assert not manager.instances
        assert not manager._conversation_locks
        assert not manager._turn_budgets
