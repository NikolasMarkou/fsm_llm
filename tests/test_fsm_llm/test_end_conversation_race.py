"""``end_conversation`` re-checks registration after the gate; a cancelled START handler leaves nothing.

Plan 0bcc06f1, step 10. Two threads that end one conversation: the second waits on the gate
while the first runs the END handlers and removes the conversation, so it must find the
conversation gone and raise the not-found error of a sequential second end (no second END
handler pass; and, when the id was started again meanwhile, no teardown of the NEW
conversation). A START_CONVERSATION handler that raises ``asyncio.CancelledError`` (a
cancelled task's ``result()``) leaves no instance and no lock registered, like an interrupt.
Rows use events and bounded waits, never sleeps for ordering.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from fsm_llm.core.definitions import FSMError
from fsm_llm.engine.fsm.manager import FSMManager
from fsm_llm.handlers import HandlerTiming, create_handler
from tests.test_fsm_llm.test_event_log_resume import _manager
from tests.test_fsm_llm.test_turn_gate import _wait_queued

_BOUND = 10  # seconds: a wait that would hang fails instead


def _end(manager: FSMManager, conversation_id: str, results: dict, name: str) -> None:
    try:
        manager.end_conversation(conversation_id)
        results[name] = None
    except BaseException as error:  # the row reads what the thread saw
        results[name] = error


class TestConcurrentEnd:
    def test_the_second_end_raises_not_found_and_the_handlers_run_once(self):
        manager = _manager()
        runs: list[str] = []
        inside, release = threading.Event(), threading.Event()

        def on_end(context):
            runs.append(threading.current_thread().name)
            inside.set()
            assert release.wait(_BOUND)
            return {}

        manager.register_handler(
            create_handler("end").at(HandlerTiming.END_CONVERSATION).do(on_end)
        )
        cid, _ = manager.start_conversation("fsm")
        results: dict = {}
        first = threading.Thread(
            target=_end, args=(manager, cid, results, "first"), name="first"
        )
        first.start()
        assert inside.wait(_BOUND)
        second = threading.Thread(
            target=_end, args=(manager, cid, results, "second"), name="second"
        )
        second.start()
        _wait_queued(manager._conversation_locks[cid], 1)
        release.set()
        first.join(_BOUND)
        second.join(_BOUND)
        assert not first.is_alive() and not second.is_alive()
        assert results["first"] is None
        assert isinstance(results["second"], FSMError)
        assert "not found" in str(results["second"])
        assert runs == ["first"]
        assert not manager.has_instance(cid)
        assert not manager._conversation_locks

    def test_a_sequential_second_end_still_raises_not_found(self):
        manager = _manager()
        cid, _ = manager.start_conversation("fsm")
        manager.end_conversation(cid)
        with pytest.raises(FSMError, match="not found"):
            manager.end_conversation(cid)


def _cancelling_manager() -> FSMManager:
    manager = _manager()

    def boom(context):
        raise asyncio.CancelledError()

    manager.register_handler(
        create_handler("boom").at(HandlerTiming.START_CONVERSATION).do(boom)
    )
    return manager


class TestCancelledStartHandler:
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
