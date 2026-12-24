"""The one push body (``StackMixin._apush``): its two modes and a cancel in the child's greeting.

The greeting of the pushed child awaits its model call, so a cancel can land there; a cancelled
push leaves no orphan child, no ``_pending_push_ids`` entry, no registered temp definition, the
turn gate free and the parent as it was, and it is never swallowed. Rows use events and bounded
waits, never sleeps or the clock.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.testing import ScriptedLLM
from tests.conftest import current_timing_factor
from tests.test_fsm_llm.support import (
    apush_frame,
    push_frame,
)
from tests.test_fsm_llm.test_async_engine import _CHAT, _CHILD

# seconds: a wait that would hang fails instead (scaled under a tracer)
_BOUND = 10 * current_timing_factor()


class _Parked(ScriptedLLM):
    """After ``arm()`` the first ``agenerate_response`` sets ``entered`` and waits for ever
    (until the task is cancelled); every other call answers like a ``ScriptedLLM``."""

    armed = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.entered = asyncio.Event()

    def arm(self) -> None:
        self.armed = True

    async def agenerate_response(self, request):
        if self.armed:
            self.armed = False
            self.entered.set()
            await asyncio.Event().wait()
        return await super().agenerate_response(request)


async def _api(cls=ScriptedLLM, **kwargs):
    llm = cls(default_response="r")
    api = API.from_definition(_CHAT(), llm_interface=llm, **kwargs)
    cid, _ = await api.astart_conversation()
    return api, llm, cid


class TestTheTwoModes:
    def test_sync_mode_needs_no_loop_and_keeps_its_patch(self):
        """No event loop runs here, and a patch of the manager's SYNC ``start_conversation``
        still intercepts the push. Kills: a body that awaits the async twin in sync mode."""
        api = API.from_definition(
            _CHAT(), llm_interface=ScriptedLLM(default_response="r")
        )
        cid, _ = api.start_conversation()
        manager = api.fsm_manager
        calls: list[str] = []
        real = manager.start_conversation

        def spy(fsm_id, *args, **kwargs):
            calls.append(fsm_id)
            return real(fsm_id, *args, **kwargs)

        manager.start_conversation = spy  # type: ignore[method-assign]
        try:
            assert push_frame(api, cid, _CHILD()) == "r"
        finally:
            del manager.start_conversation
        assert len(calls) == 1 and api.get_stack_depth(cid) == 2

    async def test_async_mode_awaits_the_manager_twin(self):
        """In async mode the hop is the manager's ``astart_conversation``."""
        api, _, cid = await _api()
        manager = api.fsm_manager
        calls: list[str] = []
        real = manager.astart_conversation

        async def spy(fsm_id, *args, **kwargs):
            calls.append(fsm_id)
            return await real(fsm_id, *args, **kwargs)

        manager.astart_conversation = spy  # type: ignore[method-assign]
        try:
            await apush_frame(api, cid, _CHILD())
        finally:
            del manager.astart_conversation
        assert len(calls) == 1


async def _cancel_greeting(api, llm, cid) -> asyncio.Task:
    """Start a push whose greeting parks, cancel it there, return the cancelled task."""
    llm.arm()
    task = asyncio.create_task(apush_frame(api, cid, _CHILD()))
    await asyncio.wait_for(llm.entered.wait(), _BOUND)
    task.cancel()
    await asyncio.wait({task}, timeout=_BOUND)
    assert task.cancelled()  # never swallowed, never converted
    return task


class TestACancelledPush:
    async def test_the_parent_and_a_retry_work_after_the_cancel(self):
        api, llm, cid = await _api(_Parked)
        await _cancel_greeting(api, llm, cid)
        assert await api.aconverse("again", cid) == "r"
        assert await apush_frame(api, cid, _CHILD()) == "r"
        assert api.get_stack_depth(cid) == 2
        assert not api._pending_push_ids

    async def test_the_stack_lock_is_never_held_while_the_greeting_waits(self):
        """Kills: ``_stack_lock`` held across the manager call (a suspended task would hold a
        plain thread lock that every sibling needing the stack then blocks the loop on)."""
        api, llm, cid = await _api(_Parked)
        llm.arm()
        task = asyncio.create_task(apush_frame(api, cid, _CHILD()))
        await asyncio.wait_for(llm.entered.wait(), _BOUND)
        try:
            assert api._stack_lock.acquire(blocking=False)
            api._stack_lock.release()
            assert api.get_stack_depth(cid) == 1  # a sibling reader is not blocked
        finally:
            task.cancel()
            await asyncio.wait({task}, timeout=_BOUND)

    async def test_the_cancel_is_not_converted_into_an_error(self):
        """Kills: an ``except BaseException`` (or a bare ``except``) around the body that turns
        the cancel into an ``FSMError`` or a normal return."""
        api, llm, cid = await _api(_Parked)
        task = await _cancel_greeting(api, llm, cid)
        with pytest.raises(asyncio.CancelledError):
            await task
