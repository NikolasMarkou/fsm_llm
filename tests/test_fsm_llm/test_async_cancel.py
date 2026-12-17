"""A cancelled async turn changes nothing (plan f150ec28, step 4, D-002).

The sweep runs a scripted turn once to count its model awaits N, then once per k in 1..N on a
double that parks the k-th await (``_Parking``), cancels the task there and checks what the
caller can see: state, data, metadata, working memory and history equal their pre-turn values,
the gate is free, no ERROR handler ran, a retry of the same turn answers like an uncancelled
run, and with the event log on the turn ends ``rolled_back``, every request has its end and a
fold of the log is the pre-turn conversation. A cancel is never swallowed: the task ends
cancelled. Rows use events and bounded waits, never sleeps or the clock.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from fsm_llm import API, FileSessionStore
from fsm_llm.core.definitions import (
    ConversationBusyError,
    DataExtractionResponse,
    FSMError,
    ResponseGenerationResponse,
    RunBudgetExceededError,
)
from fsm_llm.engine.kinds import ConversationExecutor, StateExecutor
from fsm_llm.handlers import HandlerTiming, create_handler
from fsm_llm.llm import LiteLLMInterface, LLMInterface
from fsm_llm.memory import WorkingMemory
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.stores import fold_session
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm.test_async_engine import (
    _CHAT,
    _CID,
    _RUN,
    _SCENARIOS,
    _VOLATILE,
    _collect,
    _Gated,
    _run_api,
    _stream_api,
    _Streaming,
)

_BOUND = 10  # seconds: a wait that would hang fails instead


class _Parking(_Streaming):
    """The ``at``-th model await after ``park`` (counted from 1; a stream chunk counts) sets
    ``entered``, runs ``dirty`` (the commits of a handler) and waits until it is cancelled."""

    calls = 0
    park_at = 0
    dirty: Any = None

    def park(self, at: int, dirty: Any = None) -> None:
        self.calls, self.park_at, self.dirty = 0, at, dirty
        self.entered.clear()

    async def _hop(self) -> None:
        self.calls += 1
        if self.calls == self.park_at:
            if self.dirty:
                self.dirty()
            self.entered.set()
            await asyncio.Event().wait()
        await super()._hop()


def _seen(api, cid) -> dict[str, Any]:
    """Everything a turn can touch that a caller can see (clock keys left out)."""
    instance = api.fsm_manager.instances[cid]
    context = instance.context
    memory = context.working_memory
    return {
        "state": instance.current_state,
        "data": {k: v for k, v in context.data.items() if k not in _VOLATILE},
        "metadata": dict(context.metadata),
        "memory": None if memory is None else memory.to_dict(),
        "history": list(context.conversation.exchanges),
        "visible": api.get_data(cid),
    }


def _dirty(api, cid):
    """Writes into every restorable place, as the commits of a handler would."""
    context = api.fsm_manager.instances[cid].context

    def write() -> None:
        context.data["junk"] = 1
        context.metadata["junk"] = 1
        context.working_memory.set("scratch", "junk", 1)

    return write


def _attach_memory(api, cid) -> None:
    api.fsm_manager.instances[cid].context.working_memory = WorkingMemory()


def _step(api, cid, message):
    return api.aadvance(cid) if message is None else api.aconverse(message, cid)


async def _cancel(llm: _Parking, work) -> asyncio.Task:
    """Run ``work`` until the parked await, cancel it there and return the cancelled task."""
    task = asyncio.create_task(work)
    await asyncio.wait_for(llm.entered.wait(), _BOUND)
    task.cancel()
    await asyncio.wait({task}, timeout=_BOUND)
    assert task.cancelled()  # never swallowed, never converted
    return task


def _gate_is_free(api, cid) -> bool:
    manager = api.fsm_manager
    return not manager._active_turns and not manager._conversation_locks[cid].locked()


async def _prepare(name, turn, log_dir=None, **api_kwargs):
    """A started conversation of a scenario with its first ``turn`` turns done, a working
    memory attached, and its double (script included) as it stands before the turn."""
    scenario = _SCENARIOS[name]
    llm = scenario.llm(_Parking)
    if log_dir is not None:
        api_kwargs["event_log"] = EventLog(log_dir)
    api = API.from_definition(scenario.fsm(), llm_interface=llm, **api_kwargs)
    cid, _ = await api.astart_conversation(scenario.context, _conversation_id=_CID)
    _attach_memory(api, cid)
    for _ in range(scenario.advance):
        await api.aadvance(cid)
    for message in scenario.turns[:turn]:
        await _step(api, cid, message)
    return api, llm, cid


#: (scenario, index of the swept turn): a field extraction, a bulk extraction, a
#: classification, the extraction after a transition and Pass 2 (plain); an AMBIGUOUS
#: classifier tie; a completion state; message-free steps.
_SWEPT = [("plain", 0), ("plain", 1), ("tie", 0), ("completion", 0), ("steps", 1)]


class TestTheSweep:
    @pytest.mark.parametrize("logged", [False, True])
    @pytest.mark.parametrize(("name", "turn"), _SWEPT)
    async def test_a_cancel_at_every_model_await_restores_the_pre_turn_conversation(
        self, name, turn, logged, tmp_path
    ):
        """Kills: no arm around Pass 1 (a committed transition and extraction survive), no pop
        of the user message (an orphan exchange), a release outside the ``finally`` (the gate
        stays held), an arm that catches ``Exception`` only (every k fails), an ERROR handler
        that runs on a cancel, a swallowed cancel."""
        message = _SCENARIOS[name].turns[turn]
        api, llm, cid = await _prepare(
            name, turn, tmp_path / "control" if logged else None
        )
        llm.park(-1)  # counts only
        expected = await _step(api, cid, message)
        awaits, after = llm.calls, _seen(api, cid)
        assert awaits > 0
        fired: list[str] = []  # the ERROR handlers of every run append here
        for k in range(1, awaits + 1):
            where = tmp_path / f"k{k}" if logged else None
            api, llm, cid = await _prepare(name, turn, where)
            api.register_handler(
                create_handler("errors")
                .at(HandlerTiming.ERROR)
                .do(lambda context: fired.append("error"))
            )
            before, script = _seen(api, cid), list(llm.replies)
            llm.park(k, _dirty(api, cid))
            await _cancel(llm, _step(api, cid, message))
            assert _seen(api, cid) == before, f"k={k}"
            assert _gate_is_free(api, cid) and fired == [], f"k={k}"
            if logged:
                self._the_log_shows_a_rolled_back_turn(api, cid, before)
            llm.park(-1)
            llm.replies[:] = script
            assert await _step(api, cid, message) == expected, f"k={k}"
            assert _seen(api, cid) == after, f"k={k}"

    @staticmethod
    def _the_log_shows_a_rolled_back_turn(api, cid, before) -> None:
        events = list(api.event_log.read(_CID))
        kinds = [e["type"] for e in events]
        assert [e["outcome"] for e in events if e["type"] == "turn/end"][-1] == (
            "rolled_back"
        )
        assert kinds.count("llm/request") == (
            kinds.count("llm/response") + kinds.count("provider/error")
        )
        assert kinds.count("provider/error") >= 1
        folded = fold_session(events, api.event_log.get_json)
        assert folded is not None
        assert folded.current_state == before["state"]
        assert folded.conversation_history == before["history"]


class TestWhatElseACancelLeaves:
    async def test_a_cancelled_turn_still_counts_against_a_lifetime_budget(self):
        """Kills: a charge that moves into the rolled-back part (the cancelled turn is free)."""
        llm = _Parking(default_response="ok")
        api = API.from_definition(_CHAT(), llm_interface=llm)
        cid, _ = await api.astart_conversation(max_steps=2)
        llm.park(1)
        await _cancel(llm, api.aconverse("one", cid))
        llm.park(-1)
        assert await api.aconverse("two", cid) == "ok"
        with pytest.raises(RunBudgetExceededError):
            await api.aconverse("three", cid)

    async def test_a_session_store_saves_nothing_for_a_cancelled_turn(self, tmp_path):
        """Kills: an auto-save that runs on the way out of a cancelled turn."""
        store = FileSessionStore(tmp_path)
        llm = _Parking(default_response="ok")
        api = API.from_definition(_CHAT(), llm_interface=llm, session_store=store)
        cid, _ = await api.astart_conversation()
        llm.park(1)
        await _cancel(llm, api.aconverse("one", cid))
        assert store.load(cid) is None

    async def test_a_cancelled_greeting_leaves_nothing_registered(self):
        """Kills: a greeting without a cancel arm (an instance, a lock and a budget stay under
        an id nobody holds, and the same id is refused as live)."""
        llm = _Parking(default_response="ok")
        api = API.from_definition(_CHAT(), llm_interface=llm)
        llm.park(1)
        await _cancel(llm, api.astart_conversation(max_steps=3, _conversation_id=_CID))
        manager = api.fsm_manager
        assert manager.instances == {} and manager._conversation_locks == {}
        assert manager._turn_budgets == {}
        llm.park(-1)
        assert (await api.astart_conversation(_conversation_id=_CID))[0] == _CID


class _SyncOnly(LLMInterface):
    """A sync-only interface: its async twins are the default ones, on a worker thread. After
    ``hold`` its reply blocks until ``proceed`` is set."""

    def __init__(self) -> None:
        self.hold = False
        self.entered, self.proceed, self.done = (threading.Event() for _ in range(3))

    def generate_response(self, request):
        if self.hold:
            self.entered.set()
            self.proceed.wait(_BOUND)
        self.done.set()
        return ResponseGenerationResponse(message="late")


class TestASyncOnlyInterface:
    async def test_the_late_reply_lands_after_the_rollback_and_changes_nothing(self):
        """The documented hazard: the cancel returns at once and the worker thread runs on. The
        state is the pre-turn state before the late reply and after it. Kills: a rollback that
        waits for the worker, a late reply that is committed."""
        llm = _SyncOnly()
        api = API.from_definition(_CHAT(), llm_interface=llm)
        cid, _ = await api.astart_conversation()
        before = _seen(api, cid)
        llm.hold = True
        llm.done.clear()
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(api.aconverse("hi", cid))
        try:
            assert await loop.run_in_executor(None, llm.entered.wait, _BOUND)
            task.cancel()
            await asyncio.wait({task}, timeout=_BOUND)
            assert task.cancelled() and not llm.done.is_set()  # returned at once
            assert _seen(api, cid) == before and _gate_is_free(api, cid)
        finally:
            llm.proceed.set()
        assert await loop.run_in_executor(None, llm.done.wait, _BOUND)
        assert _seen(api, cid) == before
        llm.hold = False
        assert await api.aconverse("again", cid) == "late"


# ----------------------------------------------------------------------------------------------
# Step 4.2: streams and the run loop
# ----------------------------------------------------------------------------------------------


class TestStreams:
    @pytest.mark.parametrize("how", ["cancel", "close"])
    async def test_a_cancel_mid_pass_2_rolls_back_while_aclose_keeps_the_partial_reply(
        self, how
    ):
        """At the same point (chunk 'a' delivered, the second chunk awaited): a cancel of the
        consumer rolls the whole turn back and persists no partial reply, ``aclose`` keeps
        today's abandonment rule (the user message and the partial reply stay). Kills: an arm
        that leaves the user exchange or the partial reply on a cancel, a close that rolls back."""
        api, llm = _stream_api(_Parking)
        cid, _ = await api.astart_conversation()
        _attach_memory(api, cid)
        before = _seen(api, cid)
        stream = api.aconverse_stream("hi", cid)
        assert await stream.__anext__() == "a"
        if how == "cancel":
            llm.park(1, _dirty(api, cid))
            await _cancel(llm, _next(stream))
            assert _seen(api, cid) == before
        else:
            await stream.aclose()
            assert api.get_conversation_history(cid)[-2:] == [
                {"user": "hi"},
                {"system": "a"},
            ]
        assert _gate_is_free(api, cid)

    @pytest.mark.parametrize("logged", [False, True])
    async def test_a_task_cancelled_at_any_chunk_wait_leaves_the_pre_turn_conversation(
        self, logged, tmp_path
    ):
        """The consumer task is cancelled while a chunk is awaited, the first one included.
        Kills: no cancel arm in the stream closure or the stream turn body, a gate that stays
        held, (logged) a turn that does not end ``rolled_back`` with every request paired."""
        for k in (1, 2, 3):
            options = {"event_log": EventLog(tmp_path / f"k{k}")} if logged else {}
            api, llm = _stream_api(_Parking, **options)
            cid, _ = await api.astart_conversation(_conversation_id=_CID)
            _attach_memory(api, cid)
            before = _seen(api, cid)
            llm.park(k, _dirty(api, cid))
            await _cancel(llm, _collect(api.aconverse_stream("hi", cid)))
            assert _seen(api, cid) == before, f"k={k}"
            assert _gate_is_free(api, cid), f"k={k}"
            if logged:
                TestTheSweep._the_log_shows_a_rolled_back_turn(api, cid, before)
            llm.park(-1)
            assert await _collect(api.aconverse_stream("hi", cid)) == ["a", "b", "c"]


async def _next(stream) -> str:
    return await stream.__anext__()


class TestRunLoops:
    @pytest.mark.parametrize(("parked_in", "charged"), [("hook", 1), ("model", 2)])
    async def test_a_cancel_between_rounds_leaves_the_conversation_usable(
        self, parked_in, charged
    ):
        """Round 1 ran; the cancel lands in the ``before_step`` hook of round 2 (one turn
        charged) or in the reply of round 2 (two charged): either way the conversation is in the
        state of the last finished round, the gate is free and the budget counted what started.
        Kills: a run loop that holds the gate between rounds, a lost charge."""
        llm = _Parking(default_response="r")
        api = API.from_definition(_RUN(), llm_interface=llm)
        cid, _ = await api.astart_conversation(max_steps=2)

        async def hook(n):
            if parked_in == "hook" and n == 2:
                llm.entered.set()
                await asyncio.Event().wait()

        llm.park(2 if parked_in == "model" else -1)
        run = api.arun_until_terminal(cid, max_steps=9, before_step=hook)
        await _cancel(llm, run)
        assert api.get_current_state(cid) == "b" and _gate_is_free(api, cid)
        assert api.get_conversation_history(cid) == [{"system": "r"}] * 2
        llm.park(-1)
        if charged == 1:
            assert (await api.aadvance(cid)).state_after == "c"
        with pytest.raises(RunBudgetExceededError):
            await api.aadvance(cid)


class TestTheWaitForm:
    """A notice is taken in ``settle`` after the turn committed and leaves the inbox only once its
    final record is written (plan 9ee64bbc step 9, D-029), so a cancel loses no notice."""

    async def test_a_cancel_at_the_write_leaves_the_record_running_and_the_notice_queued(
        self,
    ):
        """The cancel lands where ``settle_wait`` writes (its one cut point): the record stays
        ``running``, the notice stays queued and the settle mark is free, so the next entry takes
        it. Kills: a notice taken out of the inbox before the write (lost), a mark released
        outside ``finally`` (the next entry refused)."""
        from unittest.mock import patch

        from tests.test_fsm_llm.test_wait_engine import _definition, _inbox, _record

        api = API.from_definition(
            _definition(), llm_interface=ScriptedLLM(default_response="r")
        )
        cid, _ = await api.astart_conversation()
        await api.arun_until_terminal(cid, max_steps=10)  # waits at `hold`
        with patch.object(api, "update_context", side_effect=asyncio.CancelledError):
            with pytest.raises(asyncio.CancelledError):
                await api.anotify(cid, "paid")
        assert _record(api, cid)["status"] == "running"
        assert [e["notice"] for e in _inbox(api, cid)] == ["paid"]
        assert api._call_marks.settling == set() and _gate_is_free(api, cid)
        step = await api.aadvance(cid)  # its START settle takes the notice
        assert step.state_after == "done" and _inbox(api, cid) == []

    async def test_a_cancelled_arriving_turn_takes_no_notice_and_the_next_arrival_does(
        self,
    ):
        """A notice sent early, then the turn that enters the wait is cancelled in its Pass 2:
        the turn rolls back whole (no running record, the state before it) and the notice is
        still queued. Kills: a notice taken in Pass 1 or on arrival (a rollback would lose it)."""
        from tests.test_fsm_llm.test_wait_engine import _definition, _inbox, _record

        llm = _Parking(default_response="r")
        api = API.from_definition(_definition(), llm_interface=llm)
        cid, _ = await api.astart_conversation()
        await api.anotify(cid, "paid")
        llm.park(1)
        await _cancel(llm, api.aadvance(cid))
        assert api.get_current_state(cid) == "start" and _record(api, cid) is None
        assert [e["notice"] for e in _inbox(api, cid)] == ["paid"]
        assert _gate_is_free(api, cid)
        llm.park(-1)
        step = await api.aadvance(cid)
        assert (step.state_after, step.suspended) == ("hold", None)
        assert _record(api, cid)["status"] == "ok" and _inbox(api, cid) == []


# ----------------------------------------------------------------------------------------------
# Step 7.6: limits of the cancel and parity rules that the docs name (D-020). A row that fails
# here means the limit was fixed: remove its doc sentence and the row together.
# ----------------------------------------------------------------------------------------------


class TestKnownLimits:
    async def test_a_consumer_cancelled_in_its_own_await_abandons_the_stream(self):
        """A cancel in the CONSUMER's code (the loop body, here its own await) never reaches
        the stream: that is abandonment, not rollback. The partial reply stays and the
        conversation stays claimed while the stream object lives, until ``aclose`` frees it.
        Kills (documented rule): none; fails when the rule changes, as a fix would."""
        api, _ = _stream_api()
        cid, _ = await api.astart_conversation()
        stream = api.aconverse_stream("hi", cid)
        got, parked = [], asyncio.Event()

        async def consumer() -> None:
            async for chunk in stream:
                got.append(chunk)
                parked.set()
                await asyncio.Event().wait()  # the consumer's own await (a socket send)

        task = asyncio.create_task(consumer())
        await asyncio.wait_for(parked.wait(), _BOUND)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert got == ["a"]
        assert not _gate_is_free(api, cid)
        with pytest.raises(FSMError, match="already being processed"):
            await api.aconverse("again", cid)
        await stream.aclose()  # the abandonment ends here: the partial reply is kept
        assert api.get_conversation_history(cid)[-2:] == [
            {"user": "hi"},
            {"system": "a"},
        ]
        assert _gate_is_free(api, cid)
        assert await api.aconverse("again", cid) == "abc"

    async def test_a_sync_only_executor_may_write_into_the_conversation_after_a_cancel(
        self,
    ):
        """The default ``aextract`` runs a sync-only executor's ``extract`` on a worker thread
        with the live instance. A cancel rolls the turn back and returns at once, and the thread
        goes on: its late write lands after the rollback. Kills (documented rule): none."""
        entered, go_on, finished = (threading.Event() for _ in range(3))

        class SyncOnly(StateExecutor):
            def extract(self, pipeline, instance, user_message, conversation_id, state):
                entered.set()
                go_on.wait(_BOUND)
                instance.context.data["late_write"] = "from a cancelled turn"
                finished.set()
                return DataExtractionResponse(extracted_data={})

        api = API.from_definition(
            _CHAT(),
            llm_interface=ScriptedLLM(default_response="ok"),
            executors={"conversation": SyncOnly()},
        )
        cid, _ = await api.astart_conversation()
        before = _seen(api, cid)
        task = asyncio.create_task(api.aconverse("hi", cid))
        await asyncio.to_thread(entered.wait, _BOUND)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert _seen(api, cid) == before and _gate_is_free(api, cid)
        go_on.set()
        await asyncio.to_thread(finished.wait, _BOUND)
        assert api.get_data(cid)["late_write"] == "from a cancelled turn"

    async def test_an_executor_subclass_that_overrides_only_the_sync_extract_is_bypassed(
        self,
    ):
        """``converse`` honours an override of the sync ``extract``; ``aconverse`` finds the
        inherited native ``aextract`` first and never calls it (no warning). The same override
        with its ``aextract`` twin is called in both modes. Kills (documented rule): none."""

        class SyncExtract(ConversationExecutor):
            calls = 0

            def extract(self, pipeline, instance, user_message, conversation_id, state):
                self.calls += 1
                return DataExtractionResponse(extracted_data={"done": True})

        class BothExtracts(SyncExtract):
            async def aextract(self, *args):
                return self.extract(*args)

        def build(executor):
            llm = ScriptedLLM(default_response="ok")
            return API.from_definition(
                _CHAT(), llm_interface=llm, executors={"conversation": executor}
            )

        results = {}
        for name, cls in (("sync only", SyncExtract), ("with twin", BothExtracts)):
            sync_executor, async_executor = cls(), cls()
            sync_api, async_api = build(sync_executor), build(async_executor)
            sync_cid, _ = sync_api.start_conversation()
            sync_api.converse("hi", sync_cid)
            async_cid, _ = await async_api.astart_conversation()
            await async_api.aconverse("hi", async_cid)
            results[name] = (
                sync_executor.calls,
                async_executor.calls,
                sync_api.get_current_state(sync_cid),
                async_api.get_current_state(async_cid),
            )
        assert results == {
            "sync only": (1, 0, "bye", "chat"),
            "with twin": (1, 1, "bye", "bye"),
        }

    async def test_the_task_that_ran_a_streams_first_step_owns_the_conversation_between_chunks(
        self,
    ):
        """The claim is bound in the Context of the task that ran the stream's FIRST step. After
        a hand-off to another task to drain, a sibling is refused, and the first task still
        reads the conversation mid-turn (it could end it as well). Kills (documented rule):
        none."""
        api, _ = _stream_api()
        cid, _ = await api.astart_conversation()
        read_now = asyncio.Event()

        async def sibling() -> dict:  # created BEFORE the claim: it holds no ticket
            await read_now.wait()
            return api.get_data(cid)

        sibling_task = asyncio.create_task(sibling())
        stream = api.aconverse_stream("hi", cid)
        assert await stream.__anext__() == "a"  # the claim is bound in THIS task
        parked, go_on, got = asyncio.Event(), asyncio.Event(), []

        async def drain() -> None:
            async for chunk in stream:
                got.append(chunk)
                parked.set()
                await go_on.wait()

        drainer = asyncio.create_task(drain())
        await asyncio.wait_for(parked.wait(), _BOUND)
        read_now.set()
        with pytest.raises(ConversationBusyError):
            await sibling_task
        assert api.get_data(cid) is not None  # the first task passes the gate mid-turn
        go_on.set()
        await asyncio.wait_for(drainer, _BOUND)
        assert got == ["b", "c"] and _gate_is_free(api, cid)

    async def test_a_second_run_loop_on_a_busy_conversation_fails_with_the_gate_refusal(
        self,
    ):
        """The second ``arun_until_terminal`` fails at its first read, with
        ``ConversationBusyError``, not the "already being processed" text of a second turn
        (both are ``FSMError``). Kills (documented rule): none."""
        api, llm, cid = _run_api(_Gated)
        llm.arm()
        first = asyncio.create_task(api.arun_until_terminal(cid, max_steps=9))
        await asyncio.wait_for(llm.entered.wait(), _BOUND)
        with pytest.raises(ConversationBusyError) as refused:
            await api.arun_until_terminal(cid, max_steps=9)
        assert "already being processed" not in str(refused.value)
        llm.release.set()
        assert [r.state_after for r in await first] == ["b", "c"]


# ----------------------------------------------------------------------------------------------
# A turn coroutine that is closed instead of cancelled
# ----------------------------------------------------------------------------------------------


async def _step_until_parked(coro, llm: _Parking) -> None:
    """Drive ``coro`` by hand on the running loop until the parked model await is reached."""
    while True:
        waited = coro.send(None)
        if llm.entered.is_set():
            return
        if waited is None:
            await asyncio.sleep(0)
        else:  # a future the loop will resolve (an event log lane job)
            waited._asyncio_future_blocking = False
            await asyncio.wait({waited}, timeout=_BOUND)


class TestAClosedTurn:
    """``coro.close()`` on a suspended ``aconverse`` (what garbage collection does to the
    coroutine of a task abandoned with its loop) throws ``GeneratorExit`` into the non-stream
    turn. It yields nothing, so there is no partial reply to keep: the turn is rolled back
    whole, as for a cancel. Before the fix the user message stayed with no reply and, from
    the second model await on, so did the Pass 1 transition."""

    @pytest.mark.parametrize("logged", [False, True])
    async def test_a_close_at_every_model_await_restores_the_pre_turn_conversation(
        self, logged, tmp_path
    ):
        message = _SCENARIOS["plain"].turns[0]
        api, llm, cid = await _prepare("plain", 0)
        llm.park(-1)
        expected = await _step(api, cid, message)
        awaits, after = llm.calls, _seen(api, cid)
        assert awaits > 1
        fired: list[str] = []
        for k in range(1, awaits + 1):
            where = tmp_path / f"k{k}" if logged else None
            api, llm, cid = await _prepare("plain", 0, where)
            api.register_handler(
                create_handler("errors")
                .at(HandlerTiming.ERROR)
                .do(lambda context: fired.append("error"))
            )
            before, script = _seen(api, cid), list(llm.replies)
            llm.park(k, _dirty(api, cid))
            coro = _step(api, cid, message)
            await _step_until_parked(coro, llm)
            coro.close()
            assert _seen(api, cid) == before, f"k={k}"
            assert _gate_is_free(api, cid) and fired == [], f"k={k}"
            if logged:  # the close queues its lines and does not wait for them
                await api.event_log.lane_call(_CID, lambda: None)
                events = list(api.event_log.read(_CID))
                assert [e["type"] for e in events].count("turn/end") == 1, f"k={k}"
            llm.park(-1)
            llm.replies[:] = script
            assert await _step(api, cid, message) == expected, f"k={k}"
            assert _seen(api, cid) == after, f"k={k}"


class TestAClosedTurnAtALogWrite:
    """``coro.close()`` while the turn awaits an event log write. The awaited job still runs on
    its lane thread, so what the closed turn writes must be queued behind it, as a cancel's
    lines are: the ``turn/end`` was written inline, ahead of the lines of the turn it ends, and
    a close at the ``turn/start`` write left none."""

    async def test_a_close_leaves_the_lines_a_cancel_at_the_same_write_leaves(
        self, tmp_path
    ):
        message = _SCENARIOS["plain"].turns[0]
        api, llm, cid = await _prepare("plain", 0, tmp_path / "control")
        jobs = self._hold(api.event_log, at=-1)[0]
        llm.park(-1)
        await _step(api, cid, message)
        total = len(jobs)
        api.close()
        assert total > 3  # turn/start, requests, replies, an extraction, turn/end
        for k in range(1, total + 1):
            closed = await self._stopped_at(tmp_path / f"close{k}", k, close=True)
            cancelled = await self._stopped_at(tmp_path / f"cancel{k}", k, close=False)
            assert closed == cancelled, f"k={k}"
            assert closed[0] == ("turn/start", None), f"k={k}"
            assert closed[-1][0] == "turn/end", f"k={k}"
            assert [kind for kind, _ in closed].count("turn/end") == 1, f"k={k}"
            if k < total:  # the last write is the turn/end of a committed turn
                assert closed[-1][1] == "rolled_back", f"k={k}"

    @staticmethod
    def _hold(log: EventLog, *, at: int):
        """Hold the *at*-th awaited lane job of *log* until the stopped turn queues more work
        behind it (or the returned gate is set). Returns ``(jobs, gate)``."""
        jobs: list[str] = []
        gate = threading.Event()
        lanes = log._lanes
        submit = lanes._submit

        def patched(root_id, create, fn, *args):
            if 0 < at <= len(jobs):
                gate.set()
            if create:
                jobs.append(root_id)
                if len(jobs) == at:
                    write = fn

                    def fn(*inner: Any) -> Any:
                        assert gate.wait(_BOUND)
                        return write(*inner)

            return submit(root_id, create, fn, *args)

        lanes._submit = patched  # type: ignore[method-assign]
        return jobs, gate

    async def _stopped_at(self, where, k: int, *, close: bool) -> list[tuple]:
        """The events of a turn closed or cancelled while it awaits its *k*-th log write."""
        api, llm, cid = await _prepare("plain", 0, where)
        llm.park(-1)
        log = api.event_log
        before, start = _seen(api, cid), len(list(log.read(_CID)))
        jobs, gate = self._hold(log, at=k)
        coro = _step(api, cid, _SCENARIOS["plain"].turns[0])
        waited = None
        while len(jobs) < k:
            if waited is None:
                await asyncio.sleep(0)
            else:
                waited._asyncio_future_blocking = False
                await asyncio.wait({waited}, timeout=_BOUND)
            waited = coro.send(None)
        if close:
            coro.close()
        else:
            waited._asyncio_future_blocking = False
            with pytest.raises(asyncio.CancelledError):
                waited = coro.throw(asyncio.CancelledError())
                while True:
                    if waited is None:
                        await asyncio.sleep(0)
                    else:
                        waited._asyncio_future_blocking = False
                        await asyncio.wait({waited}, timeout=_BOUND)
                    waited = coro.send(None)
        gate.set()
        await log.lane_call(_CID, lambda: None)  # every queued job has run
        assert _gate_is_free(api, cid)
        events = list(log.read(_CID))[start:]
        ends = [e for e in events if e["type"] == "turn/end"]
        if ends and ends[-1]["outcome"] == "rolled_back":
            assert _seen(api, cid) == before
            folded = fold_session(list(log.read(_CID)), log.get_json)
            assert folded.current_state == before["state"]
            assert folded.conversation_history == before["history"]
        api.close()
        return [(e["type"], e.get("outcome", e.get("failure_code"))) for e in events]


def _tail(log: EventLog, start: int) -> list[tuple]:
    events = list(log.read(_CID))[start:]
    return [(e["type"], e.get("outcome", e.get("failure_code"))) for e in events]


#: how a turn stopped in a model call ends in the log, closed or cancelled
_STOPPED_CALL = [
    ("llm/request", None),
    ("provider/error", "cancelled"),
    ("turn/end", "rolled_back"),
]


class TestAClosedTurnAtAModelCall:
    """``coro.close()`` while the model call itself is in flight: the request is written and
    nothing has been recorded for it. No arm of the call sees a ``GeneratorExit``, so the
    closed turn queues the ``provider/error`` a cancel there writes."""

    async def test_a_close_leaves_the_lines_a_cancel_at_the_same_call_leaves(
        self, tmp_path
    ):
        api, llm, cid = await _prepare("plain", 0)
        llm.park(-1)
        await _step(api, cid, _SCENARIOS["plain"].turns[0])
        awaits = llm.calls
        assert awaits > 1
        for k in range(1, awaits + 1):
            closed = await self._parked_at(tmp_path / f"close{k}", k, close=True)
            cancelled = await self._parked_at(tmp_path / f"cancel{k}", k, close=False)
            assert closed == cancelled, f"k={k}"
            assert closed[-3:] == _STOPPED_CALL, f"k={k}"

    async def _parked_at(self, where, k: int, *, close: bool) -> list[tuple]:
        api, llm, cid = await _prepare("plain", 0, where)
        log = api.event_log
        start = len(list(log.read(_CID)))
        llm.park(k)
        coro = _step(api, cid, _SCENARIOS["plain"].turns[0])
        if close:
            await _step_until_parked(coro, llm)
            coro.close()
        else:
            await _cancel(llm, coro)
        await log.lane_call(_CID, lambda: None)  # every queued job has run
        tail = _tail(log, start)
        api.close()
        return tail

    async def test_a_close_during_a_provider_request_logs_its_error(
        self, tmp_path, monkeypatch
    ):
        """The same on ``LiteLLMInterface``, whose request is logged by the observer."""
        entered = asyncio.Event()
        parking = False

        async def acompletion(**params: Any) -> Any:
            if parking:
                entered.set()
                await asyncio.Event().wait()
            from litellm import ModelResponse

            return ModelResponse(
                choices=[{"message": {"role": "assistant", "content": "hello"}}]
            )

        monkeypatch.setattr("fsm_llm.llm.providers.litellm.acompletion", acompletion)
        log = EventLog(tmp_path)
        api = API.from_definition(
            _CHAT(),
            llm_interface=LiteLLMInterface(model="gpt-4o-mini", api_key="x"),
            event_log=log,
        )
        cid, _ = await api.astart_conversation(_conversation_id=_CID)
        start = len(list(log.read(_CID)))
        parking = True
        coro = api.aconverse("hi", cid)
        waited = coro.send(None)
        while not entered.is_set():
            if waited is None:
                await asyncio.sleep(0)
            else:
                waited._asyncio_future_blocking = False
                await asyncio.wait({waited}, timeout=_BOUND)
            waited = coro.send(None)
        coro.close()
        await log.lane_call(_CID, lambda: None)
        assert _tail(log, start)[-3:] == _STOPPED_CALL
        api.close()


class TestACloseDoesNotWaitForTheLog:
    """A close runs on the thread that closes the coroutine, usually the event loop's: it
    queues its lines behind the log write in flight and returns, as a cancel does."""

    async def test_the_close_returns_before_a_slow_write_ends(self, tmp_path):
        api, llm, cid = await _prepare("plain", 0, tmp_path)
        llm.park(-1)
        log = api.event_log
        start = len(list(log.read(_CID)))
        release = threading.Event()
        jobs: list[str] = []
        released_by_the_test: list[bool] = []
        lanes = log._lanes
        submit = lanes._submit

        def patched(root_id, create, fn, *args):
            if create:
                jobs.append(root_id)
                if len(jobs) == 2:  # a write of the turn, after its turn/start
                    write = fn

                    def fn(*inner: Any) -> Any:
                        # a close that waited for this job would sit here until the bound
                        released_by_the_test.append(release.wait(2))
                        return write(*inner)

            return submit(root_id, create, fn, *args)

        lanes._submit = patched  # type: ignore[method-assign]
        coro = _step(api, cid, _SCENARIOS["plain"].turns[0])
        waited = None
        while len(jobs) < 2:
            if waited is None:
                await asyncio.sleep(0)
            else:
                waited._asyncio_future_blocking = False
                await asyncio.wait({waited}, timeout=_BOUND)
            waited = coro.send(None)
        coro.close()
        before_the_write_ended = _tail(log, start)
        assert _gate_is_free(api, cid)
        # an inline write right after the close waits for the queued end and lands behind it
        timer = threading.Timer(0.2, release.set)
        timer.start()
        api.update_context(cid, {"after_the_close": 1})
        timer.join()
        await log.lane_call(_CID, lambda: None)
        tail = _tail(log, start)
        api.close()
        assert released_by_the_test == [True]
        assert "turn/end" not in [kind for kind, _ in before_the_write_ended]
        assert [kind for kind, _ in tail].count("turn/end") == 1
        assert tail[-1][0] == "context/record"
        assert tail[-2] == ("turn/end", "rolled_back")
