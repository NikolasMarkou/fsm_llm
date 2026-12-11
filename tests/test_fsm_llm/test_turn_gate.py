"""``TurnGate``: the per-conversation lock owned by a ticket (plan f150ec28, steps 1.2 and 1.3).

The ``threading.RLock`` it replaces is owned by a thread, so every task of one loop is "the same
owner". The rows state who the owner is: a child task, a ``to_thread`` worker and a
``copy_context().run`` thread re-enter; a sibling task and a plain thread do not. Each row names
the mutant of the gate it kills: ownership by thread id (``sibling_task``), exclusion removed
(the second-owner and the waiting rows), a release that needs the current Context (the
release-by-ticket row), a wait on the loop thread (the fail-fast row; a watchdog frees the
holder so the mutant ends the test instead of hanging it), a ticket reset by token (the
asyncgen finalizer row), a binding never pruned (the pile-up row). The ``TestManagerLevel`` rows
have the shape of ``findings/probes/p1_reentry.py``. No clock assertion (Windows ticks 15.6 ms):
events and bounded joins, and one sleep, the 1 ms poll of ``_wait_queued`` (bounded by
``BOUND_SECONDS``; the poll reads the private queue). ``TestKnownLimits`` pins a limit the docs
name (a timed-out handler thread keeps the ticket).
"""

from __future__ import annotations

import asyncio
import contextvars
import gc
import json
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import ConversationBusyError, FSMDefinition, FSMError
from fsm_llm.engine.fsm import gate as gate_module
from fsm_llm.engine.fsm.gate import TurnGate
from fsm_llm.engine.fsm.manager import FSMManager
from fsm_llm.engine.fsm.turns import _claim_turn, _release_turn
from fsm_llm.handlers import HandlerTiming, create_handler
from fsm_llm.testing import ScriptedLLM

BOUND_SECONDS = 10.0
#: A build whose plain threads copy the Context cannot show the plain-thread row.
THREADS_INHERIT_CONTEXT = bool(getattr(sys.flags, "thread_inherit_context", 0))


def _in_thread(
    fn: Callable[..., Any], *args: Any, ctx: contextvars.Context | None = None
) -> Any:
    """Run ``fn(*args)`` on a new thread (in ``ctx`` when given) and return its result.

    A plain thread starts with an empty Context. The join is bounded: a hang fails the row.
    """
    box: dict[str, Any] = {}

    def body() -> None:
        try:
            box["value"] = fn(*args)
        except BaseException as exc:  # reported on the calling thread
            box["error"] = exc

    target = body if ctx is None else (lambda: ctx.run(body))
    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(BOUND_SECONDS)
    assert not worker.is_alive(), "the worker did not finish within the bound"
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _probe(gate: TurnGate) -> bool:
    """A non-blocking acquire from the caller's Context; releases when it got in."""
    got = gate.acquire(blocking=False)
    if got:
        gate.release()
    return got


class _Watchdog:
    """Frees a holder after a bound, so a mutant that waits forever fails the row instead of hanging."""

    def __init__(self, gate: TurnGate, tickets: list[Any]) -> None:
        self._timer = threading.Timer(5.0, lambda: gate.release(tickets[0]))
        self._timer.daemon = True

    def __enter__(self) -> _Watchdog:
        self._timer.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._timer.cancel()


class TestExclusionAndReentry:
    def test_a_second_owner_is_refused_at_once(self):
        gate = TurnGate()
        assert gate.acquire(blocking=False)
        assert _in_thread(gate.acquire, False) is False
        assert _in_thread(gate.acquire, True, 0) is False
        assert gate.locked()
        gate.release()
        assert _in_thread(_probe, gate) is True  # free again: the same call now gets in
        assert not gate.locked()

    def test_the_owner_reenters_and_every_hold_needs_its_release(self):
        gate = TurnGate()
        assert gate.acquire() and gate.acquire(blocking=False)
        gate.release()
        assert gate.locked()
        gate.release()
        assert not gate.locked()
        with pytest.raises(RuntimeError):
            gate.release()

    def test_the_rlock_subset_the_lock_order_wrapper_needs(self):
        gate = TurnGate()
        assert gate.acquire(False) and gate.acquire(True, 0.01)
        gate.release()
        gate.release()
        with gate:
            assert gate.locked() and gate.current_ticket() is not None
        assert not gate.locked() and gate.current_ticket() is None


class TestWhoInheritsTheTicket:
    @pytest.mark.parametrize(
        ("kind", "re_enters"),
        [
            ("child_task", True),
            ("to_thread", True),
            ("copy_context_thread", True),
            ("sibling_task", False),
            ("plain_thread", False),
        ],
    )
    async def test_who_inherits_the_ticket(self, kind: str, re_enters: bool):
        if kind == "plain_thread" and THREADS_INHERIT_CONTEXT:
            pytest.skip("this build copies the Context into new threads")
        gate = TurnGate()
        ready, done = asyncio.Event(), asyncio.Event()
        out: dict[str, bool] = {}

        async def owner() -> None:
            assert gate.acquire(blocking=False)
            ctx = contextvars.copy_context()
            if kind == "child_task":

                async def child() -> bool:
                    return _probe(gate)

                out["got"] = await asyncio.create_task(child())
            elif kind == "to_thread":
                out["got"] = await asyncio.to_thread(_probe, gate)
            elif kind == "copy_context_thread":
                out["got"] = _in_thread(_probe, gate, ctx=ctx)
            elif kind == "plain_thread":
                out["got"] = _in_thread(_probe, gate)
            ready.set()
            await done.wait()
            gate.release()

        async def sibling() -> None:
            await ready.wait()
            if kind == "sibling_task":
                out["got"] = _probe(gate)
            done.set()

        await asyncio.gather(owner(), sibling())
        assert out["got"] is re_enters
        assert not gate.locked()


class TestBlockingAcquire:
    def test_a_blocking_acquire_waits_for_the_holder_and_wakes_at_release(self):
        gate = TurnGate()
        assert gate.acquire()
        entered = threading.Event()
        result: dict[str, bool] = {}

        def waiter() -> None:
            entered.set()
            result["got"] = gate.acquire(timeout=BOUND_SECONDS)
            gate.release()

        worker = threading.Thread(target=waiter, daemon=True)
        worker.start()
        assert entered.wait(BOUND_SECONDS)
        worker.join(0.1)  # negative evidence: it is still waiting
        assert worker.is_alive() and "got" not in result
        gate.release()
        worker.join(BOUND_SECONDS)
        assert not worker.is_alive() and result == {"got": True}

    def test_a_blocking_acquire_honours_its_timeout(self):
        gate = TurnGate()
        assert gate.acquire()
        assert _in_thread(gate.acquire, True, 0.05) is False
        assert _in_thread(gate.acquire, True, 0) is False
        gate.release()

    async def test_a_blocking_acquire_on_the_loop_thread_fails_fast(self):
        gate = TurnGate("c1")
        ready, done = asyncio.Event(), asyncio.Event()
        tickets: list[Any] = []

        async def holder() -> None:
            assert gate.acquire(blocking=False)
            tickets.append(gate.current_ticket())
            ready.set()
            await done.wait()
            if gate.locked():
                gate.release()

        async def reader() -> None:
            await ready.wait()
            with _Watchdog(gate, tickets):
                with pytest.raises(ConversationBusyError, match="c1") as refused:
                    gate.acquire()
                assert refused.value.conversation_id == "c1"
                with pytest.raises(ConversationBusyError):
                    gate.acquire(timeout=30)  # a timeout does not make it wait
            assert gate.locked()  # the refusal changed nothing
            done.set()

        await asyncio.gather(holder(), reader())
        assert not gate.locked()

    async def test_a_loop_thread_waits_for_a_thread_holder_and_times_out(self):
        gate = TurnGate()
        started, stop = threading.Event(), threading.Event()

        def hold() -> None:
            gate.acquire()
            started.set()
            stop.wait(BOUND_SECONDS)
            gate.release()

        worker = threading.Thread(target=hold, daemon=True)
        worker.start()
        assert started.wait(BOUND_SECONDS)
        assert (
            gate.acquire(timeout=0.05) is False
        )  # a thread will release: not a refusal
        stop.set()
        worker.join(BOUND_SECONDS)
        assert not worker.is_alive() and not gate.locked()


def _wait_queued(gate: TurnGate, count: int) -> None:
    """Block (bounded) until ``count`` acquirers are queued on ``gate``."""
    deadline = time.monotonic() + BOUND_SECONDS
    while len(gate._queue) < count:
        assert time.monotonic() < deadline, "the acquirer never queued"
        time.sleep(0.001)


class TestHandOver:
    """The last release gives the gate to the oldest waiter directly. The ``RLock`` handed over
    at C level, without the GIL; a gate that frees itself first lets the releasing thread retake
    it before a woken reader can run, and a reader beside a writer that loops over turns got
    about one read in ten (``test_core_hardening_seam`` read 100 of the 1000 it did before)."""

    def test_the_last_release_hands_the_gate_to_the_oldest_waiter(self):
        """Kills: a release that frees the gate (the releaser's own retry gets in, barging),
        a LIFO or unordered wake (the order row)."""
        gate = TurnGate()
        assert gate.acquire()
        go, done, order = threading.Event(), threading.Event(), []

        def waiter(number: int) -> None:
            assert gate.acquire(timeout=BOUND_SECONDS)
            order.append(number)
            assert go.wait(BOUND_SECONDS)
            gate.release()
            if number == 1:
                done.set()

        for number in (0, 1):
            threading.Thread(target=waiter, args=(number,), daemon=True).start()
            _wait_queued(gate, number + 1)
        gate.release()
        assert gate.acquire(blocking=False) is False  # the waiter owns it now
        go.set()
        assert done.wait(BOUND_SECONDS)
        assert order == [0, 1]
        assert _probe(gate) is True and not gate.locked()

    def test_a_waiter_that_times_out_leaves_the_queue(self):
        """Kills: a timed-out waiter that stays queued (the release then hands the gate to a
        thread that is gone and nobody can take it)."""
        gate = TurnGate()
        assert gate.acquire()
        assert _in_thread(gate.acquire, True, 0.05) is False
        assert not gate._queue
        gate.release()
        assert not gate.locked()
        assert _in_thread(_probe, gate) is True


class TestRelease:
    def test_release_by_ticket_works_from_any_context_and_thread(self):
        gate = TurnGate()
        assert gate.acquire()
        ticket = gate.current_ticket()
        _in_thread(gate.release, ticket)  # a plain thread: an empty Context
        assert not gate.locked()
        assert gate.acquire()
        contextvars.Context().run(gate.release, gate.current_ticket())
        assert not gate.locked()

    def test_a_release_by_a_non_owner_raises_and_changes_nothing(self):
        gate, other = TurnGate(), TurnGate()
        with pytest.raises(RuntimeError):
            gate.release()
        assert gate.acquire()
        with pytest.raises(RuntimeError):
            _in_thread(gate.release)  # a thread that holds nothing
        assert other.acquire()
        foreign = other.current_ticket()
        other.release()
        with pytest.raises(RuntimeError):
            gate.release(foreign)
        assert gate.locked()
        gate.release()

    def test_released_tickets_do_not_pile_up_in_a_long_lived_context(self):
        gate = TurnGate()
        for _ in range(50):
            assert gate.acquire()
            contextvars.Context().run(gate.release, gate.current_ticket())
        assert gate.acquire()
        assert len(gate_module._HELD.get()) <= 1
        gate.release()


class TestAsyncGeneratorFinalizer:
    async def test_an_asyncgen_finalizer_releases_without_a_loop_error(self):
        """A stream abandoned without ``aclose``: its ``finally`` runs in the finalizer task,
        another Context. The release goes by ticket and a token reset would raise there."""
        gate = TurnGate()
        loop = asyncio.get_running_loop()
        errors: list[Any] = []
        loop.set_exception_handler(lambda _loop, context: errors.append(context))

        async def stream():
            assert gate.acquire(blocking=False)
            ticket = gate.current_ticket()
            try:
                yield 1
                yield 2
            finally:
                gate.release(ticket)

        agen = stream()
        async for _ in agen:
            break  # abandoned: never closed
        del agen
        gc.collect()
        for _ in range(100):
            if not gate.locked():
                break
            await asyncio.sleep(0)
        assert not gate.locked()
        assert errors == []
        assert gate.acquire(
            blocking=False
        )  # a stale binding grants nothing and blocks nothing
        gate.release()


_FSM = json.loads(
    '{"name": "GateFsm", "description": "d", "initial_state": "chat", "states": {'
    '"chat": {"id": "chat", "description": "c", "purpose": "p", "response_instructions": "r",'
    ' "transitions": [{"target_state": "done", "description": "never", "conditions":'
    ' [{"description": "n", "logic": {"==": [1, 2]}}]}]},'
    ' "done": {"id": "done", "description": "t", "purpose": "e", "response_instructions": "bye"}}}'
)


def _manager(llm: ScriptedLLM | None = None) -> tuple[FSMManager, str]:
    definition = FSMDefinition(**_FSM)
    manager = FSMManager(
        fsm_loader=lambda _id: definition,
        llm_interface=llm or ScriptedLLM(default_response="hi"),
    )
    conversation_id, _ = manager.start_conversation("x")
    return manager, conversation_id


async def _while_a_task_holds(
    manager: FSMManager, cid: str, probe: Callable[[], None]
) -> None:
    """Hold a turn claim in one task, suspended, and run ``probe`` from a sibling task."""
    started, release = asyncio.Event(), asyncio.Event()

    async def turn() -> None:
        claim = _claim_turn(manager, cid)  # what a turn does first
        started.set()
        await release.wait()  # suspended mid-turn, the gate still held
        _release_turn(manager, cid, *claim)

    async def sibling() -> None:
        await started.wait()
        try:
            probe()
        finally:
            release.set()

    await asyncio.gather(turn(), sibling())


class TestManagerLevel:
    async def test_a_sibling_task_cannot_read_or_end_a_conversation_mid_turn(self):
        manager, cid = _manager()

        def probe() -> None:
            for call in (
                lambda: manager.get_conversation_state(cid),
                lambda: manager.end_conversation(cid),
            ):
                with pytest.raises(ConversationBusyError, match=cid):
                    call()
            assert cid in manager.instances  # nothing was ended

        await _while_a_task_holds(manager, cid, probe)
        assert not manager._conversation_locks[cid].locked()
        assert manager.get_conversation_state(cid) == "chat"  # the holder let go
        manager.end_conversation(cid)
        assert cid not in manager.instances

    async def test_a_detach_from_a_sibling_task_mid_turn_is_refused_at_once(self):
        """``detach_conversations`` (``API.detach``, plan 9ee64bbc D-024) never waits for a turn:
        a sibling task gets ``FSMError`` at once and nothing is dropped."""
        manager, cid = _manager()

        def probe() -> None:
            with pytest.raises(FSMError, match="cannot be detached now"):
                manager.detach_conversations([cid])
            assert cid in manager.instances

        await _while_a_task_holds(manager, cid, probe)
        manager.detach_conversations(
            [cid]
        )  # the holder let go: dropped, no handler ran
        assert cid not in manager.instances

    async def test_a_sync_turn_from_the_loop_thread_is_refused_while_a_task_holds(self):
        manager, cid = _manager()

        def probe() -> None:
            with pytest.raises(FSMError, match="already being processed"):
                manager.process_message(cid, "hello")

        await _while_a_task_holds(manager, cid, probe)
        assert manager.process_message(cid, "hello") == "hi"  # free again

    def test_a_copy_context_handler_thread_reads_during_the_turn(self):
        manager, cid = _manager()
        seen: dict[str, Any] = {}

        def reads_through_the_manager() -> None:
            ctx = contextvars.copy_context()  # what the handler runner does
            seen["state"] = _in_thread(manager.get_conversation_state, cid, ctx=ctx)

        manager.handler_system.register_handler(
            create_handler("reader")
            .at(HandlerTiming.POST_PROCESSING)
            .do(lambda context: reads_through_the_manager() or {})
        )
        assert manager.process_message(cid, "hello") == "hi"
        assert seen == {"state": "chat"}


class TestAReaderQueuedBehindATurnMeetsAnEndedConversation:
    """A reader looks the conversation up under ``_lock``, lets go (D-005 of plan 9925aa3a: never
    block on ``conv_lock`` holding ``_lock``) and waits on the gate. An ``end_conversation``
    queued before it removes the conversation first, so the reader that gets the gate next must
    refuse with the not-found error of ``_conversation_entry`` and not return the data of a
    conversation that no longer exists. Kills: the re-check after the gate removed in either
    branch of ``_read_under_lock`` (the unbounded and the bounded reader) or in
    ``set_conversation_state``. The order is read, not assumed: both threads are seen in the
    gate queue (``_wait_queued``, the one poll of this file) before the turn lets go."""

    @pytest.mark.parametrize(
        "name",
        ["data", "state", "history", "ended", "end_snapshot", "set_state"],
    )
    def test_the_reader_raises_not_found_and_returns_nothing(self, name: str):
        manager, cid = _manager()
        readers: dict[str, Callable[[], Any]] = {
            "data": lambda: manager.get_conversation_data(cid),
            "state": lambda: manager.get_conversation_state(cid),
            "history": lambda: manager.get_conversation_history(cid),
            "ended": lambda: manager.has_conversation_ended(cid),
            "end_snapshot": lambda: manager.get_end_snapshot(cid),
            "set_state": lambda: manager.set_conversation_state(cid, "chat"),
        }
        gate = manager._conversation_locks[cid]
        outcome: dict[str, Any] = {}

        def run(label: str, fn: Callable[[], Any]) -> threading.Thread:
            def body() -> None:
                try:
                    outcome[label] = ("returned", fn())
                except BaseException as error:  # judged on the main thread
                    outcome[label] = ("raised", error)

            # an empty Context: a build whose plain threads inherit the Context would
            # inherit the ticket of the turn and re-enter instead of queueing
            ctx = contextvars.Context()
            thread = threading.Thread(target=lambda: ctx.run(body), daemon=True)
            thread.start()
            return thread

        claim = _claim_turn(manager, cid)  # a turn is in flight
        try:
            ender = run("end", lambda: manager.end_conversation(cid))
            _wait_queued(gate, 1)
            reader = run("read", readers[name])
            _wait_queued(gate, 2)
            assert len(gate._queue) == 2  # ender first, reader behind it
        finally:
            _release_turn(manager, cid, *claim)
        for thread in (ender, reader):
            thread.join(BOUND_SECONDS)
            assert not thread.is_alive()

        assert outcome["end"] == ("returned", None)
        assert cid not in manager.instances
        kind, error = outcome["read"]
        assert kind == "raised", (
            f"the reader returned {error!r} for an ended conversation"
        )
        assert isinstance(error, FSMError)
        assert str(error) == f"Conversation {cid} not found"


class TestAFanOutIsOneDriver:
    """A ``parallel`` state's branches run in ``settle``, after the turn released the gate. A second
    turn on that conversation is refused at once (never waits) by the settle mark of the root, from
    a branch, from another task and from another thread, and the refusal names the fan-out (plan
    e2f26d0e completion fix 9.4c; ``api/calls.py``, D-023 of plan baa37f40, D-031 of this plan)."""

    @staticmethod
    def _api(search: Callable[[str], str], *, concurrency: int = 1):
        from fsm_llm import API
        from fsm_llm.tools import ToolRegistry
        from tests.test_fsm_llm.test_one_graph_parallel_form import (
            _definition,
            _parallel,
        )

        tools = ToolRegistry()
        tools.register_function(search, name="search", description="search")
        return API.from_definition(
            _definition(_parallel(max_concurrency=concurrency)),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=tools,
        )

    @staticmethod
    def _record(api: Any, cid: str) -> Any:
        frame = api.conversation_stacks[cid][0].conversation_id
        return api.fsm_manager.copy_raw_context_data(frame).get("parallel_result")

    @staticmethod
    def _refused(error: BaseException | None) -> None:
        assert isinstance(error, FSMError), error
        assert "a parallel state's branches are running" in str(error)

    async def test_a_branch_that_advances_its_own_conversation_is_refused_at_once(self):
        seen: dict[str, Any] = {}

        def search(query: str) -> str:
            """Advance the conversation that runs this branch."""
            try:
                seen["api"].advance(seen["cid"])
            except BaseException as error:
                seen["error"] = error
            return query

        api = self._api(search)
        cid, _ = await api.astart_conversation({"queries": ["a"]})
        seen.update(api=api, cid=cid)
        await api.aadvance(cid)
        self._refused(seen.get("error"))
        assert self._record(api, cid)["status"] == "ok"  # the fan-out was not disturbed

    async def test_a_second_task_is_refused_at_once_and_the_first_turn_completes(self):
        started, release = threading.Event(), threading.Event()

        def search(query: str) -> str:
            """Hold the fan-out open."""
            started.set()
            release.wait(BOUND_SECONDS)
            return query

        api = self._api(search)
        cid, _ = await api.astart_conversation({"queries": ["a"]})
        first = asyncio.ensure_future(api.aadvance(cid))
        try:
            await asyncio.to_thread(started.wait, BOUND_SECONDS)
            with pytest.raises(FSMError) as caught:
                await asyncio.wait_for(api.aadvance(cid), BOUND_SECONDS)
            self._refused(caught.value)
        finally:
            release.set()
        await first
        assert self._record(api, cid)["status"] == "ok"

    def test_a_second_thread_is_refused_at_once_and_the_first_turn_completes(self):
        started, release = threading.Event(), threading.Event()

        def search(query: str) -> str:
            """Hold the fan-out open."""
            started.set()
            release.wait(BOUND_SECONDS)
            return query

        api = self._api(search, concurrency=2)
        cid, _ = api.start_conversation({"queries": ["a", "b"]})
        first = threading.Thread(target=api.advance, args=(cid,), daemon=True)
        first.start()
        try:
            assert started.wait(BOUND_SECONDS)
            error = None
            try:
                _in_thread(api.advance, cid)
            except FSMError as caught:
                error = caught
            self._refused(error)
        finally:
            release.set()
        first.join(BOUND_SECONDS)
        assert not first.is_alive()
        assert self._record(api, cid)["status"] == "ok"


class TestKnownLimits:
    """Behaviour the docs name as a limit (plan f150ec28 D-020). A row that fails here means
    the limit was fixed: remove its doc sentence and this row together."""

    def test_a_timed_out_handler_thread_still_re_enters_the_gate(self):
        """A handler that outlived its timeout runs on in a copy of the turn's Context, so it
        still carries the ticket and reads (or ends) its conversation DURING the turn, where an
        ``RLock`` made it wait. The read below returns while the turn is parked in Pass 2."""
        in_pass2, read_done = threading.Event(), threading.Event()
        seen: dict[str, Any] = {}

        class ParkedInPass2(ScriptedLLM):
            armed = False  # the greeting of the conversation is not the turn

            def generate_response(self, request):
                if self.armed:
                    in_pass2.set()
                    seen["read_before_the_turn_went_on"] = read_done.wait(BOUND_SECONDS)
                return super().generate_response(request)

        llm = ParkedInPass2(default_response="hi")
        manager, cid = _manager(llm)
        llm.armed = True
        manager.handler_system.handler_timeout = 0.05

        def straggler(context):
            in_pass2.wait(BOUND_SECONDS)  # the join timed out long ago
            try:
                seen["state"] = manager.get_conversation_state(cid)
            except (
                Exception
            ) as error:  # a fix makes the read wait or fail: the row ends
                seen["state"] = repr(error)
            read_done.set()
            return {}

        manager.handler_system.register_handler(
            create_handler("straggler").at(HandlerTiming.PRE_PROCESSING).do(straggler)
        )
        assert manager.process_message(cid, "hello") == "hi"
        assert seen == {"read_before_the_turn_went_on": True, "state": "chat"}


class _ParkedReply(ScriptedLLM):
    """Once armed, the next sync ``generate_response`` sets ``entered`` and waits for
    ``release`` (a turn parked in its Pass 2, on a plain thread)."""

    armed = False

    def __init__(self) -> None:
        super().__init__(default_response="r")
        self.entered, self.release = threading.Event(), threading.Event()

    def generate_response(self, request):
        if self.armed:
            self.armed = False
            self.entered.set()
            assert self.release.wait(BOUND_SECONDS)
        return super().generate_response(request)


class TestANoticeIsNoTurn:
    """``API.notify`` (plan 9ee64bbc step 9, D-029) is no turn: it never waits for one and never
    raises for one. A notice that comes during a turn is queued and the END settle of that turn
    takes it; a settle that finds the mark held by another entry only WAKES its holder, which
    looks again before it lets go, so a notice is never left behind (the lost wake-up)."""

    async def test_a_notice_from_a_sibling_task_mid_turn_is_queued_and_the_turn_end_takes_it(
        self,
    ):
        """Kills: a notify that waits for the turn, or raises for it."""
        from fsm_llm import API
        from tests.test_fsm_llm.test_call_settle import _Gate
        from tests.test_fsm_llm.test_wait_engine import _definition, _inbox, _record

        llm = _Gate(default_response="r")
        api = API.from_definition(_definition(), llm_interface=llm)
        cid, _ = await api.astart_conversation()
        llm.arm()
        turn = asyncio.create_task(api.aadvance(cid))  # start -> hold, parked in Pass 2
        await asyncio.wait_for(llm.entered.wait(), BOUND_SECONDS)
        await asyncio.wait_for(api.anotify(cid, "paid"), BOUND_SECONDS)
        assert _record(api, cid)["status"] == "running" and len(_inbox(api, cid)) == 1
        llm.release.set()
        step = await asyncio.wait_for(turn, BOUND_SECONDS)
        assert (step.state_after, step.suspended) == ("hold", None)
        assert _record(api, cid)["status"] == "ok" and _inbox(api, cid) == []

    @pytest.mark.parametrize("holder", ["notifier", "turn"])
    def test_a_notice_is_never_left_behind_by_the_holder_of_the_settle_mark(
        self, holder: str
    ):
        """The lost wake-up, on plain threads. ``notifier``: the settle of ``notify`` saw the turn
        in flight and still holds the mark when the turn's END settle runs. ``turn``: the END
        settle found no notice and still holds the mark when ``notify`` comes. Each time the
        other side only wakes the holder, which looks again and takes the notice. Red on the
        naive design (a refused or skipped END settle, a holder that lets go without looking:
        the notice stays queued and the record ``running``). Kills: the wake flag ignored."""
        from fsm_llm import API
        from fsm_llm.engine.api import calls
        from tests.test_fsm_llm.test_wait_engine import _definition, _inbox, _record

        llm = _ParkedReply()
        api = API.from_definition(_definition(), llm_interface=llm)
        cid, _ = api.start_conversation()
        park_at = {"notifier": ("notifier", 1), "turn": ("turn", 2)}[holder]
        parked, go = threading.Event(), threading.Event()
        rounds: dict[str, int] = {}
        real_round = calls._round

        async def round_(*args: Any, **kwargs: Any) -> bool:
            changed = await real_round(*args, **kwargs)
            name = threading.current_thread().name
            rounds[name] = rounds.get(name, 0) + 1
            if (
                name,
                rounds[name],
            ) == park_at:  # the holder, after a round that did nothing
                parked.set()
                assert go.wait(BOUND_SECONDS)
            return changed

        steps: list[Any] = []
        turn = threading.Thread(
            target=lambda: steps.append(api.advance(cid)), name="turn", daemon=True
        )
        notifier = threading.Thread(
            target=lambda: api.notify(cid, "paid"), name="notifier", daemon=True
        )
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(calls, "_round", round_)
            if holder == "notifier":
                llm.armed = True
                turn.start()
                assert llm.entered.wait(
                    BOUND_SECONDS
                )  # the turn is in flight at `hold`
                notifier.start()
                assert parked.wait(BOUND_SECONDS)  # notify holds the mark, saw the turn
                llm.release.set()
                turn.join(BOUND_SECONDS)  # its END settle only woke the holder
                assert (
                    not turn.is_alive() and steps[0].suspended is Reason.AWAITING_NOTICE
                )
                go.set()
                notifier.join(BOUND_SECONDS)
            else:
                turn.start()
                assert parked.wait(
                    BOUND_SECONDS
                )  # the END settle holds the mark, no notice
                notifier.start()
                notifier.join(
                    BOUND_SECONDS
                )  # notify only woke the holder: it is back at once
                assert not notifier.is_alive()
                go.set()
                turn.join(BOUND_SECONDS)
                assert steps[0].suspended is None
        assert not turn.is_alive() and not notifier.is_alive()
        assert _record(api, cid)["status"] == "ok" and _inbox(api, cid) == []
        assert api._call_marks.settling == set() and api._call_marks.wake == set()
