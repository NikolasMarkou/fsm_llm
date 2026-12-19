"""The async bodies of the pipeline answer like the sync ones (plan f150ec28, step 2).

Each body is written once as ``async def`` and the sync name is a ``run_sync`` wrapper, so a
row runs the same scripted work twice: sync, and async on a double whose ``a*`` twins really
suspend (``_Suspending``, one loop turn per call). A row compares what a caller can see: the
reply, the data, the history, the state, the bytes of every request in order and the usage
meter. ``suspensions`` equal to the number of calls proves every model call went through its
``a`` twin in async mode (a body that called the sync name there would not suspend). The
mutants each row kills are named in its docstring.
"""

from __future__ import annotations

import asyncio
import gc
import json
import threading
import time
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import patch

import pytest

from fsm_llm import API
from fsm_llm.aio import SuspendedInSyncModeError
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FSMError,
    RunBudgetExceededError,
)
from fsm_llm.engine.kinds import StateExecutor
from fsm_llm.handlers import HandlerTiming, create_handler
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM, final_reply
from tests.conftest import bind_api_clock
from tests.test_fsm_llm import kind_corpus as kc

#: Context keys that differ between two runs of the same script (an id or a clock).
_VOLATILE = {
    "_conversation_id",
    "_conversation_start",
    "_timestamp",
    "_transition_timestamp",
}


class _Suspending(ScriptedLLM):
    """A ``ScriptedLLM`` whose ``a*`` twins suspend once, then answer like the sync method."""

    suspensions = 0

    async def _hop(self) -> None:
        self.suspensions += 1
        await asyncio.sleep(0)

    async def acomplete(self, request):
        await self._hop()
        return await super().acomplete(request)

    async def agenerate_response(self, request):
        await self._hop()
        return await super().agenerate_response(request)

    async def aextract_field(self, request):
        await self._hop()
        return await super().aextract_field(request)

    async def aextract_bulk_data(self, request):
        await self._hop()
        return await super().aextract_bulk_data(request)


def _classify(intent: str):
    body = {"reasoning": "r", "intent": intent, "confidence": 0.9, "entities": {}}
    return final_reply(json.dumps(body))


def _fsm(*states: dict, initial: str = "a") -> Callable[[], dict]:
    return lambda: kc._fsm("Probe", initial, *states)


def _boom(context):
    raise RuntimeError("boom")


class _Scenario(NamedTuple):
    """A definition, a script for the double, and the messages of its turns (``None``: a
    message-free step); ``advance`` steps run before the work starts."""

    fsm: Callable[[], dict]
    llm: Callable[[type], ScriptedLLM]
    turns: tuple[str | None, ...] = ()
    context: dict | None = None
    advance: int = 0
    handlers: tuple = ()


_PLAIN_SCRIPT = dict(
    extraction_data={"name": "Ada", "item": "lamp"},
    responses={"greet": "Hello", "choose": "What now?", "confirm": "Done."},
)
_TIE = _fsm(
    kc._state("a", response_instructions="Hi.", transitions=[kc._go("b"), kc._go("c")]),
    kc._state("b", response_instructions="B."),
    kc._state("c", response_instructions="C."),
)
_QUIET = _fsm(
    kc._state("a", response_instructions="", transitions=[kc._go("end")]),
    kc._state("end", response_instructions=""),
)
_SCENARIOS = {
    # field, bulk (the additive pass of the second turn), classification, the extraction
    # after a transition, Pass 2
    "plain": _Scenario(
        kc._plain_fsm,
        lambda cls: cls([_classify("buy")] * 2, **_PLAIN_SCRIPT),
        ("I am Ada", "I want a lamp"),
    ),
    # an AMBIGUOUS tie: the classifier picks the target
    "tie": _Scenario(
        _TIE,
        lambda cls: cls([_classify("b")], responses={"a": "Hi.", "b": "B."}),
        ("pick",),
    ),
    # silent states: no greeting call, a reply of "" and nothing added to the history
    "quiet": _Scenario(_QUIET, lambda cls: cls(), ("go",)),
    # a completion state: Pass 1 is one ``complete`` call; two message-free steps first
    "completion": _Scenario(
        kc._tool_fsm,
        lambda cls: cls([final_reply("5")], default_response="Fine."),
        ("please hurry",),
        {"_completion_messages": [{"role": "user", "content": "What is 2 + 3?"}]},
        advance=1,
    ),
    "steps": _Scenario(
        kc._tool_fsm,
        lambda cls: cls([final_reply("5")], default_response="Fine."),
        (None, None),
        {"_completion_messages": [{"role": "user", "content": "What is 2 + 3?"}]},
    ),
    # Pass 2 fails (no reply for "choose"): the whole turn rolls back
    "pass2_failure": _Scenario(
        kc._plain_fsm,
        lambda cls: cls(
            [_classify("buy")],
            extraction_data={"name": "Ada"},
            responses={"greet": "Hi"},
        ),
        ("I am Ada",),
    ),
    # a critical POST_PROCESSING handler raises after Pass 1 committed: the turn rolls back
    "handler_failure": _Scenario(
        kc._plain_fsm,
        lambda cls: cls([_classify("buy")], **_PLAIN_SCRIPT),
        ("I am Ada",),
        handlers=(
            create_handler("boom")
            .at(HandlerTiming.POST_PROCESSING)
            .critical()
            .do(_boom),
        ),
    ),
}


def _requests(llm: ScriptedLLM) -> list[tuple[str, str]]:
    """Every call in order with its request bytes (what ``test_kind_equality`` pins)."""
    return [
        (name, json.dumps(req.model_dump(mode="json"), sort_keys=True))
        for name, req in llm.call_history
    ]


def _bind(name: str, cls: type[ScriptedLLM]):
    """A started conversation of a scenario: its pipeline, instance, id and state."""
    scenario = _SCENARIOS[name]
    llm = scenario.llm(cls)
    api = API.from_definition(scenario.fsm(), llm_interface=llm)
    for handler in scenario.handlers:
        api.register_handler(handler)
    cid, _ = api.start_conversation(initial_context=scenario.context)
    for _ in range(scenario.advance):
        api.advance(cid)
    manager = api.fsm_manager
    instance = manager.instances[cid]
    return SimpleNamespace(
        llm=llm,
        pipeline=manager._pipeline,
        instance=instance,
        cid=cid,
        state=manager._pipeline.get_state(instance, cid),
        calls0=len(llm.call_history),
        turns=scenario.turns,
    )


def _seen(bound, outcome) -> dict[str, Any]:
    """What a caller can see of a conversation after some work."""
    instance = bound.instance
    return {
        "outcome": outcome,
        "state": instance.current_state,
        "data": {k: v for k, v in instance.context.data.items() if k not in _VOLATILE},
        "history": list(instance.context.conversation.exchanges),
        "requests": _requests(bound.llm),
        "usage": bound.llm.usage(),
    }


async def _parity(name: str, sync_work, async_work) -> int:
    """Run the work sync on a plain double and async on a suspending one and compare; prove
    every model call of the async run went through its ``a`` twin. Returns the suspensions."""
    want, got = _bind(name, ScriptedLLM), _bind(name, _Suspending)
    expected = _seen(want, sync_work(want))
    assert _seen(got, await async_work(got)) == expected
    assert got.llm.suspensions == len(got.llm.call_history) - got.calls0
    return got.llm.suspensions


def _outcome(call, show=lambda value: value):
    """``show(call())``, or the type of the error it raised (a message names the double)."""
    try:
        return show(call())
    except Exception as exc:
        return type(exc).__name__


async def _aoutcome(awaitable, show=lambda value: value):
    try:
        return show(await awaitable)
    except Exception as exc:
        return type(exc).__name__


def dump(response):
    return response.model_dump()


class _SyncOnly(StateExecutor):
    """The shape of the custom executors of the suite: only the sync methods."""

    def __init__(self) -> None:
        self.threads: list[int] = []

    def extract(self, pipeline, instance, user_message, conversation_id, state):
        self.threads.append(threading.get_ident())
        return DataExtractionResponse(extracted_data={"k": 1})

    def after_transition(self, *args):
        self.threads.append(threading.get_ident())


class TestDefaultTwinsOfAnExecutor:
    """Kills: no default (AttributeError), a default that never leaves the loop thread
    (the worker row), a default that always hops (the sync-mode row)."""


def _play(bound):
    """The scenario's turns, then a greeting, through the SYNC names (a failure is its type)."""
    pipeline, instance, cid = bound.pipeline, bound.instance, bound.cid
    out = []
    for message in bound.turns:
        if message is None:
            out.append(_outcome(partial(pipeline.advance, instance, cid), repr))
            continue
        instance.context.conversation.add_user_message(message)
        out.append(_outcome(partial(pipeline.process, instance, message, cid)))
    out.append(_outcome(partial(pipeline.generate_initial_response, instance, cid)))
    return out


async def _aplay(bound):
    """The same work through ``aprocess``, ``aadvance`` and ``agenerate_initial_response``."""
    pipeline, instance, cid = bound.pipeline, bound.instance, bound.cid
    out = []
    for message in bound.turns:
        if message is None:
            out.append(await _aoutcome(pipeline.aadvance(instance, cid), repr))
            continue
        instance.context.conversation.add_user_message(message)
        out.append(await _aoutcome(pipeline.aprocess(instance, message, cid)))
    out.append(await _aoutcome(pipeline.agenerate_initial_response(instance, cid)))
    return out


# ----------------------------------------------------------------------------------------------
# Step 3.1: the API entries (aconverse, aadvance, astart_conversation) over the manager gate
# ----------------------------------------------------------------------------------------------

_CID = (
    "conv-1"  # a fixed id (the internal restore seam) so two logs compare line by line
)
_CHAT = _fsm(
    kc._state(
        "chat",
        response_instructions="Reply.",
        transitions=[
            kc._go("bye", conditions=kc._when("done", {"==": [{"var": "done"}, True]}))
        ],
    ),
    kc._state("bye", response_instructions="Bye."),
    initial="chat",
)


class _Gated(_Suspending):
    """After ``arm()`` the first ``agenerate_response`` parks on ``release`` (``entered`` is set)."""

    armed = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.entered, self.release = asyncio.Event(), asyncio.Event()

    def arm(self) -> None:
        self.armed = True

    async def agenerate_response(self, request):
        if self.armed:
            self.armed = False
            self.entered.set()
            await self.release.wait()
        return await super().agenerate_response(request)


def _events(log: EventLog) -> list[tuple]:
    """The log of ``_CID`` as comparable rows: every field but the clock and the blob refs."""
    return [
        tuple(
            sorted((k, repr(v)) for k, v in e.items() if k != "ts" and "_ref" not in k)
        )
        for e in log.read(_CID)
    ]


def _build_api(name: str, cls: type[ScriptedLLM], **api_kwargs):
    scenario = _SCENARIOS[name]
    llm = scenario.llm(cls)
    api = API.from_definition(scenario.fsm(), llm_interface=llm, **api_kwargs)
    for handler in scenario.handlers:
        api.register_handler(handler)
    return api, llm, scenario


def _sync_work(api, scenario):
    cid, greeting = api.start_conversation(scenario.context, _conversation_id=_CID)
    out = [greeting]
    for message in scenario.turns:
        call = (
            partial(api.advance, cid)
            if message is None
            else partial(api.converse, message, cid)
        )
        out.append(_outcome(call, repr))
    return out


async def _async_work(api, scenario):
    cid, greeting = await api.astart_conversation(
        scenario.context, _conversation_id=_CID
    )
    out = [greeting]
    for message in scenario.turns:
        call = api.aadvance(cid) if message is None else api.aconverse(message, cid)
        out.append(await _aoutcome(call, repr))
    return out


def _api_seen(api, llm, out):
    return {
        "out": out,
        "data": api.get_data(_CID),
        "history": api.get_conversation_history(_CID),
        "state": api.get_current_state(_CID),
        "requests": _requests(llm),
        "usage": llm.usage(),
    }


class TestApiEntries:
    async def test_a_failed_async_turn_leaves_the_pre_turn_conversation_and_the_gate_free(
        self,
    ):
        """Absolute (both names run one body, so parity cannot see a lost rollback). Kills: the
        user message left in the history, a claim that is not released."""
        llm = ScriptedLLM(default_response="ok")  # no extraction script: Pass 2 only
        api = API.from_definition(_CHAT(), llm_interface=llm)
        cid, _ = await api.astart_conversation()
        before = api.get_conversation_history(cid)
        with patch.object(llm, "generate_response", side_effect=RuntimeError("down")):
            with pytest.raises(FSMError):
                await api.aconverse("hi", cid)
        assert api.get_conversation_history(cid) == before
        assert await api.aconverse("again", cid) == "ok"  # the gate was released


class TestInterleaveAndRefusal:
    async def test_a_second_turn_on_a_busy_conversation_is_refused_and_the_first_finishes(
        self,
    ):
        """Another task (async or sync name, a step too) is refused with the existing text and
        waits for nothing; the first turn ends intact and the gate is free afterwards. Kills: a
        claim that is skipped in the async body (no refusal), a turn that does not release."""
        llm = _Gated(default_response="ok")
        api = API.from_definition(_CHAT(), llm_interface=llm)
        cid, _ = await api.astart_conversation()
        llm.arm()
        first = asyncio.create_task(api.aconverse("one", cid))
        await asyncio.wait_for(llm.entered.wait(), 10)  # a bound: a hang fails the row
        for refused in (
            api.aconverse("two", cid),
            api.aadvance(cid),
        ):
            with pytest.raises(FSMError, match="already being processed"):
                await refused
        with pytest.raises(FSMError, match="already being processed"):
            api.converse("two", cid)  # the sync name on the loop thread
        llm.release.set()
        assert await first == "ok"
        assert [list(e) for e in api.get_conversation_history(cid)] == [
            ["system"],
            ["user"],
            ["system"],
        ]
        assert await api.aconverse("three", cid) == "ok"


# ----------------------------------------------------------------------------------------------
# Step 3.2: streams (aconverse_stream, aadvance_stream and the sync names over them)
# ----------------------------------------------------------------------------------------------


class _Streaming(_Gated):
    """``_Gated`` whose async stream suspends once per chunk, so a consumer can be parked."""

    async def agenerate_response_stream(self, request):
        async for chunk in super().agenerate_response_stream(request):
            await self._hop()
            yield chunk


def _stream_api(cls=_Streaming, **kwargs):
    llm = cls(stream_chunks=["a", "b", "c"], default_response="abc")
    return API.from_definition(_CHAT(), llm_interface=llm, **kwargs), llm


async def _collect(stream) -> list[str]:
    return [chunk async for chunk in stream]


def _loop_errors() -> list[dict]:
    """Install a recorder on the running loop's exception handler (what an asyncgen
    finalizer that could not reset a ContextVar token reports)."""
    seen: list[dict] = []
    asyncio.get_running_loop().set_exception_handler(
        lambda _loop, ctx: seen.append(ctx)
    )
    return seen


async def _settle(done) -> None:
    """Let the loop run until ``done()`` (a finalizer task), bounded by turns, no sleeps."""
    for _ in range(200):
        if done():
            return
        await asyncio.sleep(0)


class TestStreams:
    async def test_a_consumer_that_breaks_without_aclose_leaves_no_loop_error_and_no_claim(
        self,
    ):
        """The probe p7 shape: the finalizer runs ``aclose`` in a new task (another Context) and
        no ContextVar token may be reset there; the abandoned turn keeps the partial reply and
        releases the conversation. Kills: a ContextVar bound across a ``yield`` (the loop's
        exception handler sees a ``ValueError``), a release that stays unreached."""
        errors = _loop_errors()
        api, _ = _stream_api()
        cid, _ = await api.astart_conversation()
        stream = api.aconverse_stream("hi", cid)
        async for _chunk in stream:
            break
        del stream
        gc.collect()
        await _settle(lambda: not api.fsm_manager._active_turns)
        assert not api.fsm_manager._active_turns and errors == []
        assert api.get_conversation_history(cid)[-2:] == [
            {"user": "hi"},
            {"system": "a"},
        ]
        assert await api.aconverse("again", cid) == "abc"

    async def test_aclose_keeps_the_partial_reply_and_a_busy_stream_refuses_a_second_turn(
        self,
    ):
        """While the stream is parked mid-reply a second turn is refused; ``aclose`` then keeps
        the user message and the partial reply (today's abandonment rule) and frees the
        conversation. Kills: a GeneratorExit that drops the partial reply, a release outside the
        ``finally``."""
        api, _ = _stream_api()
        cid, _ = await api.astart_conversation()
        stream = api.aconverse_stream("hi", cid)
        assert await stream.__anext__() == "a"
        with pytest.raises(FSMError, match="already being processed"):
            await api.aconverse("again", cid)
        await stream.aclose()
        assert api.get_conversation_history(cid)[-2:] == [
            {"user": "hi"},
            {"system": "a"},
        ]
        assert await api.aconverse("again", cid) == "abc"


# ----------------------------------------------------------------------------------------------
# Step 3.3: the run loops (arun_until_terminal, arun_until_terminal_stream)
# ----------------------------------------------------------------------------------------------

_RUN = _fsm(
    kc._state("a", response_instructions="A.", transitions=[kc._go("b")]),
    kc._state("b", response_instructions="B.", transitions=[kc._go("c")]),
    kc._state("c", response_instructions="C."),
    initial="a",
)
_CHILD = _fsm(
    kc._state("x", response_instructions="X.", transitions=[kc._go("y")]),
    kc._state("y", response_instructions="Y."),
    initial="x",
)


def _run_api(cls=_Suspending, **kwargs):
    llm = cls(default_response="r", stream_chunks=["p", "q"])
    api = API.from_definition(_RUN(), llm_interface=llm, **kwargs)
    cid, _ = api.start_conversation(_conversation_id=_CID)
    return api, llm, cid


def _steps(results) -> list[tuple]:
    return [(r.state_before, r.state_after, r.response, r.ended) for r in results]


class _Ticking:
    """The ``time`` binding of the API modules: ``monotonic`` moves when the double says so."""

    now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


class _SlowReplies(_Suspending):
    """Every reply costs ``seconds`` on a fake clock."""

    def __init__(self, clock, seconds, **kwargs):
        super().__init__(**kwargs)
        self.clock, self.seconds = clock, seconds

    def generate_response(self, request):
        self.clock.now += self.seconds
        return super().generate_response(request)


class TestRunLoops:
    async def test_a_spent_step_budget_raises_after_the_steps_it_allowed(self):
        """Absolute: one step ran and is kept, the next never started. Kills: a budget check
        that moves after the step, a check that is skipped."""
        api, _, _ = _run_api()
        with pytest.raises(RunBudgetExceededError) as spent:
            await api.arun_until_terminal(_CID, max_steps=1)
        assert (spent.value.budget, spent.value.limit, spent.value.steps_done) == (
            "steps",
            1,
            1,
        )
        assert api.get_current_state(_CID) == "b"
        with pytest.raises(RunBudgetExceededError) as sync_spent:
            _run_api()[0].run_until_terminal(_CID, max_steps=1)
        assert str(spent.value) == str(sync_spent.value)

    async def test_a_spent_seconds_budget_stops_before_the_next_step(self, monkeypatch):
        """The injected clock moves 10 s per reply against a 5 s budget: step 1 runs, step 2
        never starts. Kills: a seconds check that is skipped or run after the step."""
        clock = _Ticking()
        bind_api_clock(monkeypatch, clock)
        api, _, _ = _run_api(lambda **kw: _SlowReplies(clock, 10.0, **kw))
        clock.now = 1000.0  # the greeting's cost is before the run's own start
        with pytest.raises(RunBudgetExceededError) as spent:
            await api.arun_until_terminal(_CID, max_steps=9, max_seconds=5.0)
        assert (spent.value.budget, spent.value.steps_done) == ("seconds", 1)
        assert api.get_current_state(_CID) == "b"

    def test_a_sync_run_with_a_suspending_async_hook_raises_the_kernel_error(self):
        """The sync run loops step the hook's coroutine with ``run_sync``: one that really
        suspends raises ``SuspendedInSyncModeError``, as an ordinary error inside the round
        generator, and the conversation is free for the next turn. One that does not suspend
        runs. Kills: a hook awaited bare in sync mode (a bare ``RuntimeError`` "aclose():
        asynchronous generator is already running" comes out), a hook never awaited."""
        api, _, cid = _run_api(ScriptedLLM)
        seen: list[int] = []

        async def suspends(n):
            seen.append(n)
            await asyncio.sleep(0)

        async def quiet(n):
            seen.append(-n)

        with pytest.raises(SuspendedInSyncModeError):
            api.run_until_terminal(cid, max_steps=2, before_step=suspends)
        with pytest.raises(SuspendedInSyncModeError):
            list(api.run_until_terminal_stream(cid, max_steps=2, before_step=suspends))
        assert seen == [1, 1]
        assert not api.fsm_manager._conversation_locks[cid].locked()
        assert api.run_until_terminal(cid, max_steps=2, before_step=quiet)
        assert seen[2:] == [-1, -2]
