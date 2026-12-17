"""What a failed turn leaves behind, one row per exception class and turn path.

The non-stream turn and the stream turn of ``FSMManager`` share their error arms
(``engine/fsm/turns.py`` ``_turn_arms``); what is restored is decided below them, by the two
driver bodies, and differs on purpose for ``GeneratorExit``: a closed ``aconverse`` is rolled
back whole, an abandoned stream keeps its partial reply. Each row drives a public entry of
``API`` (sync and async, with and without the event log) and pins the state, the history, the
ERROR handlers, the error log line, what the caller is given and the ``turn/end`` outcome.
"""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMError, LLMResponseError
from fsm_llm.handlers import HandlerTiming, create_handler
from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM

_FSM = {
    "name": "arms",
    "description": "three states in a row",
    "initial_state": "a",
    "states": {
        "a": {
            "id": "a",
            "description": "a",
            "purpose": "a",
            "response_instructions": "Reply",
            "transitions": [{"target_state": "b", "description": "on"}],
        },
        "b": {
            "id": "b",
            "description": "b",
            "purpose": "b",
            "response_instructions": "Reply",
            "set": {"touched": 1},
            "transitions": [{"target_state": "c", "description": "on"}],
        },
        "c": {
            "id": "c",
            "description": "c",
            "purpose": "c",
            "response_instructions": "Bye",
        },
    },
}

_ENTRIES = ["converse", "advance", "converse_stream", "advance_stream"]
_STREAMS = ["converse_stream", "advance_stream"]
_PASSES = ["pass1", "pass2"]


def _says(entry: str) -> str:
    return "advance conversation" if "advance" in entry else "process message"


@dataclass
class _Run:
    api: API
    cid: str
    before: list[dict[str, str]]
    handled: list[list[dict[str, str]]] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    @property
    def history(self) -> list[dict[str, str]]:
        instance = self.api.fsm_manager.instances[self.cid]
        return list(instance.context.conversation.exchanges)

    @property
    def state(self) -> str:
        return self.api.fsm_manager.instances[self.cid].current_state

    def turn_ends(self) -> list[str]:
        log = self.api.event_log
        if log is None:
            return []
        # a closed turn queues its `turn/end` and does not wait for it
        asyncio.run(log.lane_call(self.cid, lambda: None))
        return [e["outcome"] for e in log.read(self.cid) if e["type"] == "turn/end"]


def _start(tmp_path, logged: bool, *, handler_raises: bool = False) -> _Run:
    kwargs: dict[str, Any] = {"event_log": EventLog(tmp_path)} if logged else {}
    if handler_raises:
        kwargs["handler_error_mode"] = "raise"
    llm = ScriptedLLM(stream_chunks=["par", "tial"], default_response="partial")
    api = API.from_definition(_FSM, llm_interface=llm, **kwargs)
    cid, _ = api.start_conversation()
    exchanges = api.fsm_manager.instances[cid].context.conversation.exchanges
    # a trailing user entry of an earlier turn: a message-free step must not pop it
    exchanges.append({"user": "earlier"})
    run = _Run(api, cid, list(exchanges))

    def on_error(context):
        run.handled.append(run.history)
        if handler_raises:
            raise RuntimeError("handler broke")
        return {}

    api.register_handler(create_handler("errors").at(HandlerTiming.ERROR).do(on_error))
    return run


def _inject(run: _Run, entry: str, phase: str, exc: BaseException) -> None:
    pipeline = run.api.fsm_manager._pipeline
    if phase == "pass1":
        real = pipeline._aexecute_extraction_and_transition_pass

        async def pass1(*args, **kwargs):
            await real(*args, **kwargs)
            raise exc

        pipeline._aexecute_extraction_and_transition_pass = pass1
    elif entry in _STREAMS:

        async def stream2(*args, **kwargs):
            yield "par"
            raise exc

        pipeline._stream_response_generation_pass = stream2
    else:

        async def pass2(*args, **kwargs):
            raise exc

        pipeline._execute_response_generation_pass = pass2


def _drive(run: _Run, entry: str, is_async: bool) -> BaseException | None:
    """Run one turn through the named entry; return what reached the caller."""
    args = (run.cid,) if "advance" in entry else ("hello", run.cid)

    async def body() -> BaseException | None:
        call = getattr(run.api, "a" + entry)
        try:
            if entry in _STREAMS:
                async with aclosing(call(*args)) as chunks:
                    async for _ in chunks:
                        pass
            else:
                await call(*args)
        except BaseException as got:
            return got
        return None

    sink = logger.add(
        lambda m: run.lines.append(m.record["message"]),
        level="ERROR",
        filter=lambda r: r["name"].startswith("fsm_llm.engine.fsm"),
    )
    logger.enable("fsm_llm")
    try:
        if is_async:
            return asyncio.run(body())
        try:
            result = getattr(run.api, entry)(*args)
            if entry in _STREAMS:
                list(result)
        except BaseException as got:
            return got
        return None
    finally:
        logger.disable("fsm_llm")
        logger.remove(sink)


def _turn_free(run: _Run) -> bool:
    manager = run.api.fsm_manager
    return (
        not manager._active_turns and not manager._conversation_locks[run.cid].locked()
    )


@pytest.mark.parametrize("logged", [False, True], ids=["nolog", "log"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("phase", _PASSES)
@pytest.mark.parametrize("entry", _ENTRIES)
class TestRaisedInTheTurn:
    def test_an_fsm_error_is_raised_as_it_is_after_the_error_handlers(
        self, entry, phase, is_async, logged, tmp_path
    ):
        run = _start(tmp_path, logged)
        exc = LLMResponseError("boom")
        _inject(run, entry, phase, exc)
        got = _drive(run, entry, is_async)
        assert got is exc
        assert run.state == ("b" if phase == "pass1" else "a")
        assert run.history == run.before
        assert run.handled == [run.before]  # once, and after the message was popped
        assert not any(line.startswith("Failed to") for line in run.lines)
        if logged:
            assert run.turn_ends() == [
                "abandoned" if phase == "pass1" else "rolled_back"
            ]
        assert _turn_free(run)

    def test_another_exception_is_logged_and_wrapped_after_the_error_handlers(
        self, entry, phase, is_async, logged, tmp_path
    ):
        run = _start(tmp_path, logged)
        exc = ValueError("boom")
        _inject(run, entry, phase, exc)
        got = _drive(run, entry, is_async)
        assert type(got) is FSMError
        assert str(got) == f"Failed to {_says(entry)}: boom"
        assert got.__cause__ is exc
        assert run.state == ("b" if phase == "pass1" else "a")
        assert run.history == run.before
        assert run.handled == [run.before]
        failed = [line for line in run.lines if line.startswith("Failed to")]
        assert len(failed) == 1
        assert failed[0].startswith(f"Failed to {_says(entry)}: boom\nTraceback")
        if logged:
            assert run.turn_ends() == [
                "abandoned" if phase == "pass1" else "rolled_back"
            ]
        assert _turn_free(run)

    def test_a_cancel_is_rolled_back_whole_and_runs_no_error_handler(
        self, entry, phase, is_async, logged, tmp_path
    ):
        run = _start(tmp_path, logged)
        exc = asyncio.CancelledError()
        _inject(run, entry, phase, exc)
        got = _drive(run, entry, is_async)
        assert got is exc
        assert run.state == "a"
        assert run.history == run.before
        assert run.handled == []
        assert not any(line.startswith("Failed to") for line in run.lines)
        if logged:
            assert run.turn_ends() == ["rolled_back"]
        assert _turn_free(run)

    @pytest.mark.parametrize("kind", [KeyboardInterrupt, SystemExit])
    def test_an_interrupt_is_rolled_back_whole_and_runs_no_error_handler(
        self, kind, entry, phase, is_async, logged, tmp_path
    ):
        run = _start(tmp_path, logged)
        exc = kind()
        _inject(run, entry, phase, exc)
        got = _drive(run, entry, is_async)
        assert got is exc
        assert run.state == "a"
        assert run.history == run.before
        assert run.handled == []
        assert not any(line.startswith("Failed to") for line in run.lines)
        if logged:
            assert run.turn_ends() == ["interrupted"]
        assert _turn_free(run)

    def test_a_generator_exit_restores_a_turn_and_not_a_stream(
        self, entry, phase, is_async, logged, tmp_path
    ):
        run = _start(tmp_path, logged)
        exc = GeneratorExit()
        _inject(run, entry, phase, exc)
        got = _drive(run, entry, is_async)
        assert got is exc
        assert run.state == ("b" if entry in _STREAMS else "a")
        assert run.history == run.before
        assert run.handled == []
        assert not any(line.startswith("Failed to") for line in run.lines)
        if logged:  # a turn closed whole reads as a cancelled one
            assert run.turn_ends() == [
                "abandoned" if entry in _STREAMS else "rolled_back"
            ]
        assert _turn_free(run)


@pytest.mark.parametrize("logged", [False, True], ids=["nolog", "log"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("entry", _ENTRIES)
@pytest.mark.parametrize("kind", [LLMResponseError, ValueError])
def test_an_error_handler_that_raises_replaces_the_failure(
    kind, entry, is_async, logged, tmp_path
):
    run = _start(tmp_path, logged, handler_raises=True)
    exc = kind("boom")
    _inject(run, entry, "pass2", exc)
    got = _drive(run, entry, is_async)
    assert isinstance(got, FSMError)
    assert "handler broke" in str(got)
    assert got.__cause__ is exc
    assert run.state == "a"
    assert run.history == run.before
    assert run.handled == [run.before]
    assert any(
        line.startswith("ERROR-timing handler failed while unwinding")
        for line in run.lines
    )
    if logged:
        assert run.turn_ends() == ["rolled_back"]
    assert _turn_free(run)


@pytest.mark.parametrize("logged", [False, True], ids=["nolog", "log"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("entry", _ENTRIES)
def test_a_terminal_state_is_refused_before_the_message_is_added(
    entry, is_async, logged, tmp_path
):
    run = _start(tmp_path, logged)
    run.api.fsm_manager.instances[run.cid].current_state = "c"
    got = _drive(run, entry, is_async)
    assert type(got) is FSMError
    assert str(got) == "Conversation has ended - current state 'c' is terminal"
    assert run.state == "c"
    assert run.history == run.before
    assert run.handled == []
    if logged:
        assert run.turn_ends() == ["rolled_back"]
    assert _turn_free(run)


@pytest.mark.parametrize("logged", [False, True], ids=["nolog", "log"])
@pytest.mark.parametrize(
    ("entry", "how"),
    [
        ("converse_stream", "close"),
        ("advance_stream", "close"),
        ("converse_stream", "aclose"),
        ("advance_stream", "aclose"),
        ("converse_stream", "athrow"),
        ("advance_stream", "athrow"),
    ],
)
def test_an_abandoned_stream_keeps_its_partial_reply(entry, how, logged, tmp_path):
    run = _start(tmp_path, logged)
    args = (run.cid,) if "advance" in entry else ("hello", run.cid)
    if how == "close":
        chunks = getattr(run.api, entry)(*args)
        assert next(chunks) == "par"
        chunks.close()
    else:

        async def body() -> None:
            stream = getattr(run.api, "a" + entry)(*args)
            assert await anext(stream) == "par"
            if how == "aclose":
                await stream.aclose()
            else:
                exc = asyncio.CancelledError()
                with pytest.raises(asyncio.CancelledError) as caught:
                    await stream.athrow(exc)
                assert caught.value is exc

        asyncio.run(body())
    added = [] if "advance" in entry else [{"user": "hello"}]
    assert run.state == "b"
    assert run.history == [*run.before, *added, {"system": "par"}]
    assert run.handled == []
    if logged:
        assert run.turn_ends() == ["abandoned"]
    assert _turn_free(run)
