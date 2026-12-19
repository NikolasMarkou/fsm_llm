"""The turn scope of the runtime layer (plan 21e6f00d step 6): ``emit``, the request observer,
the engine fallback ``llm_call`` and the per-step scope of a stream (``aio.asteps``).

The provider is the patched ``fsm_llm.llm.providers.litellm.completion`` binding; the model
double is ``ScriptedLLM``. Bytes and counts, never timing. Unverified until the Windows run:
nothing here opens a file itself (the files are ``stores.jsonl``'s and ``blobs``').
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any
from unittest.mock import patch

import pytest

from fsm_llm.aio import asteps, iterate_sync
from fsm_llm.core.definitions import (
    CompletionRequest,
    LLMResponseError,
    ResponseGenerationRequest,
)
from fsm_llm.llm import LiteLLMInterface
from fsm_llm.llm import observer as obs
from fsm_llm.runtime import (
    EventLog,
    EventType,
    LogWriteError,
    bind,
    current_scope,
    emit,
    llm_call,
)
from fsm_llm.runtime.events import EventPayloadError
from fsm_llm.runtime.scope import TurnScope, activate
from fsm_llm.runtime.stores import jsonl
from fsm_llm.testing import ScriptedLLM, final_reply
from tests.test_fsm_llm.event_log_support import (
    _reply,
    _Wrapper,
    sync_stream,
    tree_bytes,
)

ROOT = "root-1"
COMPLETION = "fsm_llm.llm.providers.litellm.completion"
_SECRETS = {
    "api_key": "sk-SECRET-key-0001",
    "api_base": "http://secret-host:1",
    "extra_headers": {"Authorization": "Bearer SECRET-bearer"},
}
_SECRET_TEXT = ("sk-SECRET-key-0001", "secret-host", "SECRET-bearer")


def _llm() -> LiteLLMInterface:
    return LiteLLMInterface(model="gpt-4o", **_SECRETS)


def _request(text: str = "hi") -> ResponseGenerationRequest:
    return ResponseGenerationRequest(system_prompt="Greet.", user_message=text)


def _events(log: EventLog, *types: str) -> list[dict[str, Any]]:
    return list(log.query(ROOT, types=types or None))


class _Unserializable:
    def model_dump(self, mode: str = "python") -> Any:
        raise TypeError("cannot dump this request")


class TestBinding:
    def test_bind_resets_on_an_exception_and_restores_an_outer_scope(
        self, log: Any
    ) -> None:
        with bind(log, ROOT) as outer:
            with pytest.raises(RuntimeError):
                with bind(log, ROOT, frame=1):
                    raise RuntimeError("inside")
            assert current_scope() is outer and obs._ACTIVE.get() is outer.observer
        assert current_scope() is None and obs._ACTIVE.get() is None

    def test_emit_refuses_an_unknown_type_and_a_reserved_field(self, log: Any) -> None:
        with bind(log, ROOT):
            with pytest.raises(ValueError):
                emit("llm_request")
            with pytest.raises(EventPayloadError):
                emit(EventType.CONTEXT_RECORD, seq=9)


class TestTheSyncReaders:
    """``scoped_iter`` and ``LlmCall.stream`` are the public sync forms of ``asteps`` and
    ``LlmCall.astream``. They step a host's iterator directly: an ``iterate_sync`` wrapper
    would run it with ``aio.SYNC`` set, and async code it runs would take the sync path."""


def _scoped(scope: TurnScope, source: Any) -> Any:
    """*source* bound per step, as ``engine/api/events.event_stream`` binds a turn's stream."""
    return iterate_sync(asteps(lambda: activate(scope), source))


class TestScopedStream:
    async def _generator(self, seen: list[Any]) -> Any:
        try:
            for item in range(3):
                seen.append(current_scope())
                yield item
        finally:
            seen.append(("finally", current_scope()))
            emit(EventType.CONTEXT_RECORD, source="closing")

    def test_a_stream_resumed_on_another_thread_raises_nothing(self, log: Any) -> None:
        seen: list[Any] = []
        stream = _scoped(TurnScope(log, ROOT), self._generator(seen))
        results: list[Any] = []

        def step() -> None:
            try:
                results.append((next(stream), current_scope()))
            except BaseException as exc:
                results.append(exc)

        for _ in range(2):
            thread = threading.Thread(target=step)
            thread.start()
            thread.join()
        assert results == [(0, None), (1, None)]
        stream.close()
        assert current_scope() is None


class TestObserverPath:
    def _run(self, log: Any, reply: Any = None) -> tuple[LiteLLMInterface, dict]:
        llm, captured = _llm(), {}

        def completion(**kwargs: Any) -> Any:
            captured.update(kwargs)
            captured["seen"] = [e["type"] for e in log.read(ROOT)]
            captured["fsyncs"] = len(fsyncs)
            return reply or _reply()

        fsyncs: list[int] = []
        real = jsonl._fsync
        with (
            patch.object(jsonl, "_fsync", lambda fd: (fsyncs.append(fd), real(fd))[1]),
            patch(COMPLETION, completion),
            bind(log, ROOT),
        ):
            llm.generate_response(_request())
        return llm, captured

    def test_a_failing_request_checkpoint_means_no_provider_call_and_no_count(
        self, log: Any
    ) -> None:
        llm, called = _llm(), []
        with (
            patch.object(jsonl, "_fsync", side_effect=OSError("disk")),
            patch(COMPLETION, lambda **kw: called.append(kw)),
            bind(log, ROOT),
            pytest.raises(LLMResponseError, match="model call was not made"),
        ):
            llm.generate_response(_request())
        assert called == [] and llm.usage().calls == 0
        assert [e["type"] for e in _events(log)] == ["llm/request"]

    def test_a_provider_error_is_logged_by_type_and_status_only(self, log: Any) -> None:
        class Down(Exception):
            status_code = 503

        def completion(**kwargs: Any) -> Any:
            raise Down("provider said sk-SECRET-key-0001 is wrong")

        with patch(COMPLETION, completion), bind(log, ROOT):
            with pytest.raises(LLMResponseError):
                _llm().generate_response(_request())
        request, error = _events(log)
        assert error["type"] == "provider/error"
        assert (error["error_type"], error["status_code"]) == ("Down", 503)
        assert error["request_seq"] == request["seq"]
        assert b"provider said" not in tree_bytes(log.root)
        assert b"sk-SECRET" not in tree_bytes(log.root)


class TestEngineFallback:
    def _complete(self, llm: ScriptedLLM) -> Any:
        request = CompletionRequest(messages=[{"role": "user", "content": "hi"}])
        with llm_call(llm, "completion", request) as call:
            reply = llm.complete(request)
            call.response(reply)
        return request, reply

    def test_a_failing_checkpoint_means_the_double_is_not_called(
        self, log: Any
    ) -> None:
        llm = ScriptedLLM(replies=[final_reply("x")])
        with (
            patch.object(jsonl, "_fsync", side_effect=OSError("disk")),
            bind(log, ROOT),
            pytest.raises(LogWriteError, match="model call was not made"),
        ):
            self._complete(llm)
        assert llm.requests == [] and obs._ACTIVE.get() is None

    def test_an_unserializable_request_fails_closed(self, log: Any) -> None:
        ran: list[int] = []
        with bind(log, ROOT), pytest.raises(LogWriteError, match="not made"):
            with llm_call(ScriptedLLM(), "completion", _Unserializable()):
                ran.append(1)
        assert ran == [] and _events(log) == []

    def test_an_error_is_logged_by_type_name_only_and_propagates(
        self, log: Any
    ) -> None:
        llm = ScriptedLLM(replies=[LLMResponseError("provider text sk-LEAK-0001")])
        with bind(log, ROOT), pytest.raises(LLMResponseError):
            self._complete(llm)
        request, error = _events(log)
        assert error["type"] == "provider/error"
        assert error["error_type"] == "LLMResponseError"
        assert error["request_seq"] == request["seq"] and error["source"] == "engine"
        assert b"sk-LEAK" not in tree_bytes(log.root)

    async def test_a_cancelled_call_is_a_provider_error_and_is_raised_again(
        self, log: Any
    ) -> None:
        llm = ScriptedLLM(replies=[final_reply("x")])  # not observed: logged here
        request = CompletionRequest(messages=[{"role": "user", "content": "hi"}])

        async def call() -> None:
            with llm_call(llm, "completion", request):
                await asyncio.Event().wait()

        with bind(log, ROOT):
            task = asyncio.ensure_future(call())
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        sent, error = _events(log)
        assert (sent["type"], error["type"]) == ("llm/request", "provider/error")
        assert error["error_type"] == "CancelledError"
        assert error["request_seq"] == sent["seq"]

    def test_a_cancelled_stream_stays_abandoned_not_an_error(self, log: Any) -> None:
        llm = ScriptedLLM(replies=[final_reply("x")])
        with bind(log, ROOT), pytest.raises(asyncio.CancelledError):
            with llm_call(llm, "response_stream", _request(), stream=True) as call:
                try:
                    raise asyncio.CancelledError
                finally:
                    call.stream_done("par")
        assert [e["type"] for e in _events(log)] == ["llm/request", "llm/response"]

    def test_a_failing_response_write_never_hides_the_reply(self, log: Any) -> None:
        real = log.append

        def append(conversation_id: str, kind: Any, **fields: Any) -> int:
            if EventType.from_string(kind) is EventType.LLM_RESPONSE:
                raise LogWriteError("disk")
            return real(conversation_id, kind, **fields)

        llm = ScriptedLLM(replies=[final_reply("x")])
        with patch.object(log, "append", append), bind(log, ROOT):
            _, reply = self._complete(llm)
        assert reply.text == "x"
        assert [e["type"] for e in _events(log)] == ["llm/request"]


def _read_stream(llm: Any, request: Any, *, abandon_after: int | None = None) -> str:
    """One streamed call as ``engine/turn/pass2.py`` makes it, through ``call.astream``."""
    chunks: list[str] = []
    with llm_call(llm, "response_stream", request, stream=True) as call:
        try:
            for index, chunk in enumerate(
                sync_stream(call, llm.generate_response_stream(request))
            ):
                chunks.append(chunk)
                if abandon_after is not None and index + 1 == abandon_after:
                    break
        finally:
            call.stream_done("".join(chunks))
    return "".join(chunks)


class _ClosingStream(_Wrapper):
    """A wrapper that keeps a second reference to the provider generator it hands out."""

    def __init__(self) -> None:
        super().__init__()
        self.held: list[Any] = []
        self.closed = 0

    def generate_response_stream(self, request: Any) -> Any:
        def provider() -> Any:
            try:
                yield from ("a", "b", "c")
            finally:
                self.closed += 1

        stream = provider()
        self.held.append(stream)  # another reference keeps the generator alive
        return stream


class TestAStreamLinksItsOwnRequestOnly:
    """D3 (plan 52ce5464, runtime audit 1.1 and 1.3): what a stream's outcome event points at,
    and what happens to the provider stream when the reader stops."""

    def _earlier_call(self, log: Any, llm: LiteLLMInterface) -> None:
        with patch(COMPLETION, lambda **kw: _reply()):
            llm.generate_response(
                _request()
            )  # seq 1 and 2: an answered call of this scope

    def test_a_stream_that_fails_before_its_request_is_logged_links_no_request(
        self, log: Any
    ) -> None:
        llm = _llm()
        with bind(log, ROOT):
            self._earlier_call(log, llm)
            with patch.object(
                LiteLLMInterface, "_build_call_params", side_effect=RuntimeError("boom")
            ):
                with pytest.raises(LLMResponseError):
                    _read_stream(llm, _request())
        (error,) = _events(log, "provider/error")
        assert error["stream"] is True and error["request_seq"] is None
        assert [e["seq"] for e in _events(log, "llm/request")] == [1]  # never a second
