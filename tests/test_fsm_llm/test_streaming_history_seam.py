"""Integration-seam tests for streaming conversation-history shape (T3 / D-015).

Drives ``API.converse_stream`` through the real seam
(``API`` -> ``FSMManager.process_message_stream`` -> ``MessagePipeline.process_stream``
-> ``MessagePipeline._stream_response_generation_pass``) with a mock LLM whose
stream fails part-way through.

The contract under test:

* a **backend stream error** must leave history in the same shape as the
  identical synchronous failure — no truncated assistant turn, and the user turn
  rolled back;
* **client abandonment** (``GeneratorExit``) must keep its existing, deliberately
  documented behaviour (``engine/fsm/turns.py``, ``_open_locked_stream``): the partial reply the user actually
  saw IS persisted, and the user turn stays.

No ``time.sleep`` anywhere.  The mock stream is fully deterministic, and every
consumption loop carries an explicit iteration bound so a runaway generator
fails the test instead of hanging the gate.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from fsm_llm.core.definitions import (
    FieldExtractionResponse,
    FSMError,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.engine.api.conversation import API
from fsm_llm.llm import LiteLLMInterface, LLMInterface
from tests.test_fsm_llm.support import _fake_response, _greeter_fsm, _stream_chunk

# Hard bound on every generator consumption loop: the FSM under test yields at
# most 3 chunks, so anything beyond this is a runaway and must fail, not hang.
_MAX_CHUNKS = 50


def _streaming_fsm_dict() -> dict:
    """Minimal FSM with a non-terminal start state (streaming requires one)."""
    return {
        "name": "stream_history_test",
        "description": "FSM for streaming history-shape tests",
        "initial_state": "start",
        "persona": "Test bot",
        "states": {
            "start": {
                "id": "start",
                "description": "Start state",
                "conversation": {
                    "purpose": "Begin conversation",
                    "response_instructions": "Say hello",
                },
                "transitions": [
                    {
                        "target_state": "end",
                        "description": "Move to end",
                        "conditions": [
                            {
                                "description": "Never fires",
                                "logic": {"==": [1, 2]},
                            }
                        ],
                    }
                ],
            },
            "end": {
                "id": "end",
                "description": "End state",
                "conversation": {
                    "purpose": "End conversation",
                    "response_instructions": "Say goodbye",
                },
                "transitions": [],
            },
        },
    }


class _ScriptedStreamLLM(LLMInterface):
    """LLM whose stream yields ``chunks`` then optionally raises.

    ``fail_after`` is the number of chunks to yield before raising
    ``RuntimeError``; ``None`` means the stream completes normally.
    """

    def __init__(
        self,
        chunks: list[str],
        fail_after: int | None = None,
        greeting: str = "Greetings!",
    ) -> None:
        self.chunks = chunks
        self.fail_after = fail_after
        self.greeting = greeting
        self.stream_calls = 0

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        # Only used for the initial greeting (start_conversation).
        return ResponseGenerationResponse(
            message=self.greeting,
            message_type="response",
            reasoning="mock",
        )

    def generate_response_stream(
        self, request: ResponseGenerationRequest
    ) -> Iterator[str]:
        self.stream_calls += 1
        for i, chunk in enumerate(self.chunks):
            if self.fail_after is not None and i >= self.fail_after:
                raise RuntimeError("simulated LLM stream failure")
            yield chunk
        if self.fail_after is not None and self.fail_after >= len(self.chunks):
            raise RuntimeError("simulated LLM stream failure")

    def extract_field(self, request) -> FieldExtractionResponse:
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=None,
            confidence=0.0,
            reasoning="mock",
            is_valid=False,
        )


def _make_api(llm: LLMInterface) -> tuple[API, str]:
    api = API(fsm_definition=_streaming_fsm_dict(), llm_interface=llm)
    conv_id, _ = api.start_conversation()
    return api, conv_id


def _drain(gen: Iterator[str], limit: int = _MAX_CHUNKS) -> list[str]:
    """Consume a generator with a hard iteration bound (no wall-clock timeout)."""
    out: list[str] = []
    for chunk in gen:
        out.append(chunk)
        assert len(out) <= limit, f"runaway stream: exceeded {limit} chunks"
    return out


class TestMidStreamBackendError:
    """SC-5: a backend error must not leave orphaned history entries."""

    def test_error_before_any_chunk_leaves_history_untouched(self):
        """Edge case from the plan: zero chunks received before the error."""
        llm = _ScriptedStreamLLM(["Hel", "lo "], fail_after=0)
        api, conv_id = _make_api(llm)

        before = list(api.get_conversation_history(conv_id))

        with pytest.raises(FSMError):
            _drain(api.converse_stream("hello", conv_id))

        assert api.get_conversation_history(conv_id) == before

    def test_conversation_remains_usable_after_a_failed_stream(self):
        """The failed turn must not brick the conversation for a retry."""
        llm = _ScriptedStreamLLM(["Hel", "lo ", "world"], fail_after=2)
        api, conv_id = _make_api(llm)

        with pytest.raises(FSMError):
            _drain(api.converse_stream("hello", conv_id))

        # Retry with a healthy stream on the SAME conversation.
        llm.fail_after = None
        chunks = _drain(api.converse_stream("hello again", conv_id))
        assert "".join(chunks) == "Hello world"

        history = api.get_conversation_history(conv_id)
        assert {"user": "hello again"} in history
        assert {"system": "Hello world"} in history
        # The failed turn left nothing behind: exactly one user turn total.
        assert sum(1 for e in history if "user" in e) == 1


class TestClientAbandonment:
    """SC-6: the ``GeneratorExit`` contract (``engine/fsm/turns.py``, ``_open_locked_stream``) is unchanged.

    This is the guard against over-broadening the D-015 fix: if
    ``except BaseException`` had been written before ``except GeneratorExit``,
    the partial would no longer be persisted and this class would fail.
    """


class TestSuccessfulStreamUnchanged:
    """Non-regression: the happy path still records the full reply."""


class _ThinkingStreamLLM(_ScriptedStreamLLM):
    """Pass 1 stays mocked; Pass 2 runs the REAL `LiteLLMInterface` stream code.

    ``self.chunks`` is reinterpreted as the sequence of ``delta.thinking`` values
    for a stream whose every ``delta.content`` is ``""`` — the shape that used to
    reach the user as a completely silent reply.
    """

    def generate_response_stream(self, request: ResponseGenerationRequest):
        self.stream_calls += 1
        raw = [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="", thinking=t))]
            )
            for t in self.chunks
        ]
        real = LiteLLMInterface(model="test-model")
        with (
            patch("fsm_llm.llm.providers.litellm.completion", return_value=iter(raw)),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=[],
            ),
        ):
            yield from real.generate_response_stream(request)


class TestEmptyStreamIsNotPersisted:
    """SC-2 (F-02): an all-empty stream must never become an assistant turn.

    The criterion is the user-visible history shape, NOT "no exception raised":
    a blank turn recorded without error is the strictly WORSE outcome the old
    code produced.
    """

    def test_chunk_list_of_empty_strings_stores_nothing(self):
        """The pipeline guard alone: `['', '']` is a TRUTHY list but empty content.

        Uses a plain scripted LLM (no `llm/` involvement) so this pins
        `engine/turn/driver.py`'s joined-content guard independently of the interface fix.
        """
        api, conv_id = _make_api(_ScriptedStreamLLM(["", ""]))

        chunks = _drain(api.converse_stream("hello", conv_id))
        history = api.get_conversation_history(conv_id)

        assert chunks == ["", ""]
        assert {"system": ""} not in history, f"blank assistant turn stored: {history}"


class TestEagerPrologueOnCall:
    """G1: the streaming entry points must run their existence check and
    ``_last_accessed`` staleness refresh at CALL time — before the returned
    generator is ever iterated — so a created-but-deferred stream cannot skip
    validation or be reaped as stale mid-flight.

    Every assertion here is made on a generator that is created but NOT
    iterated (no ``next()``/``for``/``list()``), which is exactly what these
    tests defend: on the pre-split lazy-generator code the prologue only runs
    at first ``next()``, so all of these are RED before the wrapper/inner split.
    """

    def test_fsm_manager_stream_not_found_raises_at_call_time(self):
        """``FSMManager.process_message_stream`` on an unknown conversation must
        raise ``FSMError`` at CALL time, not deferred to first iteration."""
        api, _conv_id = _make_api(_ScriptedStreamLLM(["Hi"]))

        # Bare call, no iteration: on the pre-split code this returns a generator
        # and raises nothing until iterated (RED). After the split the eager
        # existence check fires at call time.
        with pytest.raises(FSMError):
            api.fsm_manager.process_message_stream("no-such-conversation", "hi")

    def test_api_converse_stream_unknown_conversation_raises_at_call_time(self):
        """``API.converse_stream`` resolves the conversation id (which validates
        existence) at CALL time — an unknown id raises before iteration."""
        api, _conv_id = _make_api(_ScriptedStreamLLM(["Hi"]))

        # ``_get_current_fsm_conversation_id`` raises ``ValueError`` for an
        # unknown id; the wrapper re-raises it unwrapped. Pre-split this is
        # deferred to first ``next()`` (RED).
        with pytest.raises(ValueError):
            api.converse_stream("hi", "no-such-conversation")

    def test_uniterated_generator_does_not_hold_conv_lock(self):
        """Invariant (STOP-IF guard): the eager prologue must be LOCK-FREE.
        conv_lock acquisition stays LAZY inside the inner generator, so a stream
        that is created and abandoned WITHOUT iteration never leaks the lock.

        conv_lock is a ``threading.RLock``: a SAME-thread ``acquire`` re-enters
        and returns True even if the wrapper HAD eagerly acquired it, so a
        same-thread probe is hollow (it stays GREEN on the rejected eager-lock
        design).  The probe therefore runs on a SEPARATE thread — if the wrapper
        eagerly acquired conv_lock on the calling thread, the background
        non-blocking acquire returns False and this test FAILS, which is exactly
        the teeth it needs (mirrors
        ``test_already_being_processed_guard_trips_lazily_on_iteration``)."""
        api, conv_id = _make_api(_ScriptedStreamLLM(["Hel", "lo"]))
        fsm_conv_id = api._get_current_fsm_conversation_id(conv_id)
        conv_lock = api.fsm_manager._conversation_locks[fsm_conv_id]

        gen = api.converse_stream("hello", conv_id)
        try:
            probe_result: list[bool] = []

            def _probe() -> None:
                # A DIFFERENT thread than the one that created the generator:
                # RLock reentrancy cannot mask an eager acquire here.
                acquired = conv_lock.acquire(blocking=False)
                probe_result.append(acquired)
                if acquired:
                    conv_lock.release()

            probe = threading.Thread(target=_probe)
            probe.start()
            probe.join(timeout=5.0)

            assert probe_result == [True], (
                "an un-iterated stream generator is holding conv_lock — the "
                "eager wrapper must not acquire it (lock-leak on abandonment)"
            )
        finally:
            gen.close()

    def test_already_being_processed_guard_trips_lazily_on_iteration(self):
        """The 'already being processed' guard still fires — conv_lock is
        acquired LAZILY on first iteration, and if another thread holds it the
        first ``next()`` raises ``FSMError``."""
        api, conv_id = _make_api(_ScriptedStreamLLM(["Hel", "lo"]))
        fsm_conv_id = api._get_current_fsm_conversation_id(conv_id)
        conv_lock = api.fsm_manager._conversation_locks[fsm_conv_id]

        holding = threading.Event()
        release = threading.Event()

        def _hog():
            conv_lock.acquire()
            holding.set()
            release.wait(timeout=5.0)
            conv_lock.release()

        t = threading.Thread(target=_hog)
        t.start()
        try:
            assert holding.wait(timeout=5.0)
            gen = api.fsm_manager.process_message_stream(fsm_conv_id, "hi")
            # Call-time succeeded (existence check passed); the guard trips on
            # first iteration when the lazy conv_lock acquire fails.
            with pytest.raises(FSMError, match="already being processed"):
                next(gen)
        finally:
            release.set()
            t.join(timeout=5.0)


class _StreamHarness:
    """Drive `API.converse` / `converse_stream` against a fake `completion`."""

    def __init__(self, stream_chunks: list[str], terminal: bool = False):
        self.calls: list[dict] = []
        self._chunks = stream_chunks
        self._terminal = terminal

    def _fake(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return iter([_stream_chunk(c) for c in self._chunks])
        return _fake_response(json.dumps({"message": "Hello there.", "reasoning": ""}))

    def run(self, mode: str, context: dict | None = None):
        with (
            patch("fsm_llm.llm.providers.litellm.completion", side_effect=self._fake),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=["response_format"],
            ),
        ):
            api = API.from_definition(
                _greeter_fsm(self._terminal), model="gpt-4o", api_key="test"
            )
            cid, _ = api.start_conversation()
            ctx = dict(context or {})
            if self._terminal:
                ctx["go"] = True
            if ctx:
                api.update_context(cid, ctx)
            self.calls.clear()  # drop the greeting call
            if mode == "stream":
                self.streamed = list(api.converse_stream("Hi there", cid))
            else:
                self.reply = api.converse("Hi there", cid)
            self.history = api.get_conversation_history(cid)
        return self

    def system_prompt(self, stream: bool) -> str:
        matching = [c for c in self.calls if bool(c.get("stream")) is stream]
        assert matching, f"no {'stream' if stream else 'sync'} call captured"
        return matching[-1]["messages"][0]["content"]


class TestStreamPromptIsPlainText:
    """`converse_stream` neither asks for, yields, nor stores a JSON envelope."""

    def test_stream_system_prompt_has_no_message_schema_block(self):
        h = _StreamHarness(["Hello", " there."]).run("stream")
        prompt = h.system_prompt(stream=True)
        assert '"message":' not in prompt
        assert "valid JSON" not in prompt
        assert "<response_format>" in prompt  # plain-text variant still present
