"""Usage counters of ``LiteLLMInterface`` (plan 944e2692, step 3, D-004).

Every provider request goes through the one send path (``_send``), which
counts it once on the interface instance, per call kind. The provider is the
``fsm_llm.llm.providers.litellm.completion`` binding, patched; replies are real litellm
``ModelResponse`` objects unless a test needs another usage shape.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from litellm.types.utils import Choices, Message, ModelResponse

import fsm_llm.llm.usage as usage_module
from fsm_llm.core.definitions import (
    CompletionRequest,
    LLMCallCounts,
    LLMResponseError,
    LLMUsage,
    ResponseGenerationRequest,
)
from fsm_llm.llm import LiteLLMInterface

_COUNTER_FIELDS = (
    "calls",
    "errors",
    "usage_missing",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
)


def _reply(content: str, usage: Any = None) -> ModelResponse:
    kwargs: dict[str, Any] = {}
    if usage is not None:
        kwargs["usage"] = usage
    return ModelResponse(
        choices=[Choices(message=Message(content=content), finish_reason="stop")],
        **kwargs,
    )


def _usage(prompt: int, completion: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def _patched(provider: Any):
    """Patch the provider binding and the supported-params lookup."""
    return (
        patch("fsm_llm.llm.providers.litellm.completion", side_effect=provider),
        patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[]
        ),
    )


def _run(llm: LiteLLMInterface, provider: Any, fn: Any) -> Any:
    send, params = _patched(provider)
    with send, params:
        return fn(llm)


def _generate(llm: LiteLLMInterface) -> Any:
    return llm.generate_response(
        ResponseGenerationRequest(system_prompt="Greet.", user_message="hi")
    )


def _complete(llm: LiteLLMInterface, call_type: str = "completion") -> Any:
    return llm.complete(
        CompletionRequest(
            messages=[{"role": "user", "content": "hi"}], call_type=call_type
        )
    )


def _counts(usage: LLMUsage | LLMCallCounts) -> dict[str, int]:
    return {name: getattr(usage, name) for name in _COUNTER_FIELDS}


class TestOneCallOneCount:
    def test_the_apology_retry_is_a_second_counted_call(self):
        llm = LiteLLMInterface(model="gpt-4o")
        replies = iter([_reply('{"message": ""}'), _reply("Hello")])
        _run(llm, lambda **kw: next(replies), _generate)
        assert llm.apology_retry_count == 1
        assert llm.usage().by_kind["generate"].calls == 2


class TestErrorsAndStreams:
    def test_a_raising_call_counts_as_a_call_and_an_error(self):
        llm = LiteLLMInterface(model="gpt-4o")

        def provider(**kwargs: Any) -> Any:
            raise ConnectionError("provider down")

        with pytest.raises(LLMResponseError) as info:
            _run(llm, provider, _complete)
        assert isinstance(info.value.__cause__, ConnectionError)
        usage = llm.usage()
        assert _counts(usage) == {
            "calls": 1,
            "errors": 1,
            "usage_missing": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        assert usage.by_kind["complete"].errors == 1

    def test_a_stream_counts_as_a_call_with_usage_missing(self):
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta.content = "Hi"
        chunk.choices[0].delta.reasoning_content = None
        llm = LiteLLMInterface(model="gpt-4o")
        request = ResponseGenerationRequest(system_prompt="Greet.", user_message="hi")

        class _Stream:
            """A stream wrapper that exposes a ``usage`` attribute: the send
            path must not read it (no stream carries usage before it is
            consumed)."""

            usage = _usage(9, 9)

            def __iter__(self) -> Any:
                return iter([chunk])

        assert _run(
            llm,
            lambda **kw: _Stream(),
            lambda llm: list(llm.generate_response_stream(request)),
        ) == ["Hi"]
        usage = llm.usage()
        assert list(usage.by_kind) == ["stream"]
        assert usage.calls == 1
        assert usage.usage_missing == 1
        assert usage.errors == 0
        assert usage.total_tokens == 0

    def test_a_stream_that_fails_to_start_is_an_error(self):
        llm = LiteLLMInterface(model="gpt-4o")
        request = ResponseGenerationRequest(system_prompt="Greet.", user_message="hi")

        def provider(**kwargs: Any) -> Any:
            raise TimeoutError("slow")

        with pytest.raises(LLMResponseError):
            _run(llm, provider, lambda llm: list(llm.generate_response_stream(request)))
        stream = llm.usage().by_kind["stream"]
        assert (stream.calls, stream.errors, stream.usage_missing) == (1, 1, 0)


class TestUsageShapes:
    def test_a_reply_without_usage_counts_as_usage_missing(self):
        llm = LiteLLMInterface(model="gpt-4o")
        _run(llm, lambda **kw: _reply("ok"), _complete)
        usage = llm.usage()
        assert (usage.calls, usage.usage_missing, usage.total_tokens) == (1, 1, 0)


class TestConcurrency:
    THREADS = 8
    CALLS = 50


class TestUsageMeterLocks:
    """Review area 1, concern 2: removing any meter lock left every test
    green. These force the interleaving the locks exclude, so each fails
    deterministically with its lock removed (no timing luck): the paused
    thread waits on an event the other thread can only set when it is not
    excluded. With the lock in place the pause times out and the result is
    exact; the wait bounds the cost of the passing run."""

    PAUSE = 0.5


class TestMeterResetClearsInsideTheLock:
    """Pass 8 warning 6: moving ``self._counts = {}`` out of the locked block
    of ``snapshot`` (mutant M5) survived every test. Here a bump is run
    right after the snapshot releases its lock: with the clear inside the
    lock the bump lands in the fresh counts; with the clear outside, it lands
    in the harvested dict and is then thrown away. Passes on the parent; it
    exists to kill M5 deterministically (no timing)."""

    def test_a_count_made_as_the_reset_releases_its_lock_is_kept(self):
        meter = usage_module._UsageMeter()
        meter._bump("complete", calls=3)
        real = meter._lock
        armed = [True]

        class _BumpOnRelease:
            def __enter__(self) -> None:
                real.acquire()

            def __exit__(self, *exc: object) -> None:
                real.release()
                if armed[0]:
                    armed[0] = False
                    meter._bump("complete", calls=1)

        meter._lock = _BumpOnRelease()
        harvested = meter.snapshot(reset=True)
        remaining = meter.snapshot()
        assert harvested.calls == 3
        assert harvested.calls + remaining.calls == 4
