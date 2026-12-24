"""The request observer of ``LiteLLMInterface._send`` (plan 21e6f00d, step 4, D-002).

The provider is the patched ``fsm_llm.llm.providers.litellm.completion`` binding; the
observer is a recording double. Nothing here reads a clock or reaches a network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from fsm_llm.aio import run_sync
from fsm_llm.core.definitions import (
    CompletionRequest,
    LLMResponseError,
    ResponseGenerationRequest,
)
from fsm_llm.llm import LiteLLMInterface
from fsm_llm.llm import observer as obs
from tests.test_fsm_llm.event_log_support import _reply

_SRC = Path(__file__).resolve().parents[2] / "src" / "fsm_llm"
_LITELLM = _SRC / "llm" / "providers" / "litellm.py"
_SEND = _SRC / "llm" / "providers" / "send.py"
_SECRETS = {
    "api_key": "sk-SECRET",
    "api_base": "http://secret-host:1",
    "extra_headers": {"Authorization": "Bearer SECRET"},
    "custom_kwarg": "custom",
}


class _Recorder:
    """Records every call; ``raises`` names the hooks that raise."""

    def __init__(self, raises: tuple[str, ...] = ()) -> None:
        self.events: list[tuple[str, Any]] = []
        self.raises = raises

    def _hit(self, name: str, payload: Any) -> None:
        self.events.append((name, payload))
        if name in self.raises:
            raise RuntimeError(f"{name} boom")

    def begin_send(self, call: dict[str, Any], *, call_type: str) -> object:
        self._hit("begin", (call, call_type))
        return ("token", len(self.events))

    def end_send(self, token: object, response: Any) -> None:
        self._hit("end", (token, response))

    def fail_send(self, token: object, error: BaseException) -> None:
        self._hit("fail", (token, error))

    def names(self) -> list[str]:
        return [name for name, _ in self.events]


def _llm(**kwargs: Any) -> LiteLLMInterface:
    return LiteLLMInterface(model="gpt-4o", **{**_SECRETS, **kwargs})


def _generate(llm: LiteLLMInterface) -> Any:
    return llm.generate_response(
        ResponseGenerationRequest(system_prompt="Greet.", user_message="hi")
    )


def _call(llm: LiteLLMInterface, provider: Any, fn: Any = _generate) -> Any:
    with (
        patch("fsm_llm.llm.providers.litellm.completion", side_effect=provider),
        patch("fsm_llm.llm.providers.litellm.get_supported_openai_params") as params,
    ):
        params.return_value = []
        return fn(llm)


def _observed(recorder: Any, llm: LiteLLMInterface, provider: Any, fn: Any = _generate):
    token = obs.install_observer(recorder)
    try:
        return _call(llm, provider, fn)
    finally:
        obs.reset_observer(token)


class TestFailClosedAndNeverBreak:
    def test_a_provider_error_reaches_fail_send_and_propagates_unchanged(self) -> None:
        boom = RuntimeError("provider down")
        for recorder in (_Recorder(), _Recorder(raises=("fail",))):
            llm = _llm()

            def provider(**kw: Any) -> None:
                raise boom

            token = obs.install_observer(recorder)
            try:
                with patch("fsm_llm.llm.providers.litellm.completion", provider):
                    with pytest.raises(RuntimeError) as caught:
                        llm._send({"model": "m"}, call_type="x")
            finally:
                obs.reset_observer(token)
            assert caught.value is boom
            assert recorder.names() == ["begin", "fail"]
            assert recorder.events[1][1] == (("token", 1), boom)
            assert llm.usage().errors == 1 and llm.usage().calls == 1

    def test_complete_sees_tools_and_a_failure_is_the_documented_error(self) -> None:
        recorder, tool = _Recorder(), [{"type": "function", "function": {"name": "t"}}]
        request = CompletionRequest(
            messages=[{"role": "user", "content": "hi"}], tools=tool
        )

        def fn(llm: LiteLLMInterface) -> Any:
            return llm.complete(request)

        _observed(recorder, _llm(), lambda **kw: _reply(), fn)
        call, call_type = recorder.events[0][1]
        assert call["tools"] == tool and call["tool_choice"] == "auto"
        assert call_type == request.call_type

        failing = _Recorder()
        with pytest.raises(LLMResponseError):
            _observed(failing, _llm(), Mock(side_effect=OSError("x")), fn)
        assert failing.names() == ["begin", "fail"]


class TestStreamingAndRetry:
    def test_the_apology_retry_is_its_own_request_pair(self) -> None:
        replies = iter([_reply('{"message": ""}'), _reply("Hello")])
        recorder, llm = _Recorder(), _llm()
        _observed(recorder, llm, lambda **kw: next(replies))
        assert llm.apology_retry_count == 1
        assert recorder.names() == ["begin", "end", "begin", "end"]


class TestNoObserverAndScope:
    def test_none_suppresses_an_installed_observer(self) -> None:
        recorder = _Recorder()
        outer = obs.install_observer(recorder)
        inner = obs.install_observer(None)
        assert run_sync(obs.abegin_send({"model": "m"}, call_type="x")) is None
        obs.reset_observer(inner)
        assert run_sync(obs.abegin_send({"model": "m"}, call_type="x")) is not None
        obs.reset_observer(outer)
