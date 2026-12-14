from __future__ import annotations

"""Unit tests for the llm package: LiteLLMInterface with mocked litellm."""

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from fsm_llm.core.definitions import (
    FieldExtractionConfig,
    FieldExtractionRequest,
    FieldExtractionResponse,
    LLMResponseError,
    ResponseGenerationRequest,
)
from fsm_llm.engine.api.conversation import API
from fsm_llm.engine.kinds.conversation.executor import ConversationPass1
from fsm_llm.llm import LiteLLMInterface
from tests.test_fsm_llm.support import (
    OLLAMA_MODEL,
    _color_fsm,
    _extract_field,
    _fake_response,
)


class TestLiteLLMInterfaceInit:
    """Test LiteLLMInterface initialization and validation."""

    def test_requires_non_empty_model(self):
        with pytest.raises(ValueError, match="non-empty"):
            LiteLLMInterface(model="")

    def test_requires_non_empty_model_whitespace(self):
        with pytest.raises(ValueError, match="non-empty"):
            LiteLLMInterface(model="   ")

    def test_rejects_invalid_temperature(self):
        with pytest.raises(ValueError, match="temperature"):
            LiteLLMInterface(model="test", temperature=3.0)

    def test_rejects_negative_temperature(self):
        with pytest.raises(ValueError, match="temperature"):
            LiteLLMInterface(model="test", temperature=-0.1)

    def test_rejects_zero_max_tokens(self):
        with pytest.raises(ValueError, match="max_tokens"):
            LiteLLMInterface(model="test", max_tokens=0)

    def test_api_key_stored_in_kwargs(self):
        llm = LiteLLMInterface(model="test-model", api_key="test-key-123")
        assert llm.kwargs.get("api_key") == "test-key-123"


def _mock_llm_response(content: str) -> MagicMock:
    """Create a mock litellm response with given content."""
    mock_response = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = content
    mock_choice.message.thinking = None
    mock_response.choices = [mock_choice]
    return mock_response


class TestGenerateResponse:
    """Test response generation via LLM."""

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_generate_response_returns_message(self, mock_params, mock_completion):
        mock_completion.return_value = _mock_llm_response("Hello! How can I help you?")

        llm = LiteLLMInterface(model="test-model")
        request = ResponseGenerationRequest(
            system_prompt="You are a helpful assistant",
            user_message="Hi",
            transition_occurred=False,
        )
        response = llm.generate_response(request)
        assert response.message == "Hello! How can I help you?"

    @patch("fsm_llm.llm.providers.litellm.completion", side_effect=Exception("timeout"))
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_generate_response_raises_on_error(self, mock_params, mock_completion):
        llm = LiteLLMInterface(model="test-model")
        request = ResponseGenerationRequest(
            system_prompt="test",
            user_message="test",
            transition_occurred=False,
        )
        with pytest.raises(LLMResponseError, match="Response generation failed"):
            llm.generate_response(request)


class TestMakeLLMCall:
    """Test the _make_llm_call method."""

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_invalid_response_structure_raises(self, mock_params, mock_completion):
        mock_completion.return_value = MagicMock(choices=[])

        llm = LiteLLMInterface(model="test-model")
        with pytest.raises(LLMResponseError, match="Invalid response"):
            llm._make_llm_call([{"role": "user", "content": "hi"}], "test")

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_none_response_raises(self, mock_params, mock_completion):
        mock_completion.return_value = None

        llm = LiteLLMInterface(model="test-model")
        with pytest.raises(LLMResponseError):
            llm._make_llm_call([{"role": "user", "content": "hi"}], "test")

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch(
        "fsm_llm.llm.providers.litellm.get_supported_openai_params",
        return_value=["response_format"],
    )
    def test_json_object_for_non_ollama_extraction(self, mock_params, mock_completion):
        """Non-Ollama models use json_object format for extraction."""
        mock_completion.return_value = _mock_llm_response("{}")

        llm = LiteLLMInterface(model="test-model")
        llm._make_llm_call([{"role": "user", "content": "hi"}], "data_extraction")

        call_kwargs = mock_completion.call_args.kwargs
        assert call_kwargs.get("response_format") == {"type": "json_object"}

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch(
        "fsm_llm.llm.providers.litellm.get_supported_openai_params",
        return_value=["response_format"],
    )
    def test_no_json_mode_for_response_generation(self, mock_params, mock_completion):
        mock_completion.return_value = _mock_llm_response("Hello!")

        llm = LiteLLMInterface(model="test-model")
        llm._make_llm_call([{"role": "user", "content": "hi"}], "response_generation")

        call_kwargs = mock_completion.call_args.kwargs
        assert "response_format" not in call_kwargs


# ==================================================================
# D-022 / D-003: llm.py's hasattr() structural-presence checks (choices,
# message) converted to getattr(obj, x, None)-style checks; one (the
# choice.message.content check) deliberately left as hasattr() -- see the
# D-022 comment at the call site in llm.py for why.
# ==================================================================


class TestStructuralPresenceChecks:
    """Proves the getattr-based conversion is behaviorally identical to the
    old hasattr() checks for a GENUINELY MISSING attribute (not just a
    None-valued one), and that the ONE call site deliberately left as
    hasattr() is load-bearing, with an encoded regression for exactly the
    case a naive conversion would have broken.
    """

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_response_missing_choices_attribute_entirely_raises(
        self, mock_params, mock_completion
    ):
        """A DIFFERENT shape than `test_invalid_response_structure_raises`
        above (which uses `MagicMock(choices=[])` -- attribute PRESENT,
        value empty): here `choices` does not exist on the response object
        AT ALL, the exact case the plan's own D-003 falsification signal
        asks for."""
        mock_completion.return_value = SimpleNamespace()  # no `.choices` at all

        llm = LiteLLMInterface(model="test-model")
        with pytest.raises(LLMResponseError, match="Invalid response"):
            llm._make_llm_call([{"role": "user", "content": "hi"}], "test")

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_choice_missing_message_attribute_entirely_raises(
        self, mock_params, mock_completion
    ):
        mock_completion.return_value = SimpleNamespace(choices=[SimpleNamespace()])

        llm = LiteLLMInterface(model="test-model")
        with pytest.raises(LLMResponseError, match="missing message content"):
            llm._make_llm_call([{"role": "user", "content": "hi"}], "test")

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_message_missing_content_attribute_entirely_raises(
        self, mock_params, mock_completion
    ):
        """The ONE hasattr() call deliberately left unconverted (D-022):
        confirm it still correctly detects a GENUINELY missing `content`
        attribute -- a different case than the next test's None-valued one."""
        mock_completion.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace())]
        )

        llm = LiteLLMInterface(model="test-model")
        with pytest.raises(LLMResponseError, match="missing message content"):
            llm._make_llm_call([{"role": "user", "content": "hi"}], "test")

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_message_content_present_but_none_does_not_raise_missing_content(
        self, mock_params, mock_completion
    ):
        """D-022's own falsification evidence, encoded as a permanent
        regression test. `content` PRESENT with value `None` (e.g. an
        Ollama reasoning-only reply, H3) must reach the empty-content path
        below, NOT the "missing message content" raise this check guards.

        A naive `getattr(message, "content", None) is not None` conversion
        of THIS ONE check cannot distinguish "attribute absent" from
        "attribute present, value None" (both collapse to the same `None`)
        and WOULD raise "missing message content" here -- confirmed
        empirically during EXECUTE by temporarily forcing that exact
        conversion and watching this test (and the pre-existing real-litellm
        ``test_make_llm_call_recovers_from_none_content``) go RED. This test
        must stay GREEN against the real (deliberately-unconverted)
        implementation.
        """
        mock_completion.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=None))]
        )

        llm = LiteLLMInterface(model="test-model")
        # No reasoning trace to recover from either (no reasoning_content/
        # thinking/thinking_blocks attrs) -> falls all the way through to
        # the SEPARATE "LLM returned empty content" raise, never "missing
        # message content". The two errors mean different things
        # (structurally absent vs. genuinely empty) and this distinction is
        # exactly what the unconverted hasattr() check preserves.
        with pytest.raises(LLMResponseError, match="empty content"):
            llm._make_llm_call([{"role": "user", "content": "hi"}], "test")


class TestOllamaLLMCallParams:
    """Test Ollama-specific parameter handling in _make_llm_call."""

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch(
        "fsm_llm.llm.providers.litellm.get_supported_openai_params",
        return_value=["response_format"],
    )
    def test_ollama_uses_json_schema_for_extraction(self, mock_params, mock_completion):
        """Ollama models use json_schema format (not json_object) for extraction."""
        mock_completion.return_value = _mock_llm_response(
            '{"extracted_data": {}, "confidence": 0.9}'
        )

        llm = LiteLLMInterface(model="ollama_chat/qwen3.5:4b")
        llm._make_llm_call([{"role": "user", "content": "hi"}], "data_extraction")

        call_kwargs = mock_completion.call_args.kwargs
        rf = call_kwargs.get("response_format")
        assert rf is not None
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["name"] == "data_extraction"

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch(
        "fsm_llm.llm.providers.litellm.get_supported_openai_params",
        return_value=["response_format"],
    )
    def test_ollama_sets_reasoning_effort_none(self, mock_params, mock_completion):
        """Ollama models set reasoning_effort=none to disable thinking."""
        mock_completion.return_value = _mock_llm_response(
            '{"extracted_data": {}, "confidence": 0.9}'
        )

        llm = LiteLLMInterface(model="ollama_chat/qwen3.5:4b")
        llm._make_llm_call([{"role": "user", "content": "hi"}], "data_extraction")

        call_kwargs = mock_completion.call_args.kwargs
        assert call_kwargs.get("reasoning_effort") == "none"

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch(
        "fsm_llm.llm.providers.litellm.get_supported_openai_params",
        return_value=["response_format"],
    )
    def test_ollama_forces_temperature_zero_for_structured(
        self, mock_params, mock_completion
    ):
        """Ollama structured calls force temperature=0."""
        mock_completion.return_value = _mock_llm_response(
            '{"extracted_data": {}, "confidence": 0.9}'
        )

        llm = LiteLLMInterface(model="ollama_chat/qwen3.5:4b", temperature=0.7)
        llm._make_llm_call([{"role": "user", "content": "hi"}], "data_extraction")

        call_kwargs = mock_completion.call_args.kwargs
        assert call_kwargs["temperature"] == 0

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_ollama_preserves_temperature_for_response_generation(
        self, mock_params, mock_completion
    ):
        """Ollama response_generation preserves user temperature."""
        mock_completion.return_value = _mock_llm_response("Hello!")

        llm = LiteLLMInterface(model="ollama_chat/qwen3.5:4b", temperature=0.7)
        llm._make_llm_call([{"role": "user", "content": "hi"}], "response_generation")

        call_kwargs = mock_completion.call_args.kwargs
        assert call_kwargs["temperature"] == 0.7


class TestRetryWiring:
    """Opt-in `retries` wiring, tested against a REAL local HTTP provider.

    These tests deliberately do NOT patch `fsm_llm.llm.providers.litellm.completion` (that would
    replace the very retry machinery under test) AND deliberately do NOT use a
    `litellm.CustomLLM` provider either. An earlier version of this class used
    `CustomLLM`, and that choice is precisely what hid a defect: the `CustomLLM`
    path BYPASSES the provider SDK's own retry layer, so it is the one
    configuration in which the difference between `max_retries` (SDK layer, one
    layer, correct error classification) and `num_retries` (litellm's tenacity
    layer, stacked ON TOP of the SDK layer, retries everything) is invisible.

    Driving a real `http.server` on loopback exercises the full stack, including
    the SDK retry layer, which is where users actually live. The
    `test_retries_does_not_retry_bad_request` case below is the one that catches
    the original defect.
    """

    @staticmethod
    def _make_request(prompt: str = "You are a helpful assistant"):
        return ResponseGenerationRequest(
            system_prompt=prompt,
            user_message="Hi",
            transition_occurred=False,
        )

    @pytest.fixture
    def http_provider(self):
        """A loopback HTTP server that returns a fixed status and counts requests.

        Yields a mutable dict: set `code` to choose the status returned, read
        `n` for the number of HTTP requests the provider actually received, and
        pass `api_base` to `LiteLLMInterface`.
        """
        import http.server
        import json
        import threading

        state = {"n": 0, "code": 429}

        class Handler(http.server.BaseHTTPRequestHandler):
            # Deliberately HTTP/1.0 (the default): keep-alive against a
            # single-threaded server lets the SDK's connection pool hold a
            # socket open and deadlock the suite.
            def do_POST(self):
                state["n"] += 1
                # Read the request before answering: a socket closed with unread
                # data is reset on Windows, the SDK retries the lost reply and the
                # count of a 401 reads 2 (CI run 49023596884, Windows 3.15).
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                body = json.dumps(
                    {"error": {"message": "simulated failure", "type": "test"}}
                ).encode()
                self.send_response(state["code"])
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass  # keep pytest output clean

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        state["api_base"] = f"http://127.0.0.1:{server.server_address[1]}"
        # Small poll interval: `shutdown()` blocks for up to one interval, and
        # the default 0.5s would dominate this class's teardown time.
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    @staticmethod
    def _interface(state, code, model="openai/gpt-4", **kwargs):
        """Build an interface pointed at the fixture server, resetting its counter."""
        state["code"] = code
        state["n"] = 0
        return LiteLLMInterface(
            model=model,
            api_key="sk-test",
            api_base=state["api_base"],
            timeout=5.0,
            **kwargs,
        )

    def test_retries_two_makes_exactly_three_requests_on_rate_limit(
        self, http_provider
    ):
        """N+1 semantics on a TRANSIENT failure, measured at the HTTP boundary.

        Exactly 3 requests for retries=2 — not the 5 that the stacked
        tenacity layer produced.
        """
        llm = self._interface(http_provider, 429, retries=2)

        with pytest.raises(LLMResponseError):
            llm.generate_response(self._make_request())

        assert http_provider["n"] == 3

    def test_retries_one_lowers_attempts_below_the_sdk_default(self, http_provider):
        """`retries` REPLACES the SDK's default retry count, it does not add to it.

        This is the case that distinguishes "the kwarg is wired" from "the kwarg
        is absent": with the parameter omitted the SDK's own default gives 3
        requests, so a test at retries=2 alone would pass even if the wiring
        were deleted. retries=1 must give 2.
        """
        llm = self._interface(http_provider, 429, retries=1)

        with pytest.raises(LLMResponseError):
            llm.generate_response(self._make_request())

        assert http_provider["n"] == 2

    def test_retries_does_not_retry_bad_request(self, http_provider):
        """A 400 is deterministic — retrying it can never succeed, so it must not be retried.

        THIS IS THE LOAD-BEARING TEST OF THIS CLASS. The superseded
        `num_retries` wiring retried 400s, so a malformed prompt cost 3 round
        trips instead of 1. Any regression to `num_retries` fails here.
        """
        llm = self._interface(http_provider, 400, retries=2)

        with pytest.raises(LLMResponseError):
            llm.generate_response(self._make_request())

        assert http_provider["n"] == 1

    def test_retries_does_not_retry_auth_failure(self, http_provider):
        """A 401 is deterministic too: a wrong API key must fail fast, not 3x."""
        llm = self._interface(http_provider, 401, retries=2)

        with pytest.raises(LLMResponseError):
            llm.generate_response(self._make_request())

        assert http_provider["n"] == 1

    def test_retries_zero_matches_the_pre_change_baseline(self, http_provider):
        """Adversarial control: same server, same failure, only `retries` differs.

        With retries=0 the kwarg is omitted entirely and the provider SDK's own
        default (2 additional attempts) still applies — 3 requests. Retry is not
        "off" by default; the parameter only overrides an existing floor.
        """
        llm = self._interface(http_provider, 429)
        assert llm.retries == 0, "retries must default to 0 (opt-in)"

        with pytest.raises(LLMResponseError):
            llm.generate_response(self._make_request())

        assert http_provider["n"] == 3

    def test_stream_retries_does_not_retry_bad_request(self, http_provider):
        """Pins the SECOND call-param builder, inside `generate_response_stream`.

        `generate_response_stream` does NOT route through `_make_llm_call`; it
        builds its own call params, so a one-site fix is caught here. Same HTTP
        boundary, same deterministic-failure claim.
        """
        llm = self._interface(http_provider, 400, retries=2)

        with pytest.raises(LLMResponseError):
            list(llm.generate_response_stream(self._make_request()))

        assert http_provider["n"] == 1

    def test_stream_retries_one_lowers_attempts_below_the_sdk_default(
        self, http_provider
    ):
        """Stream site: proves the kwarg is actually wired, not merely absent."""
        llm = self._interface(http_provider, 429, retries=1)

        with pytest.raises(LLMResponseError):
            list(llm.generate_response_stream(self._make_request()))

        assert http_provider["n"] == 2

    def test_retries_is_a_documented_no_op_on_ollama(self, http_provider):
        """`retries` is honored by OpenAI-SDK-routed providers ONLY.

        Pinned, not hidden: `ollama_chat/*` makes exactly 1 request no matter
        what `retries` says, because it does not go through the SDK client whose
        `max_retries` this parameter sets. This is the project's own eval
        baseline provider, so the limitation is worth a failing test if it ever
        silently changes. The superseded `num_retries` DID retry here (5 requests
        at retries=4) — but it also retried deterministic 400s, which is why it
        was not kept. See decisions.md D-007.
        """
        llm = self._interface(
            http_provider, 429, model="ollama_chat/qwen3.5:4b", retries=4
        )

        with pytest.raises(LLMResponseError):
            llm.generate_response(self._make_request())

        assert http_provider["n"] == 1

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_retries_zero_omits_the_retry_key_entirely(
        self, mock_params, mock_completion
    ):
        """Default must OMIT the key, not send `max_retries=0`.

        `max_retries=0` would DISABLE the SDK's default retries, which would be
        a silent behavior change for every existing caller. Params-level
        assertion is appropriate here: the claim under test is literally about
        the emitted params.
        """
        mock_completion.return_value = _mock_llm_response("Hello!")

        llm = LiteLLMInterface(model="test-model")
        llm._make_llm_call([{"role": "user", "content": "hi"}], "response_generation")

        assert "max_retries" not in mock_completion.call_args.kwargs
        assert "num_retries" not in mock_completion.call_args.kwargs

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_non_positive_retries_omits_the_retry_key(
        self, mock_params, mock_completion
    ):
        """A negative `retries` takes the `<= 0` branch — no validation ceremony."""
        mock_completion.return_value = _mock_llm_response("Hello!")

        llm = LiteLLMInterface(model="test-model", retries=-1)
        llm._make_llm_call([{"role": "user", "content": "hi"}], "response_generation")

        assert "max_retries" not in mock_completion.call_args.kwargs
        assert "num_retries" not in mock_completion.call_args.kwargs

    @patch("fsm_llm.llm.providers.litellm.completion")
    @patch("fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[])
    def test_positive_retries_emits_max_retries_not_num_retries(
        self, mock_params, mock_completion
    ):
        """Names the key explicitly: `num_retries` is the WRONG one.

        `num_retries` routes to litellm's tenacity layer, which stacks on top of
        the SDK layer (2N+1 requests) and retries deterministic 4xx failures.
        """
        mock_completion.return_value = _mock_llm_response("Hello!")

        llm = LiteLLMInterface(model="test-model", retries=3)
        llm._make_llm_call([{"role": "user", "content": "hi"}], "response_generation")

        assert mock_completion.call_args.kwargs["max_retries"] == 3
        assert "num_retries" not in mock_completion.call_args.kwargs


def _stream_chunk(**delta_fields):
    """One litellm-shaped streaming chunk with the given delta attributes."""
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(**delta_fields))]
    )


class TestStreamEmptyContentGuard:
    """F-02: `generate_response_stream` owes the same tail guards as `_make_llm_call`.

    A stream whose every ``delta.content`` is ``""`` (empty, NOT ``None``) used
    to yield ``['', '']`` — no exception, no log, no fallback — and the pipeline
    then persisted that blank string as an assistant turn.
    """

    @staticmethod
    def _request():
        return ResponseGenerationRequest(
            system_prompt="You are a helpful assistant",
            user_message="hi",
            transition_occurred=False,
        )

    def _stream(self, chunks):
        return patch(
            "fsm_llm.llm.providers.litellm.completion", return_value=iter(chunks)
        ), patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[]
        )

    def test_thinking_field_is_recovered_when_every_delta_content_is_empty(self):
        """The answer lives in `delta.thinking`; it must reach the caller."""
        chunks = [
            _stream_chunk(content="", thinking=""),
            _stream_chunk(content="", thinking='{"message": "Hello there!"}'),
        ]
        completion_patch, params_patch = self._stream(chunks)
        llm = LiteLLMInterface(model="test-model")

        with completion_patch, params_patch:
            out = list(llm.generate_response_stream(self._request()))

        assert "".join(out) == '{"message": "Hello there!"}', (
            f"thinking content not recovered: {out}"
        )

    def test_all_empty_stream_without_thinking_raises(self):
        """No content and nothing to recover is an error, not a silent blank reply."""
        chunks = [_stream_chunk(content=""), _stream_chunk(content="")]
        completion_patch, params_patch = self._stream(chunks)
        llm = LiteLLMInterface(model="test-model")

        with (
            completion_patch,
            params_patch,
            pytest.raises(LLMResponseError, match="empty content"),
        ):
            list(llm.generate_response_stream(self._request()))

    def test_normal_stream_is_unchanged(self):
        """Control: a stream with real content must not gain a fallback chunk."""
        chunks = [
            _stream_chunk(content="Hel", thinking="ignored"),
            _stream_chunk(content="lo"),
        ]
        completion_patch, params_patch = self._stream(chunks)
        llm = LiteLLMInterface(model="test-model")

        with completion_patch, params_patch:
            out = list(llm.generate_response_stream(self._request()))

        assert out == ["Hel", "lo"]


class TestStreamMalformedChunksSkipped:
    """D-022 (iter-3) / review-iter-3.md WARNING 3.

    D-022 converted the streaming loop's ``chunk.choices`` guard from
    ``hasattr(chunk, "choices") and chunk.choices`` to
    ``getattr(chunk, "choices", None)`` (then ``if not choices: continue``),
    and cached ``choices[0]`` into a local instead of re-reading
    ``chunk.choices[0]``. Every pre-existing streaming fixture
    (``_stream_chunk``) always builds a non-empty ``choices`` list, so this
    is the ONE D-022 call site with zero coverage of the branch it actually
    changed. These tests exercise both malformed shapes the conversion is
    claimed to handle identically to the old ``hasattr()`` form: a chunk
    missing ``.choices`` entirely, and one with ``choices=[]``.
    """

    @staticmethod
    def _request():
        return ResponseGenerationRequest(
            system_prompt="You are a helpful assistant",
            user_message="hi",
            transition_occurred=False,
        )

    def _stream(self, chunks):
        return patch(
            "fsm_llm.llm.providers.litellm.completion", return_value=iter(chunks)
        ), patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[]
        )

    def test_chunk_missing_choices_attribute_entirely_is_skipped(self):
        """A chunk object with NO ``.choices`` attribute at all -- e.g. a
        provider's heartbeat/keep-alive frame -- must be skipped, not raise
        an ``AttributeError``, and must not swallow later real content."""
        chunks = [
            SimpleNamespace(),  # no `choices` attribute whatsoever
            _stream_chunk(content="Hello"),
        ]
        completion_patch, params_patch = self._stream(chunks)
        llm = LiteLLMInterface(model="test-model")

        with completion_patch, params_patch:
            out = list(llm.generate_response_stream(self._request()))

        assert out == ["Hello"], f"malformed chunk was not skipped cleanly: {out}"

    def test_chunk_with_empty_choices_list_is_skipped(self):
        """A chunk that DOES carry ``.choices`` but as an empty list --
        distinct from the attribute-missing case above, since ``getattr``
        returns the (falsy) empty list rather than the ``None`` default."""
        chunks = [
            SimpleNamespace(choices=[]),
            _stream_chunk(content="Hello"),
        ]
        completion_patch, params_patch = self._stream(chunks)
        llm = LiteLLMInterface(model="test-model")

        with completion_patch, params_patch:
            out = list(llm.generate_response_stream(self._request()))

        assert out == ["Hello"], f"empty-choices chunk was not skipped cleanly: {out}"

    def test_both_malformed_shapes_interleaved_with_real_content(self):
        """Combined regression: interleaved missing/empty malformed chunks
        among real content chunks must not lose or duplicate any content --
        the shape that would catch a `choices[0]` caching mistake touching
        the wrong index after a skipped chunk."""
        chunks = [
            SimpleNamespace(),
            _stream_chunk(content="Hel"),
            SimpleNamespace(choices=[]),
            _stream_chunk(content="lo"),
        ]
        completion_patch, params_patch = self._stream(chunks)
        llm = LiteLLMInterface(model="test-model")

        with completion_patch, params_patch:
            out = list(llm.generate_response_stream(self._request()))

        assert out == ["Hel", "lo"]


def _real_delta_chunk(content, reasoning_content=None):
    """One streaming chunk wrapping a REAL litellm ``Delta``.

    The load-bearing part is the ``Delta`` object's own field resolution
    (``reasoning_content`` vs the deleted legacy ``thinking``) — the chunk /
    choice wrapper is only read as ``chunk.choices[0].delta`` and may be a
    plain namespace.
    """
    from litellm.types.utils import Delta

    delta = Delta(content=content, reasoning_content=reasoning_content)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class TestStreamReasoningFragmentAccumulation:
    """G3: reasoning streamed as fragments across chunks must be reassembled.

    A provider may stream ``reasoning_content`` incrementally — one fragment per
    chunk, exactly like it streams ``content`` — while ``content`` stays empty in
    every chunk. The empty-content tail guard must recover the answer from the
    reasoning trace ACCUMULATED across all chunks (matching the non-streaming
    path, which sees the full assembled message), not merely the final delta.

    Driven by REAL ``litellm.types.utils.Delta`` objects (per plans/LESSONS.md):
    a hand-stubbed ``.thinking`` object would mask the field-resolution seam and
    the ``last_delta``-only bug both.
    """

    @staticmethod
    def _request():
        return ResponseGenerationRequest(
            system_prompt="You are a helpful assistant",
            user_message="hi",
            transition_occurred=False,
        )

    def _stream(self, chunks):
        return patch(
            "fsm_llm.llm.providers.litellm.completion", return_value=iter(chunks)
        ), patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[]
        )

    def test_stream_recovers_reasoning_split_across_multiple_fragments(self):
        """The JSON answer is split as reasoning fragments; content empty in each.

        Every chunk's ``delta.content`` is empty/None and the JSON object
        ``{"message": "Hi"}`` arrives as ``reasoning_content`` FRAGMENTS across
        three chunks. Pre-fix code inspects only ``last_delta`` (fragment
        ``'"Hi"}'``) and cannot recover the whole object; the accumulation fix
        joins all fragments and recovers the full message.
        """
        chunks = [
            _real_delta_chunk(content="", reasoning_content='{"mess'),
            _real_delta_chunk(content=None, reasoning_content='age": '),
            _real_delta_chunk(content="", reasoning_content='"Hi"}'),
        ]
        completion_patch, params_patch = self._stream(chunks)
        llm = LiteLLMInterface(model="test-model")

        with completion_patch, params_patch:
            out = list(llm.generate_response_stream(self._request()))

        assert "".join(out) == '{"message": "Hi"}', (
            f"accumulated reasoning not recovered from fragments: {out}"
        )

    def test_stream_recovers_a_trace_held_by_one_chunk(self):
        """A trace delivered whole in a single chunk's ``reasoning_content`` (the
        other chunks carry none) is recovered: the accumulation across chunks of
        one fragment is that fragment. There is no separate "final delta only"
        path; ``reasoning_parts`` is the only source the stream tail reads.
        """
        chunks = [
            _real_delta_chunk(content="", reasoning_content=None),
            _real_delta_chunk(content="", reasoning_content='{"message": "Whole"}'),
        ]
        completion_patch, params_patch = self._stream(chunks)
        llm = LiteLLMInterface(model="test-model")

        with completion_patch, params_patch:
            out = list(llm.generate_response_stream(self._request()))

        assert "".join(out) == '{"message": "Whole"}', (
            f"single-lump reasoning not recovered: {out}"
        )


class TestReasoningContentRecovery:
    """Regression for C2 + H3: recover the answer from the reasoning field.

    These tests are driven by REAL ``litellm.types.utils.Message``/``Delta``
    objects — NOT a hand-stubbed ``.thinking`` attribute. That distinction is
    load-bearing: installed litellm renames the raw ``thinking`` field to
    ``reasoning_content`` and DELETES ``thinking`` before building the object
    (``litellm/types/utils.py``). A ``.thinking``-only stub is therefore GREEN
    on the broken pre-fix code — it never probed the gap, which is exactly how
    C2 shipped. See plan D-001/D-002.
    """

    def test_message_reasoning_content_is_recovered(self):
        """SC-1: real Message(content="", reasoning_content=json) → recovered."""
        from litellm.types.utils import Message

        msg = Message(content="", reasoning_content='{"message": "recovered"}')
        # Contract precondition: real litellm Message has no `.thinking` attr,
        # so the pre-fix `hasattr(message, "thinking")` gate returns None here.
        assert not hasattr(msg, "thinking"), (
            "real litellm Message must not expose a `.thinking` attr — if this "
            "fails the negative control no longer documents the C2 gap"
        )

        recovered = LiteLLMInterface._extract_content_from_thinking(msg)
        assert recovered == '{"message": "recovered"}'

    def test_make_llm_call_recovers_from_none_content(self):
        """SC-2: content=None + reasoning_content, driven through _make_llm_call.

        Covers H3 (guard must fire on None, not only "") and C2 (helper must
        read reasoning_content) together at the real seam.
        """
        from litellm.types.utils import Message

        msg = Message(content=None, reasoning_content='{"message": "from-reasoning"}')
        choice = MagicMock()
        choice.message = msg
        response = MagicMock()
        response.choices = [choice]

        with (
            patch("fsm_llm.llm.providers.litellm.completion", return_value=response),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=[],
            ),
        ):
            llm = LiteLLMInterface(model="test-model")
            out = llm._make_llm_call([{"role": "user", "content": "hi"}], "test")

        assert out.choices[0].message.content == '{"message": "from-reasoning"}'

    def test_delta_reasoning_content_is_recovered(self):
        """SC-3: real streaming Delta(reasoning_content=json) → recovered."""
        from litellm.types.utils import Delta

        delta = Delta(reasoning_content='{"message": "x"}')
        assert not hasattr(delta, "thinking")

        recovered = LiteLLMInterface._extract_content_from_thinking(delta)
        assert recovered == '{"message": "x"}'

    def test_thinking_stub_masks_the_bug_negative_control(self):
        """SC (negative control): document WHY a .thinking stub is worthless here.

        A hand-stubbed object that carries `.thinking` is recovered even by the
        BROKEN pre-fix helper — so a `.thinking`-only test can never go RED on
        the C2 bug. A real Message carries `reasoning_content`, not `thinking`;
        that is the difference these regression tests exist to pin.
        """
        from litellm.types.utils import Message

        real = Message(content="", reasoning_content='{"message": "real"}')
        assert not hasattr(real, "thinking")
        assert getattr(real, "reasoning_content", None) == '{"message": "real"}'


def _field_request(field_name: str = "topic") -> FieldExtractionRequest:
    return FieldExtractionRequest(
        system_prompt="extract the field",
        user_message="x",
        field_name=field_name,
    )


class TestFieldExtractionNaNConfidence:
    """G5: a bare ``NaN``/``Infinity`` confidence from ``json.loads`` must be
    coerced to a clamped [0,1] default, never escape as a pydantic
    ValidationError that fails the whole turn.

    ``json.loads`` accepts bare ``NaN``/``Infinity`` tokens (no ``parse_constant``
    override in this codebase), so the raw strings below produce a real
    ``float('nan')``/``float('inf')`` inside the parser — the exact production
    shape, not a hand-stubbed value.
    """

    def test_primary_rung_nan_confidence_yields_valid_response(self):
        # Directly-parseable JSON hits the PRIMARY rung (~llm.py:867-878).
        response = _mock_llm_response('{"value": "x", "confidence": NaN}')
        llm = LiteLLMInterface(model="test-model")

        result = llm._parse_field_extraction_response(response, _field_request())

        assert isinstance(result, FieldExtractionResponse)
        assert result.value == "x"
        assert 0.0 <= result.confidence <= 1.0

    def test_primary_rung_infinity_confidence_yields_valid_response(self):
        response = _mock_llm_response('{"value": "x", "confidence": Infinity}')
        llm = LiteLLMInterface(model="test-model")

        result = llm._parse_field_extraction_response(response, _field_request())

        assert isinstance(result, FieldExtractionResponse)
        assert 0.0 <= result.confidence <= 1.0

    def test_fallback_rung_nan_confidence_yields_valid_response(self):
        # Prose-wrapped JSON skips the primary rung and is recovered by
        # extract_json_from_text on the embedded-JSON fallback (~llm.py:899-914).
        response = _mock_llm_response(
            'Here is the result: {"value": "x", "confidence": NaN} thanks.'
        )
        llm = LiteLLMInterface(model="test-model")

        result = llm._parse_field_extraction_response(response, _field_request())

        assert isinstance(result, FieldExtractionResponse)
        assert result.value == "x"
        assert 0.0 <= result.confidence <= 1.0

    def test_valid_confidence_preserved(self):
        response = _mock_llm_response('{"value": "x", "confidence": 0.7}')
        llm = LiteLLMInterface(model="test-model")

        result = llm._parse_field_extraction_response(response, _field_request())

        assert result.confidence == 0.7

    def test_dict_confidence_still_degrades_via_ladder(self):
        # A ``{...}`` confidence raises TypeError inside float() and must remain
        # caught by the existing ladder — no new exception escapes.
        response = _mock_llm_response('{"value": "x", "confidence": {"bad": 1}}')
        llm = LiteLLMInterface(model="test-model")

        result = llm._parse_field_extraction_response(response, _field_request())

        # Falls through to the unstructured str-coercion rung; must not raise.
        assert isinstance(result, FieldExtractionResponse)


class TestDefaultModel:
    """Plan 0068b055 step 0 (D-014, D-015): the framework default embedder is
    one constant. Plan d454fd62 D-005: there is no default chat model; a
    model-less ``API`` and a model-less ``Classifier`` raise
    ``ModelNotConfiguredError``."""

    def test_default_embedding_model_is_embeddinggemma(self):
        from fsm_llm.llm import DEFAULT_EMBEDDING_MODEL

        assert DEFAULT_EMBEDDING_MODEL == "ollama/embeddinggemma-2:740m"

    def test_model_less_api_and_classifier_raise(self, monkeypatch):
        from fsm_llm import API, ModelNotConfiguredError
        from fsm_llm.constants import ENV_LLM_MODEL
        from fsm_llm.core.definitions import ClassificationSchema, IntentDefinition
        from fsm_llm.engine.classification import Classifier

        monkeypatch.delenv(ENV_LLM_MODEL, raising=False)
        fsm = {
            "name": "m",
            "description": "d",
            "initial_state": "a",
            "states": {
                "a": {
                    "id": "a",
                    "description": "start",
                    "purpose": "p",
                    "transitions": [
                        {"target_state": "b", "description": "go", "priority": 1}
                    ],
                },
                "b": {"id": "b", "description": "end", "purpose": "p"},
            },
        }
        with pytest.raises(ModelNotConfiguredError):
            API.from_definition(fsm)
        schema = ClassificationSchema(
            intents=[
                IntentDefinition(name="a", description="first"),
                IntentDefinition(name="b", description="second"),
            ],
            fallback_intent="a",
        )
        with pytest.raises(ModelNotConfiguredError):
            Classifier(schema)


def _aiter1_field_request(field_type: str = "str") -> FieldExtractionRequest:
    return FieldExtractionRequest(
        system_prompt="extract the field",
        user_message="My favorite color is blue.",
        field_name="favorite_color",
        field_type=field_type,  # type: ignore[arg-type]
    )


class TestFieldExtractionTypedSchemaOnTheWire:
    """`LiteLLMInterface.extract_field` sends the field-typed schema (Ollama)."""

    @staticmethod
    def _run(model: str, field_type: str):
        interface = LiteLLMInterface(model=model, api_key="test")
        with (
            patch("fsm_llm.llm.providers.litellm.completion") as mock_comp,
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=["response_format"],
            ),
        ):
            mock_comp.return_value = _fake_response(
                '{"field_name": "favorite_color", "value": "blue", "confidence": 0.9}'
            )
            interface.extract_field(_aiter1_field_request(field_type))
            return mock_comp.call_args[1]

    def test_ollama_value_type_forbids_object(self, subtests):
        for field_type in ["str", "int", "float", "bool", "list"]:
            with subtests.test(field_type=field_type):
                params = self._run(OLLAMA_MODEL, field_type)
                schema = params["response_format"]["json_schema"]["schema"]
                value_type = schema["properties"]["value"]["type"]
                assert "object" not in value_type

    def test_ollama_dict_field_still_allows_object(self):
        params = self._run(OLLAMA_MODEL, "dict")
        schema = params["response_format"]["json_schema"]["schema"]
        assert "object" in schema["properties"]["value"]["type"]

    def test_ollama_prompt_no_longer_shows_empty_value_schema(self):
        params = self._run(OLLAMA_MODEL, "any")
        prompt = params["messages"][-1]["content"]
        assert '"value": {}' not in prompt
        assert '"value": {"type": [' in prompt

    def test_non_ollama_keeps_json_object_format(self):
        params = self._run("gpt-4o", "str")
        assert params["response_format"] == {"type": "json_object"}


class TestZeroConfidenceValueIsNotAccepted:
    """A self-reported confidence of 0.0 is "could not ground it", not a value."""

    @staticmethod
    def _converse(confidence: str):
        payload = (
            '{"field_name": "favorite_color", "value": "blue", '
            f'"confidence": {confidence}}}'
        )

        def fake(**kwargs):
            if kwargs.get("response_format") is not None:
                return _fake_response(payload)
            return _fake_response(json.dumps({"message": "ok", "reasoning": ""}))

        with (
            patch("fsm_llm.llm.providers.litellm.completion", side_effect=fake),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=["response_format"],
            ),
        ):
            api = API.from_definition(_color_fsm(), model="gpt-4o", api_key="test")
            cid, _ = api.start_conversation()
            api.converse("My favorite color is blue.", cid)
            return api.get_data(cid), api.get_current_state(cid)

    def test_zero_confidence_value_is_left_unset(self):
        data, state = self._converse("0.0")
        assert "favorite_color" not in data
        assert state == "profile"

    def test_low_but_nonzero_confidence_is_still_stored(self):
        data, state = self._converse("0.1")
        assert data.get("favorite_color") == "blue"
        assert state == "done"


_BAD_CONFIDENCES = ['"high"', "null", '{"x": 1}', '"95%"', '"0.9,"']


class TestFieldExtractionUncoercibleConfidence:
    def test_primary_rung_keeps_the_value_at_half_confidence(self, subtests):
        for bad in _BAD_CONFIDENCES:
            with subtests.test(bad=bad):
                out = _extract_field(
                    f'{{"field_name": "name", "value": "Bob", "confidence": {bad}}}'
                )
                assert out.value == "Bob"
                assert out.confidence == 0.5
                assert out.is_valid

    def test_embedded_json_rung_keeps_the_value_at_half_confidence(self, subtests):
        for bad in _BAD_CONFIDENCES:
            with subtests.test(bad=bad):
                # A prose prefix skips the primary rung; the embedded-JSON rung runs.
                out = _extract_field(
                    f'Sure: {{"field_name": "name", "value": "Bob", "confidence": {bad}}} ok'
                )
                assert out.value == "Bob"
                assert out.confidence == 0.5
                assert out.is_valid

    def test_a_thresholded_field_rejects_the_unscored_value(self, subtests):
        for bad in _BAD_CONFIDENCES:
            with subtests.test(bad=bad):
                out = _extract_field(
                    f'{{"field_name": "name", "value": "Bob", "confidence": {bad}}}'
                )
                checked = ConversationPass1._validate_field_extraction(
                    out,
                    FieldExtractionConfig(
                        field_name="name",
                        field_type="str",
                        extraction_instructions="the name",
                        confidence_threshold=0.9,
                    ),
                )
                assert not checked.is_valid

    def test_a_normal_confidence_is_unchanged(self):
        out = _extract_field(
            '{"field_name": "name", "value": "Bob", "confidence": 0.8}'
        )
        assert (out.value, out.confidence) == ("Bob", 0.8)
        out = _extract_field(
            'Sure: {"field_name": "name", "value": "Bob", "confidence": 0.7} ok'
        )
        assert (out.value, out.confidence) == ("Bob", 0.7)


class TestStep9DefaultTemperature:
    def test_api_default_temperature_comes_from_constant(self, monkeypatch):
        from fsm_llm.constants import DEFAULT_TEMPERATURE
        from fsm_llm.engine.api import conversation as api_module

        api = API(fsm_definition=_step9_fsm_dict(), model="gpt-4o-mini")
        assert api.llm_interface.temperature == DEFAULT_TEMPERATURE
        # The API reads the name, not a literal: rebinding it changes the default.
        monkeypatch.setattr(api_module, "DEFAULT_TEMPERATURE", 0.25)
        api = API(fsm_definition=_step9_fsm_dict(), model="gpt-4o-mini")
        assert api.llm_interface.temperature == 0.25

    def test_litellm_interface_default_is_the_constant(self):
        import inspect

        from fsm_llm.constants import DEFAULT_TEMPERATURE
        from fsm_llm.llm import LiteLLMInterface

        param = inspect.signature(LiteLLMInterface.__init__).parameters["temperature"]
        assert param.default is DEFAULT_TEMPERATURE
        assert LiteLLMInterface(model="gpt-4o-mini").temperature == DEFAULT_TEMPERATURE


def _step9_fsm_dict() -> dict[str, Any]:
    return {
        "name": "t",
        "description": "d",
        "initial_state": "start",
        "states": {
            "start": {
                "id": "start",
                "description": "s",
                "purpose": "p",
                "response_instructions": "r",
            }
        },
    }


class TestStep14LLM:
    @staticmethod
    def _completion(content: str) -> MagicMock:
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = content
        return resp

    def test_supported_params_looked_up_once_per_instance(self):
        from fsm_llm.llm import LiteLLMInterface

        llm = LiteLLMInterface(model="gpt-4o-mini")
        msgs = [{"role": "user", "content": "hi"}]
        with patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params",
            return_value=["response_format"],
        ) as spy:
            first = llm._build_call_params(msgs, "response_generation")
            second = llm._build_call_params(msgs, "data_extraction")
        assert spy.call_count == 1
        assert first["model"] == second["model"] == "gpt-4o-mini"

    def test_none_result_is_memoised(self):
        from fsm_llm.llm import LiteLLMInterface

        llm = LiteLLMInterface(model="unknown-model-xyz")
        msgs = [{"role": "user", "content": "hi"}]
        with patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params",
            return_value=None,
        ) as spy:
            llm._build_call_params(msgs, "response_generation")
            llm._build_call_params(msgs, "response_generation")
        assert spy.call_count == 1

    def test_failed_lookup_is_not_memoised(self):
        from fsm_llm.llm import LiteLLMInterface

        llm = LiteLLMInterface(model="gpt-4o-mini")
        msgs = [{"role": "user", "content": "hi"}]
        with patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params",
            side_effect=[RuntimeError("boom"), ["response_format"]],
        ) as spy:
            with pytest.raises(RuntimeError):
                llm._build_call_params(msgs, "response_generation")
            llm._build_call_params(msgs, "response_generation")
            llm._build_call_params(msgs, "response_generation")
        assert spy.call_count == 2

    def test_memo_is_per_instance_and_keyed_by_model(self):
        from fsm_llm.llm import LiteLLMInterface

        a = LiteLLMInterface(model="gpt-4o-mini")
        b = LiteLLMInterface(model="gpt-4o-mini")
        msgs = [{"role": "user", "content": "hi"}]
        with patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[]
        ) as spy:
            a._build_call_params(msgs, "response_generation")
            b._build_call_params(msgs, "response_generation")
            a.model = "gpt-4o"
            a._build_call_params(msgs, "response_generation")
        assert [c.kwargs["model"] for c in spy.call_args_list] == [
            "gpt-4o-mini",
            "gpt-4o-mini",
            "gpt-4o",
        ]

    def test_p1_7_apology_retry_is_counted(self):
        from fsm_llm.core.definitions import ResponseGenerationRequest
        from fsm_llm.llm import LiteLLMInterface

        llm = LiteLLMInterface(model="gpt-4o-mini")
        request = ResponseGenerationRequest(system_prompt="sys", user_message="hi")
        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion",
                side_effect=[
                    self._completion('{"message": ""}'),
                    self._completion('{"message": "hello"}'),
                ],
            ) as comp,
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=[],
            ),
        ):
            result = llm.generate_response(request)
        assert comp.call_count == 2
        assert result.message == "hello"
        assert llm.apology_retry_count == 1

    def test_no_retry_leaves_counter_at_zero(self):
        from fsm_llm.core.definitions import ResponseGenerationRequest
        from fsm_llm.llm import LiteLLMInterface

        llm = LiteLLMInterface(model="gpt-4o-mini")
        request = ResponseGenerationRequest(system_prompt="sys", user_message="hi")
        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion",
                return_value=self._completion('{"message": "hello"}'),
            ),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=[],
            ),
        ):
            assert llm.generate_response(request).message == "hello"
        assert llm.apology_retry_count == 0


class TestUnstructuredNumberRungSharesThePipelineRules:
    """The raw-text rung of field extraction reads numbers like the validator."""

    def _extract(self, text: str, field_type: str):
        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.content = text
        request = FieldExtractionRequest(
            system_prompt="extract",
            user_message="x",
            field_name="n",
            field_type=field_type,
        )
        return LiteLLMInterface(model="test-model")._parse_field_extraction_response(
            response, request
        )

    def test_plain_numbers_are_kept(self, subtests):
        for text, field_type, value in [
            ("7", "int", 7),
            ("2.5", "float", 2.5),
            ("3", "float", 3.0),
        ]:
            with subtests.test(text=text, field_type=field_type, value=value):
                out = self._extract(text, field_type)
                assert out.is_valid and out.value == value

    def test_non_finite_and_non_integral_text_gives_no_value(self, subtests):
        for text, field_type in [
            ("nan", "float"),
            ("inf", "float"),
            ("1e999", "float"),
            ("3.7", "int"),
        ]:
            with subtests.test(text=text, field_type=field_type):
                out = self._extract(text, field_type)
                assert out.value is None and out.is_valid is False
