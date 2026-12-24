"""A reply cut by ``max_tokens`` is detected.

The provider's ``finish_reason`` is read once: it lands on
``CompletionResponse``, a WARNING names the cut, the structured parse paths
name it in their errors, and an unreadable half JSON envelope is never
shipped as the reply (a readable but partial ``message`` is, flagged cut). A cut PROSE reply and every ``stop`` reply behave as before. Provider
replies are real litellm ``ModelResponse`` objects; the provider is
``fsm_llm.llm.providers.litellm.completion``, patched.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from litellm.types.utils import Choices, Message, ModelResponse

from fsm_llm.core.definitions import (
    BulkExtractionRequest,
    CompletionResponse,
    FieldExtractionRequest,
    LLMResponseError,
    ResponseGenerationRequest,
)
from fsm_llm.llm import LiteLLMInterface, cut_off_note
from fsm_llm.logging import logger

_APOLOGY = "I'm sorry, I couldn't generate a proper response. Please try again."


def _reply(content: str | None, finish: str | None) -> ModelResponse:
    return ModelResponse(
        choices=[Choices(message=Message(content=content), finish_reason=finish)]
    )


class _Provider:
    """Patch the one provider binding; return the replies in order."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def _completion(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.replies[min(len(self.calls), len(self.replies)) - 1]

    def __enter__(self) -> _Provider:
        self._patches = [
            patch(
                "fsm_llm.llm.providers.litellm.completion", side_effect=self._completion
            ),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=[],
            ),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc: object) -> None:
        for p in reversed(self._patches):
            p.stop()


def _logged(run: Any) -> tuple[Any, list[str]]:
    """Run ``run()`` with the library logger on; return (result, WARNING texts)."""
    records: list[str] = []
    sink = logger.add(lambda m: records.append(m.record["message"]), level="WARNING")
    logger.enable("fsm_llm")
    try:
        result = run()
    finally:
        logger.disable("fsm_llm")
        logger.remove(sink)
    return result, records


def _generate(content: str, finish: str | None, **kw: Any) -> tuple[str, int]:
    llm = LiteLLMInterface("gpt-4o", max_tokens=1000, **kw)
    with _Provider(_reply(content, finish)) as provider:
        out = llm.generate_response(
            ResponseGenerationRequest(system_prompt="s", user_message="u")
        )
    return out.message, len(provider.calls)


def _bulk(content: str, finish: str | None) -> Any:
    llm = LiteLLMInterface("gpt-4o", max_tokens=1000)
    with _Provider(_reply(content, finish)):
        return llm.extract_bulk_data(
            BulkExtractionRequest(system_prompt="s", user_message="u")
        )


def _field(content: str, finish: str | None, field_type: str = "list") -> Any:
    llm = LiteLLMInterface("gpt-4o", max_tokens=1000)
    with _Provider(_reply(content, finish)):
        return llm.extract_field(
            FieldExtractionRequest(
                system_prompt="s",
                user_message="u",
                field_name="plan",
                field_type=field_type,
            )
        )


class TestFinishReasonLandsOnCompletionResponse:
    def test_no_reason_is_none(self):
        assert CompletionResponse(kind="final", text="x").finish_reason is None
        assert not CompletionResponse(kind="final", text="x").truncated


class TestStructuredParseNamesTheCut:
    def test_a_cut_reply_is_named_and_warned_about_once(self):
        out, records = _logged(lambda: _field('[{"tool": "x"}, {"to', "length"))
        assert out.is_valid is False
        assert "cut off at max_tokens=1000" in (out.validation_error or "")
        (warning,) = [r for r in records if "cut off" in r]
        assert "gpt-4o" in warning and "max_tokens=1000" in warning
        out, records = _logged(lambda: _field('[{"tool": "x"}, {"to', "stop"))
        assert out.is_valid is False and "cut off" not in (out.validation_error or "")
        assert not [r for r in records if "cut off" in r]

    def test_bulk_extraction_invalid_json_with_stop_keeps_the_old_message(self):
        with pytest.raises(LLMResponseError) as exc:
            _bulk('{"extracted_data": {"name": "Ad', "stop")
        text = str(exc.value)
        assert "cut off" not in text
        assert text.startswith("Bulk data extraction failed")

    def test_note_names_the_limit_or_just_the_setting(self):
        assert "max_tokens=77" in cut_off_note(77)
        assert "max_tokens=" not in cut_off_note(None)


class TestResponseGenerationNeverShipsAHalfEnvelope:
    def test_a_cut_envelope_is_replaced_and_not_retried(self):
        message, calls = _generate('{ "message": "CONSOLIDATED RISK. Reco', "length")
        assert "cut off" in message and "CONSOLIDATED" not in message
        assert message != _APOLOGY
        assert calls == 1  # the one retry is for the generic apology only

    def test_brace_prose_that_was_not_cut_is_shipped(self):
        message, _ = _generate("{name}, welcome! Glad to help.", "stop")
        assert message == "{name}, welcome! Glad to help."
