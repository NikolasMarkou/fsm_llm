"""The turn's cut-off record (plan 0068b055, step 12.28, D-025).

A reply the provider cut off at ``max_tokens`` reaches the pipeline as
``truncated=True`` on the response (set by ``llm/providers/litellm.py`` from the provider's
``finish_reason``). The pipeline writes ONE internal key,
``definitions.CONTEXT_KEY_CUT_OFF``, into the conversation context for the turn
that produced it: ``{"reply": True}`` and/or ``{"fields": [names]}``. The key is
removed at the start of every turn, is in no prompt, is not in ``API.get_data``
and is not in a saved session. Streamed replies are never flagged (a stream
carries no finish reason).
"""

from __future__ import annotations

from typing import Any

import pytest
from litellm.types.utils import Choices, Message, ModelResponse

from fsm_llm import API
from fsm_llm.core.definitions import (
    CONTEXT_KEY_CUT_OFF,
    FieldExtractionRequest,
    ResponseGenerationRequest,
)
from fsm_llm.llm import LiteLLMInterface
from fsm_llm.testing import MockLLM2Interface


def _fsm() -> dict[str, Any]:
    """a --(mood, topic extracted)--> b --> c (terminal); a and b speak."""
    return {
        "name": "cut",
        "description": "cut-off record probe",
        "initial_state": "a",
        "persona": "p",
        "states": {
            "a": {
                "id": "a",
                "description": "a",
                "conversation": {
                    "purpose": "ask",
                    "response_instructions": "Reply about the mood.",
                    "field_extractions": [
                        {
                            "field_name": "mood",
                            "field_type": "str",
                            "extraction_instructions": "The user's mood.",
                        },
                        {
                            "field_name": "topic",
                            "field_type": "str",
                            "extraction_instructions": "The topic.",
                        },
                    ],
                },
                "transitions": [
                    {"target_state": "b", "description": "go", "priority": 100}
                ],
            },
            "b": {
                "id": "b",
                "description": "b",
                "conversation": {
                    "purpose": "middle",
                    "response_instructions": "Reply in the middle.",
                },
                "transitions": [
                    {"target_state": "c", "description": "go", "priority": 100}
                ],
            },
            "c": {
                "id": "c",
                "description": "c",
                "conversation": {
                    "purpose": "end",
                    "response_instructions": "Say goodbye.",
                },
            },
        },
    }


def _api(llm: Any, **kw: Any) -> tuple[API, str]:
    api = API.from_definition(_fsm(), llm_interface=llm, **kw)
    conv_id, _ = api.start_conversation()
    return api, conv_id


def _raw(api: API, conv_id: str) -> dict[str, Any]:
    raw = api.fsm_manager.copy_raw_context_data(api.get_sub_conversation_id(conv_id))
    assert raw is not None
    return raw


_DATA = {"mood": "calm", "topic": "rain"}


class TestTurnRecord:
    def test_a_failed_turn_restores_the_previous_record(self):
        llm = MockLLM2Interface(extraction_data=_DATA, cut_reply=True)
        api, cid = _api(llm)
        api.converse("hi", cid)
        before = _raw(api, cid)[CONTEXT_KEY_CUT_OFF]

        def boom(request):
            raise RuntimeError("provider down")

        llm.generate_response = boom  # type: ignore[method-assign]
        with pytest.raises(Exception, match="provider down"):
            api.converse("again", cid)

        assert _raw(api, cid)[CONTEXT_KEY_CUT_OFF] == before


class TestLlmLayerFlagsTheResponse:
    """``llm/providers/litellm.py`` sets ``truncated`` from the provider's ``finish_reason``."""

    @staticmethod
    def _provider(content: str, finish: str | None):
        from unittest.mock import patch

        reply = ModelResponse(
            choices=[Choices(message=Message(content=content), finish_reason=finish)]
        )
        return (
            patch("fsm_llm.llm.providers.litellm.completion", return_value=reply),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=[],
            ),
        )

    def _generate(self, content: str, finish: str | None):
        p1, p2 = self._provider(content, finish)
        with p1, p2:
            return LiteLLMInterface("gpt-4o", max_tokens=1000).generate_response(
                ResponseGenerationRequest(system_prompt="s", user_message="u")
            )

    def _field(self, content: str, finish: str | None):
        p1, p2 = self._provider(content, finish)
        with p1, p2:
            return LiteLLMInterface("gpt-4o", max_tokens=1000).extract_field(
                FieldExtractionRequest(
                    system_prompt="s",
                    user_message="u",
                    field_name="plan",
                    field_type="list",
                )
            )

    def test_the_apology_retry_keeps_the_flag_of_its_own_reply(self):
        """A generic apology (nothing usable, not cut) is retried once; the flag
        comes from the retried reply."""
        from unittest.mock import patch

        first = ModelResponse(
            choices=[
                Choices(
                    message=Message(content='{"message": ""}'), finish_reason="stop"
                )
            ]
        )
        second = ModelResponse(
            choices=[
                Choices(
                    message=Message(content="Hello there, friend"),
                    finish_reason="length",
                )
            ]
        )
        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion", side_effect=[first, second]
            ),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=[],
            ),
        ):
            out = LiteLLMInterface("gpt-4o", max_tokens=1000).generate_response(
                ResponseGenerationRequest(system_prompt="s", user_message="u")
            )
        assert out.message == "Hello there, friend"
        assert out.truncated is True
