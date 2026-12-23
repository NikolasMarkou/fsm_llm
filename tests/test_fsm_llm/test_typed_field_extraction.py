"""Core ``typed_field_extraction``: the typed per-field builder moved from agents.

The builder returns a raw ``field_extractions`` entry with a narrowed prompt
context; these tests pin its contract and that the narrowing holds through a
real ``API`` turn. ``TestSecretValuesStayOutOfTheLog`` pins that no library
log line of an extraction or classification carries a secret value.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from typing import ClassVar, get_args
from unittest.mock import patch

import pytest
from loguru import logger

from fsm_llm import API, FieldExtractionConfig, typed_field_extraction
from fsm_llm.constants import EXTRACTION_ENVELOPE_KEYS
from fsm_llm.core.definitions import (
    CompletionResponse,
    FieldExtractionRequest,
    TypedFieldType,
)
from fsm_llm.engine.kinds.conversation.executor import ConversationPass1
from fsm_llm.llm import LiteLLMInterface
from fsm_llm.testing import MockLLM2Interface, PromptGroundedLLM
from tests.test_fsm_llm.support import _color_fsm, _fake_response

_NOTE = "Trip note: the client flies to Lyon on Friday."
_HIDDEN = "UNLISTED-MARKER-4411"


class TestShape:
    def test_supported_types(self, subtests):
        for field_type in list(get_args(TypedFieldType)):
            with subtests.test(field_type=field_type):
                field = typed_field_extraction(
                    "item", field_type, "x", context_keys=["n"]
                )
                assert (
                    FieldExtractionConfig.model_validate(field).field_type == field_type
                )


class TestRefusals:
    def test_other_types_rejected(self, subtests):
        for field_type in ["dict", "int", "string"]:
            with subtests.test(field_type=field_type):
                with pytest.raises(ValueError, match="unsupported"):
                    typed_field_extraction(
                        "item",
                        field_type,  # type: ignore[arg-type]
                        "x",
                        context_keys=["n"],
                    )

    def test_envelope_named_field_rejected(self, subtests):
        for name in sorted(EXTRACTION_ENVELOPE_KEYS):
            with subtests.test(name=name):
                with pytest.raises(ValueError, match="envelope"):
                    typed_field_extraction(name, "str", "x", context_keys=["n"])

    def test_non_collection_context_keys_rejected(self, subtests):
        for keys in ["task", b"task", None, ["task", 1]]:
            with subtests.test(keys=keys):
                # A bare str was taken as its characters ('t', 'a', 's', 'k'), and
                # None raised TypeError instead of the documented ValueError.
                with pytest.raises(ValueError, match="context_keys"):
                    typed_field_extraction("city", "str", "x", context_keys=keys)


def _trip_fsm(field: dict) -> dict:
    """intro (silent, unconditional) -> collect (typed field) -> done."""
    return {
        "name": "trip",
        "description": "Typed field narrowing",
        "initial_state": "intro",
        "states": {
            "intro": {
                "id": "intro",
                "description": "Intro",
                "transitions": [
                    {"target_state": "collect", "description": "Go", "priority": 100}
                ],
            },
            "collect": {
                "id": "collect",
                "description": "Collect the city",
                "conversation": {
                    "purpose": "Get the city",
                    "extraction_instructions": "",
                    "field_extractions": [field],
                    "response_instructions": "",
                },
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "City known",
                        "priority": 100,
                        "conditions": [
                            {
                                "description": "city set",
                                "requires_context_keys": ["city"],
                                "logic": {"!!": [{"var": "city"}]},
                            }
                        ],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "Done",
                "conversation": {
                    "purpose": "Report",
                    "response_instructions": "Report the city",
                },
            },
        },
    }


class TestNarrowingThroughApi:
    def _run(self, context_keys: list[str]) -> tuple[PromptGroundedLLM, dict]:
        llm = PromptGroundedLLM(facts={"city": ("Lyon", "flies to Lyon")})
        field = typed_field_extraction(
            "city", "str", "Name the city.", context_keys=context_keys
        )
        api = API.from_definition(_trip_fsm(field), llm_interface=llm)
        conv_id, _ = api.start_conversation({"trip_note": _NOTE, "unlisted": _HIDDEN})
        api.advance(conv_id)  # intro -> collect
        api.advance(conv_id)  # collect: per-field call
        return llm, api.get_data(conv_id)


class TestDictValueForStrFieldIsRejected:
    """A dict-wrapped answer for a str field is not stored and does not gate."""

    @staticmethod
    def _completion(field_payload: str):
        def fake(**kwargs):
            fmt = kwargs.get("response_format")
            if fmt is not None:
                return _fake_response(field_payload)
            return _fake_response(json.dumps({"message": "ok", "reasoning": ""}))

        return fake

    def _converse(self, field_payload: str):
        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion",
                side_effect=self._completion(field_payload),
            ),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=["response_format"],
            ),
        ):
            api = API.from_definition(_color_fsm(), model="gpt-4o", api_key="test")
            cid, _ = api.start_conversation()
            api.converse("My favorite color is blue.", cid)
            return api.get_data(cid), api.get_current_state(cid)


class TestStrictBoolCoercion:
    """F-LC-01: a bool field accepts a closed yes/no vocabulary, nothing else.

    Drives the real validation seam and the real unstructured rung of `llm/parsing.py`, so the
    two readers are pinned to the same answers.
    """

    _TRUE: ClassVar[list[str]] = [
        "Yes.",
        " true",
        "true\n",
        "Y",
        "'true'",
        '"Yes"',
        "1",
        "TRUE!",
    ]
    _FALSE: ClassVar[list[str]] = ["No!", "'false'", "n", "False", " no ", "0", "NO."]
    _UNKNOWN: ClassVar[list[str]] = [
        "maybe",
        "yeah",
        "sure",
        "affirmative",
        "",
        "  ",
        "nope",
        "2",
        ".",
        "yes please",  # step 24: not widened; the model writes true for it
        "not yet",
    ]

    @staticmethod
    def _validate(value):
        from fsm_llm.core.definitions import (
            FieldExtractionConfig,
            FieldExtractionResponse,
        )

        return ConversationPass1._validate_field_extraction(
            FieldExtractionResponse(
                field_name="agree", value=value, confidence=1.0, is_valid=True
            ),
            FieldExtractionConfig(
                field_name="agree",
                field_type="bool",
                extraction_instructions="did they agree",
                confidence_threshold=0.0,
            ),
        )

    @staticmethod
    def _rung(text):
        from unittest.mock import MagicMock

        response = MagicMock()
        choice = MagicMock()
        choice.message.content = text
        response.choices = [choice]
        request = FieldExtractionRequest(
            system_prompt="extract",
            user_message="x",
            field_name="agree",
            field_type="bool",
        )
        return LiteLLMInterface(model="test-model")._parse_field_extraction_response(
            response, request
        )

    def test_llm_rung_unknown_word_is_invalid(self, subtests):
        for text in ["maybe", "yeah", "sure", "affirmative", "nope"]:
            with subtests.test(text=text):
                out = self._rung(text)
                assert out.is_valid is False
                assert out.value is None


# --------------------------------------------------------------
# Secret values stay out of the DEBUG log
# --------------------------------------------------------------

_KEY_SHAPE = "sk-live-9aF3kQ7zL2mN8pR4tV6wX1yB"
_NESTED_SHAPE = "sk-live-4bT8nW2qK6xD9sH3jF7gC5vM"


@contextlib.contextmanager
def _library_log() -> Iterator[list[str]]:
    lines: list[str] = []
    logger.enable("fsm_llm")
    sink = logger.add(lines.append, level="DEBUG", format="{level} {message}")
    try:
        yield lines
    finally:
        logger.remove(sink)
        logger.disable("fsm_llm")


def _log_fsm(fields: list[dict], *, targets: tuple[str, ...] = ("b",)) -> dict:
    end = {
        "description": "end",
        "conversation": {"purpose": "end", "response_instructions": "Bye."},
    }
    return {
        "name": "LogProbe",
        "description": "log redaction",
        "initial_state": "a",
        "states": {
            "a": {
                "id": "a",
                "description": "a",
                "conversation": {
                    "purpose": "collect",
                    "response_instructions": "Reply.",
                    "field_extractions": fields,
                },
                "transitions": [
                    {"target_state": t, "description": f"go to {t}"} for t in targets
                ],
            },
            **{t: {"id": t, **end} for t in targets},
        },
    }


def _field(name: str, field_type: str = "str", **rules: object) -> dict:
    field = {
        "field_name": name,
        "field_type": field_type,
        "extraction_instructions": f"Extract {name}.",
    }
    if rules:
        field["validation_rules"] = rules
    return field


def _turn(llm: MockLLM2Interface, fsm: dict) -> tuple[str, dict]:
    """The whole DEBUG log of one turn and the context data it left."""
    api = API.from_definition(fsm, llm_interface=llm)
    with _library_log() as lines:
        conversation_id, _ = api.start_conversation()
        api.converse("here you go", conversation_id)
        data = api.get_data(conversation_id)
    return "".join(lines), data


def _field_line(log: str, name: str) -> str:
    """The result line of ``name`` (a retried field repeats it, byte equal)."""
    (line,) = {x for x in log.splitlines() if f"Field '{name}': value=" in x}
    return line


class _Reasoner(MockLLM2Interface):
    """Also classifies: always ``c``, with a secret quoted in the reasoning."""

    def complete(self, request):
        reply = {
            "reasoning": "the user gave tok-LEAK-reasoning",
            "intent": "c",
            "confidence": 0.9,
        }
        return CompletionResponse(kind="final", text=json.dumps(reply))


class TestSecretValuesStayOutOfTheLog:
    def test_secret_values_are_redacted_and_public_values_logged(self):
        values = {
            "api_token": "tok-LEAK-9f31",
            "partition_key": _KEY_SHAPE,
            "signing_key": {"live": _NESTED_SHAPE},
            "profile": {"password": "hunter2-LEAK", "town": "Oslo-PUBLIC"},
            "sort_key": "created_at",
            "city": "Lyon-4411",
        }
        dicts = {"signing_key", "profile"}
        fields = [_field(n, "dict" if n in dicts else "str") for n in values]

        log, data = _turn(MockLLM2Interface(extraction_data=values), _log_fsm(fields))

        for secret in ("tok-LEAK-9f31", _KEY_SHAPE, _NESTED_SHAPE, "hunter2-LEAK"):
            assert secret not in log
        for name in ("api_token", "partition_key", "signing_key"):
            assert "value='<redacted>'" in _field_line(log, name)
        assert "Oslo-PUBLIC" in _field_line(log, "profile")
        assert "value='created_at'" in _field_line(log, "sort_key")
        assert "value='Lyon-4411'" in _field_line(log, "city")
        # The log copy is redacted, the extracted value is not.
        assert data["api_token"] == "tok-LEAK-9f31"
        assert data["profile"]["password"] == "hunter2-LEAK"

    def test_a_rejection_reason_never_quotes_a_secret_value(self):
        values = {
            "api_token": "tok-LEAK-allowed",
            "client_secret": "LEAK-not-a-number",
            "contact": {"password": "hunter3-LEAK"},
            "color": "teal-4411",
        }
        fields = [
            _field("api_token", allowed_values=["x"]),
            _field("client_secret", "int"),
            _field("contact", "dict", allowed_values=["x"]),
            _field("color", allowed_values=["red"]),
        ]

        log, _ = _turn(MockLLM2Interface(extraction_data=values), _log_fsm(fields))

        for secret in ("tok-LEAK-allowed", "LEAK-not-a-number", "hunter3-LEAK"):
            assert secret not in log
        for name in ("api_token", "client_secret", "contact"):
            assert "rejected: <redacted>" in _field_line(log, name)
        assert "rejected: Value 'teal-4411' not in allowed" in _field_line(log, "color")
