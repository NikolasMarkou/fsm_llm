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
from fsm_llm.constants import EXTRACTION_ENVELOPE_KEYS, FIELD_PROMPT_CONTEXT_LABEL
from fsm_llm.core.definitions import (
    ClassificationSchema,
    CompletionResponse,
    FieldExtractionRequest,
    TypedFieldType,
)
from fsm_llm.engine.classification import Classifier
from fsm_llm.engine.kinds.conversation.executor import ConversationPass1
from fsm_llm.llm import LiteLLMInterface
from fsm_llm.testing import MockLLM2Interface, PromptGroundedLLM
from tests.test_fsm_llm.support import _color_fsm, _fake_response

_NOTE = "Trip note: the client flies to Lyon on Friday."
_HIDDEN = "UNLISTED-MARKER-4411"


class TestShape:
    def test_entry_is_a_valid_core_config(self):
        field = typed_field_extraction(
            "city",
            "str",
            "Name the destination city.",
            context_keys=["trip_note", "region"],
            required=False,
        )
        config = FieldExtractionConfig.model_validate(field)

        assert (config.field_name, config.field_type) == ("city", "str")
        assert config.required is False
        assert config.context_keys == ["trip_note", "region"]

    def test_instruction_text(self):
        field = typed_field_extraction(
            "city", "str", "Name the city.", context_keys=["trip_note", "region"]
        )

        assert field["extraction_instructions"] == (
            "Extract the 'city' field (str) from the task and the 'trip_note', "
            "'region' values in the 'Already extracted:' context. Name the city."
        )
        assert FIELD_PROMPT_CONTEXT_LABEL in field["extraction_instructions"]

    def test_required_defaults_to_true(self):
        field = typed_field_extraction("city", "str", "x", context_keys=["note"])
        assert field["required"] is True

    def test_context_keys_order_kept_duplicates_dropped(self):
        field = typed_field_extraction(
            "city", "str", "x", context_keys=("b", "a", "b", "c", "a")
        )
        assert field["context_keys"] == ["b", "a", "c"]

    def test_supported_types(self, subtests):
        for field_type in list(get_args(TypedFieldType)):
            with subtests.test(field_type=field_type):
                field = typed_field_extraction(
                    "item", field_type, "x", context_keys=["n"]
                )
                assert (
                    FieldExtractionConfig.model_validate(field).field_type == field_type
                )

    def test_typed_field_type_is_the_agent_set(self):
        assert set(get_args(TypedFieldType)) == {"str", "float", "list", "bool", "any"}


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

    def test_envelope_keys_are_the_reply_envelope_names(self):
        assert EXTRACTION_ENVELOPE_KEYS == {
            "reasoning",
            "confidence",
            "value",
            "field_name",
            "extracted_data",
        }

    @pytest.mark.parametrize("keys", [(), []])
    def test_empty_context_keys_rejected(self, keys):
        with pytest.raises(ValueError, match="at least one context key"):
            typed_field_extraction("city", "str", "x", context_keys=keys)

    def test_non_collection_context_keys_rejected(self, subtests):
        for keys in ["task", b"task", None, ["task", 1]]:
            with subtests.test(keys=keys):
                # A bare str was taken as its characters ('t', 'a', 's', 'k'), and
                # None raised TypeError instead of the documented ValueError.
                with pytest.raises(ValueError, match="context_keys"):
                    typed_field_extraction("city", "str", "x", context_keys=keys)

    @pytest.mark.parametrize("key", ["_secret", "system_x", "internal_y", "__z"])
    def test_internal_context_key_rejected(self, key):
        with pytest.raises(ValueError, match="not allowed"):
            typed_field_extraction("city", "str", "x", context_keys=["note", key])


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
                "purpose": "Move on",
                "response_instructions": "",
                "transitions": [
                    {"target_state": "collect", "description": "Go", "priority": 100}
                ],
            },
            "collect": {
                "id": "collect",
                "description": "Collect the city",
                "purpose": "Get the city",
                "extraction_instructions": "",
                "field_extractions": [field],
                "response_instructions": "",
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
                "purpose": "Report",
                "response_instructions": "Report the city",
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

    def test_listed_key_reaches_the_prompt_unlisted_does_not(self):
        llm, data = self._run(["trip_note"])

        (request,) = llm.calls("extract_field")
        assert set(request.context) == {"trip_note"}
        assert _NOTE in request.system_prompt
        assert _HIDDEN not in request.system_prompt
        assert data["city"] == "Lyon"

    def test_no_bulk_call_for_a_typed_only_state(self):
        llm, _ = self._run(["trip_note"])
        assert llm.calls("extract_bulk_data") == []

    def test_unlisted_evidence_is_not_grounded(self):
        # Only `unlisted` is shown; the evidence sits in `trip_note`.
        llm, data = self._run(["unlisted"])

        assert all(_NOTE not in r.system_prompt for r in llm.calls("extract_field"))
        assert data.get("city") is None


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

    def test_dict_value_is_not_stored_and_transition_does_not_fire(self):
        data, state = self._converse(
            '{"field_name": "favorite_color", "value": {"blue": "blue"}, '
            '"confidence": 0.9}'
        )
        assert "favorite_color" not in data
        assert state == "profile"

    def test_list_value_is_not_stored_for_str_field(self):
        data, state = self._converse(
            '{"field_name": "favorite_color", "value": ["blue"], "confidence": 0.9}'
        )
        assert "favorite_color" not in data
        assert state == "profile"

    def test_plain_string_value_is_stored_and_transition_fires(self):
        """Vacuity guard: the rejection is a filter, not a dead extractor."""
        data, state = self._converse(
            '{"field_name": "favorite_color", "value": "blue", "confidence": 0.9}'
        )
        assert data.get("favorite_color") == "blue"
        assert state == "done"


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

        from fsm_llm.core.definitions import FieldExtractionRequest
        from fsm_llm.llm import LiteLLMInterface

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

    @pytest.mark.parametrize("text", _TRUE)
    def test_true_words_coerce_to_true(self, text):
        out = self._validate(text)
        assert out.is_valid is True
        assert out.value is True

    @pytest.mark.parametrize("text", _FALSE)
    def test_false_words_coerce_to_false(self, text):
        out = self._validate(text)
        assert out.is_valid is True
        assert out.value is False

    @pytest.mark.parametrize("text", _UNKNOWN)
    def test_unknown_words_are_invalid_not_false(self, text):
        out = self._validate(text)
        assert out.is_valid is False
        assert "bool" in (out.validation_error or "")

    def test_non_string_branches_unchanged(self):
        assert self._validate(True).value is True
        assert self._validate(False).value is False
        assert self._validate(1).value is True
        assert self._validate(0).value is False
        assert self._validate({"a": 1}).is_valid is False
        assert self._validate([True]).is_valid is False

    @pytest.mark.parametrize("text", _TRUE)
    def test_llm_rung_agrees_on_true(self, text):
        if not text.strip():
            pytest.skip("empty")
        out = self._rung(text)
        assert out.is_valid is True and out.value is True

    @pytest.mark.parametrize("text", _FALSE)
    def test_llm_rung_agrees_on_false(self, text):
        out = self._rung(text)
        assert out.is_valid is True and out.value is False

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
    end = {"description": "end", "purpose": "end", "response_instructions": "Bye."}
    return {
        "name": "LogProbe",
        "description": "log redaction",
        "initial_state": "a",
        "states": {
            "a": {
                "id": "a",
                "description": "a",
                "purpose": "collect",
                "response_instructions": "Reply.",
                "field_extractions": fields,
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

    def test_an_unreadable_field_reply_is_not_quoted(self):
        request = FieldExtractionRequest(
            system_prompt="s", user_message="m", field_name="api_token"
        )
        llm = LiteLLMInterface(model="ollama_chat/never-called")

        with _library_log() as lines:
            llm._parse_field_extraction_response(
                _fake_response("{'value': 'tok-LEAK-preview'}"), request
            )

        log = "".join(lines)
        assert "Failed to parse field extraction response" in log
        assert "tok-LEAK-preview" not in log

    def test_a_non_text_reply_is_not_quoted(self):
        llm = LiteLLMInterface(model="ollama_chat/never-called")

        with _library_log() as lines:
            llm._parse_response_generation_response(
                _fake_response({"api_token": "tok-LEAK-reply"}), structured=False
            )

        log = "".join(lines)
        assert "non-text content" in log
        assert "tok-LEAK-reply" not in log

    def test_unreadable_classifier_output_is_not_quoted(self):
        schema = ClassificationSchema(
            intents=[
                {"name": "buy", "description": "buy"},
                {"name": "browse", "description": "browse"},
            ],
            fallback_intent="browse",
        )
        classifier = Classifier(schema, llm_interface=_Reasoner())

        with _library_log() as lines:
            classifier._parse_single(
                {"intent": "tok-LEAK-intent", "confidence": "tok-LEAK-conf"}
            )
            classifier._parse_multi(
                {"intents": ["tok-LEAK-item", {"intent": "tok-LEAK-name"}]}
            )

        log = "".join(lines)
        assert "unknown intent" in log
        assert "non-dict item" in log
        assert "Invalid confidence value" in log
        assert "tok-LEAK" not in log

    def test_a_prose_classifier_reply_is_not_quoted_at_any_catch_site(self):
        # Plan e2f26d0e review-iter-1 concern 1: the parse error held the first
        # 200 characters of the reply and both catch sites logged it.
        class Prose(MockLLM2Interface):
            def complete(self, request):
                return CompletionResponse(
                    kind="final", text="Their password is hunter9-CLS so buy"
                )

        intent = {
            "field_name": "user_intent",
            "intents": [
                {"name": "buy", "description": "buy"},
                {"name": "browse", "description": "browse"},
            ],
            "fallback_intent": "browse",
        }
        fsm = _log_fsm([], targets=("b", "c"))
        fsm["states"]["a"]["classification_extractions"] = [intent]

        # soft-failing extraction entry, then the tie-break of two transitions
        api = API.from_definition(fsm, llm_interface=Prose())
        with _library_log() as lines:
            conversation_id, _ = api.start_conversation()
            api.converse("here you go", conversation_id)
            meta = api.fsm_manager.instances[conversation_id].context.metadata
        log = "".join(lines)
        assert "hunter9-CLS" not in log
        assert "hunter9-CLS" not in json.dumps(meta, default=str)
        assert "Failed to parse LLM JSON" in log

        # a required entry carries the same message in the raised error
        intent_required = {**intent}
        fsm["states"]["a"]["classification_extractions"] = [
            {**intent_required, "required": True}
        ]
        api = API.from_definition(fsm, llm_interface=Prose())
        with _library_log() as lines:
            conversation_id, _ = api.start_conversation()
            with contextlib.suppress(Exception):
                api.converse("here you go", conversation_id)
        assert "hunter9-CLS" not in "".join(lines)

    def test_classifier_reasoning_is_not_logged(self):
        log, _ = _turn(_Reasoner(), _log_fsm([], targets=("b", "c")))

        assert "Classification result: intent=c" in log
        assert "tok-LEAK-reasoning" not in log
