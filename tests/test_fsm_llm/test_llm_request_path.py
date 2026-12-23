"""One LLM request path: the classifier sends through ``fsm_llm.llm`` and no
provider request carries an empty user turn (plan 07ad3f8c, step 3)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import fsm_llm.engine.classification as classification_module
from fsm_llm import constants
from fsm_llm.core.definitions import (
    ClassificationError,
    ClassificationPromptConfig,
    ClassificationSchema,
    IntentDefinition,
    ResponseGenerationRequest,
)
from fsm_llm.engine.api.conversation import API
from fsm_llm.engine.classification import Classifier
from fsm_llm.llm import LiteLLMInterface
from tests.state_shapes import raw_state

OLLAMA_MODEL = "ollama_chat/qwen3.5:4b"


def _response(content: str) -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    response.choices[0].message.reasoning_content = None
    return response


def _schema() -> ClassificationSchema:
    return ClassificationSchema(
        intents=[
            IntentDefinition(name="buy", description="User wants to purchase"),
            IntentDefinition(name="browse", description="User is just looking"),
        ],
        fallback_intent="browse",
    )


def _shop_fsm() -> dict:
    """A speaking initial state with a classified intent gating ``shop``."""
    return {
        "name": "Shop",
        "description": "d",
        "initial_state": "triage",
        "persona": "A shop assistant",
        "states": {
            "triage": {
                "id": "triage",
                "description": "Find out what the user wants",
                "conversation": {
                    "purpose": "Learn the intent",
                    "response_instructions": "Greet the user and ask what they need.",
                    "classification_extractions": [
                        {
                            "field_name": "intent",
                            "intents": [
                                {
                                    "name": "buy",
                                    "description": "User wants to purchase",
                                },
                                {
                                    "name": "browse",
                                    "description": "User is just looking",
                                },
                            ],
                            "fallback_intent": "browse",
                            "confidence_threshold": 0.7,
                        }
                    ],
                },
                "transitions": [
                    {
                        "target_state": "shop",
                        "description": "The user wants to buy",
                        "priority": 100,
                        "conditions": [
                            {
                                "description": "intent is buy",
                                "requires_context_keys": ["intent"],
                                "logic": {"==": [{"var": "intent"}, "buy"]},
                            }
                        ],
                    }
                ],
            },
            "shop": {
                "id": "shop",
                "description": "Shopping",
                "conversation": {
                    "purpose": "Close the sale",
                    "response_instructions": "Confirm the order.",
                },
            },
        },
    }


class _Provider:
    """Scripted ``fsm_llm.llm.providers.litellm.completion``: records every request's kwargs."""

    def __init__(self, supported: list[str] | None = None):
        self.calls: list[dict[str, Any]] = []
        self._supported = ["response_format"] if supported is None else supported

    def completion(self, **kwargs: Any) -> MagicMock:
        self.calls.append(kwargs)
        name = (kwargs.get("response_format") or {}).get("json_schema", {}).get("name")
        system = kwargs["messages"][0]["content"]
        if name == "intent_classification" or "intent" in system[:200].lower():
            return _response(
                json.dumps({"reasoning": "r", "intent": "buy", "confidence": 0.95})
            )
        return _response(json.dumps({"message": "Hello there", "reasoning": ""}))

    def __enter__(self) -> _Provider:
        # The classifier must not bind a provider call of its own. A patch of such a
        # name would be dead code unless the name exists, so say it does not: the
        # `litellm-one-module` import contract keeps the import out, this keeps the
        # binding out.
        assert not hasattr(classification_module, "completion")
        self._patches = [
            patch(
                "fsm_llm.llm.providers.litellm.completion", side_effect=self.completion
            ),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=self._supported,
            ),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc: object) -> None:
        for p in reversed(self._patches):
            p.stop()

    def user_turns(self) -> list[str]:
        return [
            m["content"]
            for call in self.calls
            for m in call["messages"]
            if m["role"] == "user"
        ]

    def classifier_calls(self) -> list[dict[str, Any]]:
        return [
            c
            for c in self.calls
            if (c.get("response_format") or {}).get("json_schema", {}).get("name")
            == "intent_classification"
        ]


class TestClassifierUsesTheLLMLayer:
    def test_classify_issues_one_call_through_the_llm_binding(self):
        with _Provider() as provider:
            result = Classifier(_schema(), model="gpt-4o").classify("I want a phone")
        assert result.intent == "buy"
        assert len(provider.calls) == 1
        call = provider.calls[0]
        assert call["model"] == "gpt-4o"
        assert call["response_format"]["json_schema"]["name"] == (
            "intent_classification"
        )
        assert call["messages"][1] == {"role": "user", "content": "I want a phone"}

    def test_classification_module_has_no_provider_binding(self):
        assert not hasattr(classification_module, "get_supported_openai_params")
        assert "completion" not in vars(classification_module)

    def test_pipeline_built_classifier_goes_through_the_llm_binding(self):
        with _Provider() as provider:
            api = API.from_definition(_shop_fsm(), model="gpt-4o", api_key="sk-x")
            cid, _ = api.start_conversation()
            api.converse("I would like to buy a phone", cid)
            assert api.get_current_state(cid) == "shop"
        calls = provider.classifier_calls()
        assert len(calls) == 1
        assert calls[0]["api_key"] == "sk-x"

    def test_prompt_config_sets_temperature_and_max_tokens(self):
        config = ClassificationPromptConfig(temperature=0.3, max_tokens=77)
        with _Provider() as provider:
            Classifier(_schema(), model="gpt-4o", config=config).classify("hi")
        assert provider.calls[0]["temperature"] == 0.3
        assert provider.calls[0]["max_tokens"] == 77

    def test_reserved_kwargs_are_ignored_not_a_type_error(self):
        with _Provider() as provider:
            Classifier(
                _schema(), model="gpt-4o", temperature=1.5, max_tokens=5, stream=True
            ).classify("hi")
        call = provider.calls[0]
        assert call["temperature"] == 0.0
        assert call["max_tokens"] == 512
        assert "stream" not in call

    def test_ollama_preparation_applies_to_the_classifier_call(self):
        with _Provider() as provider:
            Classifier(
                _schema(),
                model=OLLAMA_MODEL,
                config=ClassificationPromptConfig(temperature=0.9),
            ).classify("I want a phone")
        call = provider.calls[0]
        assert call["temperature"] == 0
        assert call["reasoning_effort"] == "none"
        user = call["messages"][1]["content"]
        assert user.startswith("/nothink\nI want a phone")
        assert "Respond in JSON matching this schema:" in user

    def test_non_ollama_call_gets_no_ollama_preparation(self):
        with _Provider() as provider:
            Classifier(_schema(), model="gpt-4o").classify("I want a phone")
        call = provider.calls[0]
        assert "reasoning_effort" not in call
        assert call["messages"][1]["content"] == "I want a phone"

    def test_provider_failure_is_a_classification_error(self):
        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion",
                side_effect=RuntimeError("down"),
            ),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=[],
            ),
            pytest.raises(ClassificationError, match="Classification LLM call failed"),
        ):
            Classifier(_schema(), model="gpt-4o").classify("hi")

    def test_malformed_shape_is_a_classification_error(self):
        """The LLM layer reads the reply (plan 944e2692 D-002): an unreadable
        shape is its ``LLMResponseError``, which the classifier reports as a
        ``ClassificationError`` (soft-fail tuple), never a bare AttributeError."""
        response = MagicMock()
        response.choices = [object()]  # a choice without .message
        with (
            patch("fsm_llm.llm.providers.litellm.completion", return_value=response),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=[],
            ),
            pytest.raises(ClassificationError, match="Malformed"),
        ):
            Classifier(_schema(), model="gpt-4o").classify("hi")


class TestNeverAnEmptyUserTurn:
    """``None`` (no user message) and an empty string (an empty user message)
    are different provider turns (07ad3f8c/D-044)."""

    def test_the_placeholder_is_not_an_instruction(self):
        placeholder = constants.EMPTY_USER_MESSAGE_TURN
        assert placeholder.strip()
        assert placeholder != constants.NEUTRAL_USER_TURN
        assert "proceed" not in placeholder.lower()
        assert "instruction" not in placeholder.lower()

    def test_ollama_greeting_prepares_the_neutral_turn(self):
        with _Provider() as provider:
            api = API.from_definition(_shop_fsm(), model=OLLAMA_MODEL)
            api.start_conversation()
        assert provider.user_turns() == [f"/nothink\n{constants.NEUTRAL_USER_TURN}"]

    def test_greeting_request_carries_none_not_an_empty_string(self):
        seen: list[ResponseGenerationRequest] = []
        llm = LiteLLMInterface(model="gpt-4o", api_key="sk-x")
        real = llm.generate_response

        def spy(request):
            seen.append(request)
            return real(request)

        llm.generate_response = spy  # type: ignore[method-assign]
        with _Provider():
            api = API.from_definition(_shop_fsm(), llm_interface=llm)
            cid, _ = api.start_conversation()
            api.converse("", cid)
        assert [request.user_message for request in seen] == [None, ""]

    def test_neutral_turn_never_enters_history_or_a_prompt(self):
        with _Provider() as provider:
            api = API.from_definition(_shop_fsm(), model="gpt-4o", api_key="sk-x")
            cid, _ = api.start_conversation()
            api.converse("", cid)
            history = api.get_conversation_history(cid)
            data = api.get_data(cid)
        for turn in (constants.NEUTRAL_USER_TURN, constants.EMPTY_USER_MESSAGE_TURN):
            assert turn not in json.dumps(history)
            assert turn not in json.dumps(data, default=str)
            for call in provider.calls:
                assert turn not in call["messages"][0]["content"]


_KINDS = (
    "extract_field",
    "extract_bulk_data",
    "generate_response",
    "generate_response_stream",
)


def _message(content: str) -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    response.choices[0].message.reasoning_content = None
    return response


def _chunks(text: str) -> list[MagicMock]:
    chunk = MagicMock()
    chunk.choices = [MagicMock()]
    chunk.choices[0].delta.content = text
    chunk.choices[0].delta.reasoning_content = None
    return [chunk]


class _TaggedProvider:
    """``fsm_llm.llm.providers.litellm.completion`` recording ``(LLMInterface method, user
    turn)`` per request; the method is tagged by wrapping the interface's
    four request methods."""

    def __init__(self, llm: LiteLLMInterface) -> None:
        self.turns: list[tuple[str, str]] = []
        self._kind = "?"
        for name in _KINDS:
            setattr(llm, name, self._tagged(name, getattr(llm, name)))

    def _tagged(self, name: str, method: Callable[..., Any]) -> Callable[..., Any]:
        def call(request: Any) -> Any:
            self._kind = name
            return method(request)

        return call

    def completion(self, **kwargs: Any) -> Any:
        (user,) = [m["content"] for m in kwargs["messages"] if m["role"] == "user"]
        self.turns.append((self._kind, user))
        if kwargs.get("stream"):
            return iter(_chunks("Hello there"))
        return _message(
            json.dumps(
                {
                    "field_name": "city",
                    "value": None,
                    "confidence": 0.0,
                    "reasoning": "",
                    "extracted_data": {},
                    "message": "Hello there",
                }
            )
        )

    def kinds(self) -> set[str]:
        return {kind for kind, _ in self.turns}

    def sent(self) -> set[str]:
        return {turn for _, turn in self.turns}


def _fsm(ask: dict[str, Any]) -> dict[str, Any]:
    """``ask`` (a speaking state with the given extraction config) gated on
    ``city`` to the terminal ``done``."""
    return {
        "name": "City",
        "description": "Asks for a city",
        "initial_state": "ask",
        "states": {
            "ask": raw_state(
                {
                    "id": "ask",
                    "description": "Ask for the city",
                    "purpose": "Learn the city",
                    "response_instructions": "Ask which city the user means.",
                    **ask,
                    "transitions": [
                        {
                            "target_state": "done",
                            "description": "The city is known",
                            "conditions": [
                                {
                                    "description": "city is set",
                                    "requires_context_keys": ["city"],
                                    "logic": {"!!": [{"var": "city"}]},
                                }
                            ],
                        }
                    ],
                }
            ),
            "done": {
                "id": "done",
                "description": "Done",
                "conversation": {
                    "purpose": "Wrap up",
                    "response_instructions": "Say goodbye.",
                },
            },
        },
    }


_FIELD = {
    "field_extractions": [
        {
            "field_name": "city",
            "field_type": "str",
            "extraction_instructions": "The city the user names.",
        }
    ]
}


_BULK = {"extraction_instructions": "Extract the city the user names as 'city'."}


_SITES = [
    pytest.param(_FIELD, "converse", "extract_field", id="field-sync"),
    pytest.param(_FIELD, "stream", "extract_field", id="field-stream"),
    pytest.param(_BULK, "converse", "extract_bulk_data", id="bulk-sync"),
    pytest.param(_BULK, "stream", "extract_bulk_data", id="bulk-stream"),
    pytest.param(_FIELD, "stream", "generate_response_stream", id="pass2-stream"),
    pytest.param(_BULK, "stream", "generate_response_stream", id="pass2-stream-bulk"),
]


def _run(ask: dict[str, Any], mode: str, message: str | None) -> _TaggedProvider:
    """Start a conversation, then run one turn (``message``) or one step
    (``None``) in ``mode``; return the provider record of that turn only."""
    llm = LiteLLMInterface(model="gpt-4o", api_key="sk-x")
    provider = _TaggedProvider(llm)
    with (
        patch(
            "fsm_llm.llm.providers.litellm.completion", side_effect=provider.completion
        ),
        patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params",
            return_value=["response_format"],
        ),
    ):
        api = API(_fsm(ask), llm_interface=llm)
        cid, _ = api.start_conversation()
        provider.turns.clear()
        if message is None:
            if mode == "stream":
                list(api.advance_stream(cid))
            else:
                api.advance(cid)
        elif mode == "stream":
            list(api.converse_stream(message, cid))
        else:
            api.converse(message, cid)
    return provider


class TestEmptyMessageSitesSendThePlaceholder:
    """RED under M3 (field), M4 (bulk), M6 (streaming Pass 2): the request
    carried ``None`` for ``converse("")`` and the provider got the neutral
    instruction."""


class TestNoMessageSitesSendTheNeutralTurn:
    """The reverse mutation (``None`` sent as ``""``) at the same three
    sites: a message-free step would tell the model the user sent an empty
    message."""
