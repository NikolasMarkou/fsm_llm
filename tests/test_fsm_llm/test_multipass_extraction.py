"""
Tests for multi-pass extraction in the MessagePipeline.

Covers: _build_field_configs_from_state auto-conversion, field-level retry
for missing keys, no retry when disabled, merge logic, max retries respected,
refinement prompt content, and field-level confidence threshold behavior.
"""

import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from fsm_llm.context.layout import (
    DataExtractionPromptBuilder,
    ResponseGenerationPromptBuilder,
)
from fsm_llm.core.definitions import (
    FieldExtractionResponse,
    FSMContext,
    FSMDefinition,
    FSMInstance,
    ResponseGenerationResponse,
    State,
)
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.engine.kinds.conversation.executor import ConversationPass1
from fsm_llm.engine.turn.message_pipeline import MessagePipeline
from fsm_llm.handlers import HandlerSystem
from fsm_llm.llm import LLMInterface


def configure_mock_extract_field(mock_llm, mock_data=None, confidence=1.0):
    """Configure a mock LLM with extract_field support.

    Parameters
    ----------
    mock_data : dict | None
        Mapping of field_name -> value.  Fields not in the dict return
        ``value=None, confidence=0.0, is_valid=False``.
    confidence : float
        Confidence to use for fields that *are* found in mock_data.
    """
    data = mock_data or {}

    def _side_effect(request):
        value = data.get(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=confidence if value is not None else 0.0,
            reasoning="Mock field extraction",
            is_valid=value is not None,
        )

    mock_llm.extract_field.side_effect = _side_effect
    return mock_llm


# ── Helpers ───────────────────────────────────────────────────


def _make_state(
    state_id,
    transitions=None,
    purpose="Test purpose",
    required_context_keys=None,
    extraction_retries=1,
    extraction_confidence_threshold=0.0,
    extraction_instructions=None,
):
    return State(
        id=state_id,
        description=f"{state_id} description",
        purpose=purpose,
        transitions=transitions or [],
        required_context_keys=required_context_keys,
        extraction_retries=extraction_retries,
        extraction_confidence_threshold=extraction_confidence_threshold,
        extraction_instructions=extraction_instructions,
    )


def _make_fsm_definition(states_dict, initial_state="start"):
    return FSMDefinition(
        name="test_fsm",
        description="Test FSM",
        initial_state=initial_state,
        states=states_dict,
    )


def _make_instance(fsm_id="test_fsm", current_state="start", context_data=None):
    ctx = FSMContext(data=context_data or {})
    return FSMInstance(
        fsm_id=fsm_id,
        current_state=current_state,
        context=ctx,
    )


def _make_mock_llm():
    llm = MagicMock(spec=LLMInterface)
    llm.generate_response.return_value = ResponseGenerationResponse(
        message="OK", message_type="response", reasoning="mock"
    )
    configure_mock_extract_field(llm)
    return llm


def _make_pipeline(fsm_def=None, llm=None):
    if fsm_def is None:
        from fsm_llm.core.definitions import Transition

        fsm_def = _make_fsm_definition(
            {
                "start": _make_state(
                    "start",
                    transitions=[
                        Transition(
                            target_state="end",
                            description="go",
                            priority=100,
                        )
                    ],
                ),
                "end": _make_state("end"),
            }
        )
    if llm is None:
        llm = _make_mock_llm()

    def resolver(fsm_id):
        return fsm_def

    return MessagePipeline(
        llm_interface=llm,
        data_extraction_prompt_builder=DataExtractionPromptBuilder(),
        response_generation_prompt_builder=ResponseGenerationPromptBuilder(),
        transition_evaluator=TransitionEvaluator(),
        handler_system=HandlerSystem(),
        fsm_resolver=resolver,
    )


# ══════════════════════════════════════════════════════════════
# 1. _build_field_configs_from_state
# ══════════════════════════════════════════════════════════════


class TestBuildFieldConfigsFromState:
    """Tests for ConversationPass1._build_field_configs_from_state."""

    def test_no_configs_when_no_required_keys(self):
        state = _make_state("s")
        configs = ConversationPass1._build_field_configs_from_state(state)
        assert configs == []

    def test_creates_one_config_per_required_key(self):
        state = _make_state("s", required_context_keys=["name", "email"])
        configs = ConversationPass1._build_field_configs_from_state(state)
        assert len(configs) == 2
        names = {c.field_name for c in configs}
        assert names == {"name", "email"}

    def test_configs_are_required(self):
        state = _make_state("s", required_context_keys=["name"])
        configs = ConversationPass1._build_field_configs_from_state(state)
        assert configs[0].required is True

    def test_configs_use_extraction_instructions(self):
        state = _make_state(
            "s",
            required_context_keys=["name"],
            extraction_instructions="Get the user's full name",
        )
        configs = ConversationPass1._build_field_configs_from_state(state)
        assert "Get the user's full name" in configs[0].extraction_instructions

    def test_configs_use_confidence_threshold(self):
        state = _make_state(
            "s",
            required_context_keys=["name"],
            extraction_confidence_threshold=0.8,
        )
        configs = ConversationPass1._build_field_configs_from_state(state)
        assert configs[0].confidence_threshold == 0.8

    def test_default_field_type_is_any(self):
        state = _make_state("s", required_context_keys=["name"])
        configs = ConversationPass1._build_field_configs_from_state(state)
        assert configs[0].field_type == "any"


# ══════════════════════════════════════════════════════════════
# 2. Multi-pass extraction in _execute_data_extraction
# ══════════════════════════════════════════════════════════════


class TestMultiPassExtraction:
    """Tests for field-level multi-pass extraction via _execute_data_extraction.

    The pipeline now calls ``llm.extract_field()`` per field (driven by
    ``required_context_keys``), not ``llm.extract_data()``.
    """

    def test_no_extraction_when_no_required_keys(self):
        """No fields configured -> no extract_field calls."""
        llm = _make_mock_llm()
        fsm_def = _make_fsm_definition(
            {"start": _make_state("start", extraction_retries=0)}
        )
        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance()

        result = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "hello", "conv1"
        )
        llm.extract_field.assert_not_called()
        assert result.extracted_data == {}

    def test_single_pass_extracts_all_fields(self):
        """Pass 1 extracts all required fields -- no retry needed."""
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"name": "Alice", "email": "a@b.com"})
        fsm_def = _make_fsm_definition(
            {
                "start": _make_state(
                    "start",
                    required_context_keys=["name", "email"],
                    extraction_retries=1,
                ),
            }
        )
        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance()

        result = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "I'm Alice", "conv1"
        )
        # 2 fields extracted in pass 1, no retry needed
        assert llm.extract_field.call_count == 2
        assert result.extracted_data == {"name": "Alice", "email": "a@b.com"}

    def test_no_retry_when_retries_zero(self):
        """extraction_retries=0: only one pass, even if fields are missing."""
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"name": "Alice"})  # email missing
        fsm_def = _make_fsm_definition(
            {
                "start": _make_state(
                    "start",
                    required_context_keys=["name", "email"],
                    extraction_retries=0,
                ),
            }
        )
        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance()

        result = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "hello", "conv1"
        )
        # 2 fields attempted in pass 1, no retry pass
        assert llm.extract_field.call_count == 2
        assert result.extracted_data == {"name": "Alice"}

    def test_retry_on_missing_keys(self):
        """Retry when required_context_keys are missing after pass 1."""
        llm = _make_mock_llm()
        call_count = {"n": 0}

        def _side_effect(request):
            call_count["n"] += 1
            if request.field_name == "name":
                return FieldExtractionResponse(
                    field_name="name",
                    value="Alice",
                    confidence=1.0,
                    reasoning="ok",
                    is_valid=True,
                )
            if request.field_name == "email":
                # First call: fail; second call (retry): succeed
                if call_count["n"] <= 2:
                    return FieldExtractionResponse(
                        field_name="email",
                        value=None,
                        confidence=0.0,
                        reasoning="not found",
                        is_valid=False,
                    )
                return FieldExtractionResponse(
                    field_name="email",
                    value="alice@example.com",
                    confidence=1.0,
                    reasoning="ok",
                    is_valid=True,
                )
            return FieldExtractionResponse(
                field_name=request.field_name,
                value=None,
                confidence=0.0,
                reasoning="unknown",
                is_valid=False,
            )

        llm.extract_field.side_effect = _side_effect

        fsm_def = _make_fsm_definition(
            {
                "start": _make_state(
                    "start",
                    required_context_keys=["name", "email"],
                    extraction_retries=1,
                ),
            }
        )
        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance()

        result = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "I'm Alice", "conv1"
        )
        # Pass 1: name + email (2 calls), retry: email only (1 call) = 3 total
        assert llm.extract_field.call_count == 3
        assert result.extracted_data == {"name": "Alice", "email": "alice@example.com"}

    def test_no_retry_when_key_in_existing_context(self):
        """Keys already in instance context don't trigger retry."""
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"name": "Alice"})  # email not extracted
        fsm_def = _make_fsm_definition(
            {
                "start": _make_state(
                    "start",
                    required_context_keys=["name", "email"],
                    extraction_retries=1,
                ),
            }
        )
        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        # email already in context
        instance = _make_instance(context_data={"email": "a@b.com"})

        result = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "hello", "conv1"
        )
        # email already in context -> skip extraction, only extract name
        assert llm.extract_field.call_count == 1
        assert result.extracted_data["name"] == "Alice"

    def test_retry_asks_again_for_a_key_present_as_none(self):
        """A key seeded as None is unset for Pass 1 (`.get() is None`), so the
        retry loop must ask for it again, not read the key's presence as "set"."""
        llm = _make_mock_llm()
        answers = iter([None, "Alice"])

        def _ask(request):
            value = next(answers)
            return FieldExtractionResponse(
                field_name=request.field_name,
                value=value,
                confidence=1.0 if value else 0.0,
                reasoning="flaky",
                is_valid=value is not None,
            )

        llm.extract_field.side_effect = _ask
        fsm_def = _make_fsm_definition(
            {"start": _make_state("start", required_context_keys=["name"])}
        )
        instance = _make_instance(context_data={"name": None})

        pass1 = ConversationPass1(_make_pipeline(fsm_def=fsm_def, llm=llm))
        result = pass1._execute_data_extraction(instance, "I'm Alice", "conv1")
        assert llm.extract_field.call_count == 2
        assert result.extracted_data == {"name": "Alice"}

    def test_classification_retry_asks_again_for_a_key_present_as_none(self, subtests):
        """The classification half of the retry gate reads `.get() is None` like the
        field half above, so a required key seeded as None is asked again on every
        retry (cost: up to `extraction_retries` extra classifier calls). A classifier
        below its threshold keeps the key unset. Mutant: `not in existing_context`
        reads the None seed as set and asks once."""
        for case_id, (seed, expected_calls) in zip(
            ["absent", "seeded_none", "seeded_value"],
            [
                ({}, 3),  # absent: the first ask and both retries
                ({"user_intent": None}, 3),  # None is unset, as for the field retry
                (
                    {"user_intent": "browse"},
                    1,
                ),  # a set key is asked once and never again
            ],
            strict=True,
        ):
            with subtests.test(msg=case_id, seed=seed, expected_calls=expected_calls):
                from unittest.mock import patch

                from fsm_llm import API
                from fsm_llm.core.definitions import ClassificationResult
                from fsm_llm.testing import MockLLM2Interface

                class _Llm(MockLLM2Interface):
                    def complete(self, request):  # the classifier is patched below
                        raise AssertionError("never called")

                definition = {
                    "name": "F",
                    "description": "d",
                    "version": "4.1",
                    "initial_state": "s",
                    "states": {
                        "s": {
                            "id": "s",
                            "description": "s",
                            "purpose": "p",
                            "response_instructions": "Reply.",
                            "extraction_retries": 2,
                            "classification_extractions": [
                                {
                                    "field_name": "user_intent",
                                    "required": True,
                                    "intents": [
                                        {"name": "buy", "description": "buy"},
                                        {"name": "browse", "description": "browse"},
                                    ],
                                    "fallback_intent": "browse",
                                    "confidence_threshold": 0.7,
                                }
                            ],
                            "transitions": [
                                {
                                    "target_state": "e",
                                    "description": "x",
                                    "priority": 100,
                                    "conditions": [
                                        {
                                            "description": "c",
                                            "requires_context_keys": ["zzz"],
                                        }
                                    ],
                                }
                            ],
                        },
                        "e": {
                            "id": "e",
                            "description": "e",
                            "purpose": "e",
                            "response_instructions": "Bye.",
                            "transitions": [],
                        },
                    },
                }
                classifier = MagicMock()
                # below threshold and not the fallback: the intent is discarded, the key stays unset
                classifier.classify.return_value = ClassificationResult(
                    reasoning="r", intent="buy", confidence=0.1
                )
                with patch(
                    "fsm_llm.engine.turn.transitions.Classifier",
                    return_value=classifier,
                ):
                    api = API.from_definition(definition, llm_interface=_Llm())
                    cid, _ = api.start_conversation(initial_context=seed or None)
                    before = classifier.classify.call_count
                    api.converse("hi", cid)
                    assert classifier.classify.call_count - before == expected_calls

    def test_merge_preserves_existing_keys(self):
        """Retry should add new keys without removing pass-1 data."""
        llm = _make_mock_llm()
        call_count = {"n": 0}

        def _side_effect(request):
            call_count["n"] += 1
            if request.field_name == "a":
                return FieldExtractionResponse(
                    field_name="a",
                    value="1",
                    confidence=1.0,
                    reasoning="ok",
                    is_valid=True,
                )
            if request.field_name == "b":
                return FieldExtractionResponse(
                    field_name="b",
                    value="2",
                    confidence=1.0,
                    reasoning="ok",
                    is_valid=True,
                )
            if request.field_name == "c":
                # Fail on pass 1 (calls 1-3), succeed on retry (call 4)
                if call_count["n"] <= 3:
                    return FieldExtractionResponse(
                        field_name="c",
                        value=None,
                        confidence=0.0,
                        reasoning="not found",
                        is_valid=False,
                    )
                return FieldExtractionResponse(
                    field_name="c",
                    value="3",
                    confidence=1.0,
                    reasoning="ok",
                    is_valid=True,
                )
            return FieldExtractionResponse(
                field_name=request.field_name,
                value=None,
                confidence=0.0,
                reasoning="unknown",
                is_valid=False,
            )

        llm.extract_field.side_effect = _side_effect

        fsm_def = _make_fsm_definition(
            {
                "start": _make_state(
                    "start",
                    required_context_keys=["a", "b", "c"],
                    extraction_retries=1,
                ),
            }
        )
        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance()

        result = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "test", "conv1"
        )
        assert result.extracted_data == {"a": "1", "b": "2", "c": "3"}

    def test_max_retries_respected(self):
        """Should not retry more than extraction_retries times."""
        llm = _make_mock_llm()
        # All fields always fail -- should retry exactly 2 times
        configure_mock_extract_field(llm, {})  # all fields return None
        fsm_def = _make_fsm_definition(
            {
                "start": _make_state(
                    "start",
                    required_context_keys=["name"],
                    extraction_retries=2,
                ),
            }
        )
        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance()

        ConversationPass1(pipeline)._execute_data_extraction(instance, "test", "conv1")
        # 1 initial call + 2 retry calls = 3 total extract_field calls
        assert llm.extract_field.call_count == 3

    def test_stops_early_when_satisfied(self):
        """Should not do extra retries if all required keys are found."""
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"name": "Alice", "email": "a@b.com"})
        fsm_def = _make_fsm_definition(
            {
                "start": _make_state(
                    "start",
                    required_context_keys=["name", "email"],
                    extraction_retries=3,  # allows up to 3, but all found in pass 1
                ),
            }
        )
        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance()

        result = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "test", "conv1"
        )
        # Only pass 1: 2 fields, no retries
        assert llm.extract_field.call_count == 2
        assert result.extracted_data == {"name": "Alice", "email": "a@b.com"}


class TestStateExtractionFields:
    def test_default_values(self):
        state = _make_state("s")
        assert state.extraction_retries == 1
        assert state.extraction_confidence_threshold == 0.0

    def test_custom_values(self):
        state = _make_state(
            "s", extraction_retries=2, extraction_confidence_threshold=0.8
        )
        assert state.extraction_retries == 2
        assert state.extraction_confidence_threshold == 0.8

    def test_retries_validation_max(self):
        with pytest.raises(ValueError):
            _make_state("s", extraction_retries=4)

    def test_retries_validation_min(self):
        with pytest.raises(ValueError):
            _make_state("s", extraction_retries=-1)

    def test_threshold_validation_max(self):
        with pytest.raises(ValueError):
            _make_state("s", extraction_confidence_threshold=1.5)


# ══════════════════════════════════════════════════════════════
# 5. A field extraction obeys context_scope.read_keys
# ══════════════════════════════════════════════════════════════


def _scoped_field_fsm(read_keys, field_keys):
    """One state with a field extraction that names ``field_keys``; a state-level
    ``context_scope`` with ``read_keys`` is added when it is not ``None``."""
    state = {
        "id": "a",
        "description": "A",
        "purpose": "p",
        "response_instructions": "say a",
        "field_extractions": [
            {
                "field_name": "note",
                "field_type": "str",
                "extraction_instructions": "get the note",
                "context_keys": field_keys,
            }
        ],
        "required_context_keys": ["note"],
        "transitions": [{"target_state": "b", "description": "go", "priority": 100}],
    }
    if read_keys is not None:
        state["context_scope"] = {"read_keys": read_keys}
    return {
        "name": "ScopedField",
        "description": "d",
        "initial_state": "a",
        "persona": "p",
        "states": {
            "a": state,
            "b": {
                "id": "b",
                "description": "B",
                "purpose": "end",
                "response_instructions": "bye",
            },
        },
    }


def _field_requests(fsm, initial_context):
    from fsm_llm import API
    from fsm_llm.testing import MockLLM2Interface

    llm = MockLLM2Interface(extraction_data={"note": "n"})
    api = API.from_definition(fsm, llm_interface=llm)
    cid, _ = api.start_conversation(initial_context=initial_context)
    llm.call_history.clear()
    api.converse("hi", cid)
    return [req for name, req in llm.call_history if name == "extract_field"]


class TestFieldExtractionObeysReadKeys:
    """A field with explicit ``context_keys`` is narrowed by the state's ``read_keys``
    first (the classifier rule, D-047 of plan 8a03483a); it used to read raw data.
    Mutant: the scoping skipped in ``fields.py``."""

    def test_a_key_outside_read_keys_never_reaches_the_field_request(self):
        requests = _field_requests(
            _scoped_field_fsm(["city"], ["salary", "city"]),
            {"salary": 123456, "city": "Paris"},
        )
        assert len(requests) == 1
        request = requests[0]
        assert request.context == {"city": "Paris"}
        assert "123456" not in request.system_prompt
        assert "Paris" in request.system_prompt

    def test_read_keys_is_the_upper_bound_and_context_keys_narrows_it(self):
        requests = _field_requests(
            _scoped_field_fsm(["city", "salary"], ["city"]),
            {"salary": 123456, "city": "Paris"},
        )
        assert requests[0].context == {"city": "Paris"}

    def test_without_a_scope_context_keys_picks_the_keys(self):
        requests = _field_requests(
            _scoped_field_fsm(None, ["salary"]), {"salary": 123456, "city": "Paris"}
        )
        assert requests[0].context == {"salary": 123456}


def test_the_list_and_dict_coercers_take_json_text_of_their_own_type_only() -> None:
    from fsm_llm.engine.kinds.conversation.fields import _TYPE_COERCERS

    as_list, as_dict = _TYPE_COERCERS["list"], _TYPE_COERCERS["dict"]
    same: list[Any] = [1]
    assert as_list(same) is same and as_list("[1, 2]") == [1, 2]
    kept: dict[str, Any] = {"a": 1}
    assert as_dict(kept) is kept and as_dict('{"a": 2}') == {"a": 2}
    for coerce, value, message in (
        (as_list, "{}", "not a list"),
        (as_list, 3, "expected list, got int"),
        (as_list, {}, "expected list, got dict"),
        (as_dict, "[]", "not a dict"),
        (as_dict, 3.5, "expected dict, got float"),
        (as_dict, [], "expected dict, got list"),
    ):
        with pytest.raises(TypeError) as caught:
            coerce(value)
        assert str(caught.value) == message
    for coerce in (as_list, as_dict):
        with pytest.raises(json.JSONDecodeError):
            coerce("not json")
