"""Tests for classification-based extraction (classification_extractions on State)."""

from __future__ import annotations

import json
import types
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from litellm.exceptions import RateLimitError

from fsm_llm.aio import run_sync
from fsm_llm.constants import (
    MAX_MULTI_INTENTS,
)
from fsm_llm.context.layout import (
    DataExtractionPromptBuilder,
    FieldExtractionPromptBuilder,
    ResponseGenerationPromptBuilder,
)
from fsm_llm.core.definitions import (
    ClassificationError,
    ClassificationExtractionConfig,
    ClassificationPromptConfig,
    ClassificationResponseError,
    ClassificationResult,
    ClassificationSchema,
    FSMContext,
    FSMDefinition,
    FSMError,
    FSMInstance,
    IntentDefinition,
    LLMResponseError,
    State,
    Transition,
    TransitionCondition,
)
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.engine.api.conversation import API
from fsm_llm.engine.classification import Classifier
from fsm_llm.engine.kinds.conversation.executor import (
    ConversationPass1,
)
from fsm_llm.engine.turn.message_pipeline import MessagePipeline
from fsm_llm.handlers import HandlerSystem
from fsm_llm.llm import LiteLLMInterface, LLMInterface
from fsm_llm.logging import logger
from tests.test_fsm_llm.support import (
    _A4_TRANSITION_KEY,
    _a3_api,
    _a3_extraction_fsm,
    _ambiguous_then_blocked_fsm,
    _api,
    _classification,
    _classified_fsm,
    _ClassifierCapture,
    _fake_response,
    _mock_llm,
)

# ----------------------------------------------------------
# Helpers
# ----------------------------------------------------------


def _make_intents(*names: str) -> list[IntentDefinition]:
    return [IntentDefinition(name=n, description=f"The {n} intent") for n in names]


def _make_config(
    field_name: str = "sentiment",
    intents: list[str] | None = None,
    fallback: str = "neutral",
    **kwargs,
) -> ClassificationExtractionConfig:
    intent_names = intents or ["positive", "negative", "neutral"]
    return ClassificationExtractionConfig(
        field_name=field_name,
        intents=_make_intents(*intent_names),
        fallback_intent=fallback,
        **kwargs,
    )


def _make_state(
    state_id: str = "triage",
    classification_extractions: list[ClassificationExtractionConfig] | None = None,
    transitions: list[dict] | None = None,
) -> State:
    trans = transitions or [
        {"target_state": "end", "description": "Done"},
    ]
    return State(
        id=state_id,
        description=f"State {state_id}",
        purpose=f"Purpose of {state_id}",
        extraction_instructions="Extract data",
        response_instructions="Respond",
        transitions=[Transition(**t) for t in trans],
        classification_extractions=classification_extractions,
    )


def _terminal_state(state_id: str = "end") -> State:
    return State(
        id=state_id,
        description=f"Terminal state {state_id}",
        purpose="End",
        response_instructions="Goodbye",
        transitions=[],
    )


def _make_fsm(states: dict[str, State] | None = None) -> FSMDefinition:
    if states is None:
        states = {
            "triage": _make_state("triage"),
            "end": _terminal_state("end"),
        }
    return FSMDefinition(
        name="test",
        description="test FSM",
        states=states,
        initial_state="triage",
    )


def _make_pipeline(
    fsm: FSMDefinition | None = None,
    states: dict[str, State] | None = None,
) -> MessagePipeline:
    if fsm is None:
        fsm = _make_fsm(states)
    mock_llm = MagicMock(spec=LLMInterface)
    mock_llm.model = "test-model"
    mock_llm.extract_field.return_value = MagicMock(
        field_name="dummy", value=None, confidence=0.0, is_valid=False
    )
    return MessagePipeline(
        llm_interface=mock_llm,
        data_extraction_prompt_builder=DataExtractionPromptBuilder(),
        response_generation_prompt_builder=ResponseGenerationPromptBuilder(),
        transition_evaluator=TransitionEvaluator(),
        handler_system=HandlerSystem(),
        fsm_resolver=lambda fid: fsm,
        field_extraction_prompt_builder=FieldExtractionPromptBuilder(),
    )


def _make_instance(fsm_id: str = "test", state: str = "triage") -> FSMInstance:
    return FSMInstance(
        fsm_id=fsm_id,
        current_state=state,
        context=FSMContext(),
    )


def _mock_classify_result(
    intent: str = "negative",
    confidence: float = 0.9,
    reasoning: str = "test",
    entities: dict | None = None,
) -> ClassificationResult:
    return ClassificationResult(
        reasoning=reasoning,
        intent=intent,
        confidence=confidence,
        entities=entities or {},
    )


# ----------------------------------------------------------
# Model tests
# ----------------------------------------------------------


class TestClassificationExtractionConfig:
    def test_fallback_not_in_intents_raises(self):
        with pytest.raises(ValueError, match="Fallback intent"):
            _make_config(fallback="nonexistent")

    def test_defaults(self):
        config = _make_config()
        assert config.required is False
        assert config.confidence_threshold == 0.6
        assert config.model is None
        assert config.prompt_config is None
        assert config.context_keys is None

    def test_duplicate_intent_names_raises(self):
        with pytest.raises(ValueError, match="unique"):
            ClassificationExtractionConfig(
                field_name="test",
                intents=[
                    IntentDefinition(name="a", description="A"),
                    IntentDefinition(name="a", description="A duplicate"),
                ],
                fallback_intent="a",
            )


class TestIntentsCapMatchesRuntimeSibling:
    """F-09 / SC-13.

    `ClassificationExtractionConfig.intents` had no upper bound while the
    `ClassificationSchema` that `ConversationPass1._aexecute_classification_extractions`
    builds FROM it at runtime caps at 15. A 16-intent state therefore loaded
    clean and failed on first ENTRY to the state.
    """

    @staticmethod
    def _names(n: int) -> list[str]:
        return [f"intent_{i}" for i in range(n)]

    def test_sixteen_intents_raise_at_construction(self):
        """The failure moved from first-entry to construction time."""
        with pytest.raises(ValueError, match="at most 15"):
            _make_config(intents=self._names(16), fallback="intent_0")

    def test_load_time_rejection_reaches_api_from_file(self, tmp_path):
        """SC-13 end-to-end: `API.from_file`, not just the model constructor."""
        fsm = {
            "name": "capped",
            "description": "F-09 reproducer",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "Start",
                    "purpose": "Begin",
                    "classification_extractions": [
                        {
                            "field_name": "user_intent",
                            "intents": [
                                {"name": n, "description": f"The {n} intent"}
                                for n in self._names(16)
                            ],
                            "fallback_intent": "intent_0",
                        }
                    ],
                    "transitions": [
                        {"target_state": "end", "description": "Go to end"}
                    ],
                },
                "end": {
                    "id": "end",
                    "description": "End",
                    "purpose": "Finish",
                    "transitions": [],
                },
            },
        }
        path = tmp_path / "capped.json"
        path.write_text(json.dumps(fsm), encoding="utf-8")

        with pytest.raises(ValueError, match="at most 15"):
            API.from_file(str(path))


class TestStateIntegration:
    def test_classification_extractions_default_none(self):
        state = _make_state()
        assert state.classification_extractions is None


# ----------------------------------------------------------
# Pipeline _aexecute_classification_extractions tests
# ----------------------------------------------------------


class TestExecuteClassificationExtractions:
    def test_fallback_intent_stored(self):
        """Fallback intent is always stored so downstream JsonLogic has the key."""
        config = _make_config()
        state = _make_state(classification_extractions=[config])
        pipeline = _make_pipeline()
        instance = _make_instance()

        result = _mock_classify_result("neutral", 0.95)  # neutral is fallback

        with patch.object(Classifier, "classify", return_value=result):
            data = run_sync(
                ConversationPass1(pipeline)._aexecute_classification_extractions(
                    state, "what time is it", instance, "conv1"
                )
            )

        assert data["sentiment"] == "neutral"

    def test_empty_configs_returns_empty(self):
        state = _make_state()  # no classification_extractions
        pipeline = _make_pipeline()
        instance = _make_instance()

        data = run_sync(
            ConversationPass1(pipeline)._aexecute_classification_extractions(
                state, "test", instance, "conv1"
            )
        )
        assert data == {}


# ----------------------------------------------------------
# Integration with _execute_data_extraction
# ----------------------------------------------------------


class TestDataExtractionIntegration:
    def test_no_extractions_returns_empty(self):
        state = _make_state()  # no field or classification extractions
        fsm = _make_fsm({"triage": state, "end": _terminal_state("end")})
        pipeline = _make_pipeline(fsm)
        instance = _make_instance()

        response = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "hello", "conv1"
        )
        assert response.extracted_data == {}
        assert response.confidence == 1.0


# ----------------------------------------------------------
# FSM JSON format test
# ----------------------------------------------------------


# ----------------------------------------------------------
# F-03: litellm boundary wrapping in Classifier
# ----------------------------------------------------------


def _rate_limit_error() -> RateLimitError:
    """A REAL litellm transient error.

    Deliberately not a RuntimeError stand-in: RateLimitError's MRO is
    openai.APIStatusError -> APIError -> OpenAIError -> Exception, which
    matches none of the types in the pipeline's classification except tuple.
    A RuntimeError stand-in is caught by that tuple already and would make
    this whole section pass against un-fixed code.
    """
    return RateLimitError(message="rate limited", llm_provider="openai", model="gpt-4o")


def _classifier() -> Classifier:
    return Classifier(
        schema=ClassificationSchema(
            intents=_make_intents("positive", "negative", "neutral"),
            fallback_intent="neutral",
        ),
        model="gpt-4o",
    )


class TestClassifierLLMBoundary:
    def test_ratelimit_during_extraction_still_completes_the_turn(
        self, mock_llm2_interface
    ):
        """SC-3: the user-visible property -- the turn returns a response.

        Asserted end-to-end through API.converse(), not at the classifier, so
        that a fix which merely stops the classifier raising but leaves the
        turn broken cannot satisfy it.
        """
        config = _make_config()  # required=False -- designed to fail soft
        fsm = _make_fsm(
            {
                "triage": _make_state(classification_extractions=[config]),
                "end": _terminal_state("end"),
            }
        )
        # The classifier sends through the conversation's interface (D-006 of
        # plan 944e2692). MockLLM2Interface has no `complete`, and without one
        # every classifier call fails soft before the provider boundary (see
        # test_interface_without_complete_fails_soft) -- the turn would then
        # complete for a reason unrelated to this fix. Forward `complete` to a
        # real LiteLLMInterface so the patched binding below is reached.
        mock_llm2_interface.model = "gpt-4o"
        mock_llm2_interface.complete = LiteLLMInterface(model="gpt-4o").complete
        api = API.from_definition(fsm, llm_interface=mock_llm2_interface)
        conv_id, _ = api.start_conversation()

        with patch(
            "fsm_llm.llm.providers.litellm.completion", side_effect=_rate_limit_error()
        ) as mock_completion:
            response = api.converse("I am furious", conv_id)

        assert mock_completion.called, "classification boundary was never reached"
        assert isinstance(response, str)
        assert response.strip()
        # The soft-failing field must simply be absent, not half-written.
        assert "sentiment" not in api.get_data(conv_id)

    def test_litellm_exception_is_wrapped_into_the_fsmerror_hierarchy(self):
        with patch(
            "fsm_llm.llm.providers.litellm.completion", side_effect=_rate_limit_error()
        ):
            with pytest.raises(ClassificationError) as exc:
                _classifier().classify("hello")

        assert isinstance(exc.value, FSMError)
        # The LLM layer wraps the provider error (LLMResponseError from
        # `complete`, plan 944e2692 D-002); the provider error stays chained.
        assert isinstance(exc.value.__cause__, LLMResponseError)
        assert isinstance(exc.value.__cause__.__cause__, RateLimitError)

    def test_wrapped_error_is_caught_by_the_pipelines_existing_except_tuple(self):
        """A-3: wrapping at the source is enough; the tuple is NOT widened."""
        config = _make_config()
        state = _make_state(classification_extractions=[config])
        pipeline = _make_pipeline()
        instance = _make_instance()

        with patch(
            "fsm_llm.llm.providers.litellm.completion", side_effect=_rate_limit_error()
        ):
            data = run_sync(
                ConversationPass1(pipeline)._aexecute_classification_extractions(
                    state, "test", instance, "conv1"
                )
            )

        assert data == {}


class TestClassifierMalformedResponseShape:
    """RED-before regression for review N10 (plan-2026-09-20T165703-0d9c218e).

    `Classifier._call_llm` chased `response.choices[0].message.content` bare,
    so a `completion()` return that does not raise but carries a malformed
    shape leaked `AttributeError` -- a type NOT in the pipeline's
    `_CLASSIFICATION_SOFT_FAIL_EXCEPTIONS`, so a `required=False` field
    would crash the turn instead of failing soft.

    Since plan 944e2692 (D-002) the reply is read by the LLM layer's
    `complete`, which raises `LLMResponseError` for every unreadable shape,
    and the classifier turns every failure of that call into
    `ClassificationError` (a member of the soft-fail tuple, WITHOUT widening
    it). The shape error stays chained under the `LLMResponseError`.

    Not reachable through genuine litellm 1.x objects (`Choices`/`Message`
    always carry `.message`/`.content`); reachable via a patched/mocked
    `completion` or a future litellm type change. Driven with bare
    `SimpleNamespace` objects on purpose: a `MagicMock` auto-creates any
    attribute and can never exercise the missing-attribute path.
    """

    def test_choice_without_message_raises_classification_error(self):
        """RED on the N10 code: AttributeError('... no attribute message')."""
        response = types.SimpleNamespace(choices=[types.SimpleNamespace()])
        with patch("fsm_llm.llm.providers.litellm.completion", return_value=response):
            with pytest.raises(ClassificationError, match="Malformed") as exc:
                _classifier().classify("x")

        assert isinstance(exc.value.__cause__, LLMResponseError)
        assert isinstance(exc.value.__cause__.__cause__, AttributeError)

    def test_message_without_content_raises_classification_error(self):
        response = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace())]
        )
        with patch("fsm_llm.llm.providers.litellm.completion", return_value=response):
            with pytest.raises(ClassificationError, match="Malformed"):
                _classifier().classify("x")

    def test_empty_choices_guard_keeps_its_original_message(self):
        """The empty-reply guard keeps its wording, now in the LLM layer."""
        response = types.SimpleNamespace(choices=[])
        with patch("fsm_llm.llm.providers.litellm.completion", return_value=response):
            with pytest.raises(ClassificationError, match="Empty response"):
                _classifier().classify("x")

    def test_parse_failure_inside_extract_response_passes_through_unchanged(self):
        """A parse failure raised inside `_extract_response` keeps its own
        type and message (it is not a failure of the call)."""
        response = types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(message=types.SimpleNamespace(content="not json"))
            ]
        )
        with patch("fsm_llm.llm.providers.litellm.completion", return_value=response):
            with pytest.raises(ClassificationResponseError, match="Failed to parse"):
                _classifier().classify("x")

    def test_choices_as_dict_is_a_classification_error(self):
        """`choices` as a non-empty dict makes `choices[0]` a `KeyError`. The
        LLM layer reads it as an unreadable shape like the others (it used to
        escape the classifier bare and was caught only because `KeyError` is
        in the pipeline's soft-fail tuple)."""
        response = types.SimpleNamespace(choices={"a": 1})
        with patch("fsm_llm.llm.providers.litellm.completion", return_value=response):
            with pytest.raises(ClassificationError, match="Malformed") as exc:
                _classifier().classify("x")

        assert isinstance(exc.value.__cause__.__cause__, KeyError)


class TestMultiIntentIntentsMustBeAList:
    """``_parse_multi``: a non-list ``intents`` is a ``ClassificationResponseError`` (a bare
    ``TypeError`` for ``5`` or ``True`` before)."""

    def test_an_empty_value_keeps_its_own_message(self):
        with pytest.raises(ClassificationResponseError, match="no intents"):
            _classifier()._parse_multi({"intents": []})


# ----------------------------------------------------------
# F-16: multi-intent truncation observability
# ----------------------------------------------------------


class TestMultiIntentTruncationWarning:
    @staticmethod
    def _parse(n_intents: int, max_intents: int) -> list:
        names = [f"intent{i}" for i in range(n_intents)]
        clf = Classifier(
            schema=ClassificationSchema(
                intents=_make_intents(*names),
                fallback_intent=names[0],
            ),
            model="gpt-4o",
            config=ClassificationPromptConfig(max_intents=max_intents),
        )
        data = {
            "intents": [
                # Distinct descending confidences so the cut is unambiguous.
                {"intent": name, "confidence": 0.99 - i * 0.05}
                for i, name in enumerate(names)
            ]
        }

        records: list = []
        sink_id = logger.add(
            lambda message: records.append(message.record), level="WARNING"
        )
        # fsm_llm calls logger.disable("fsm_llm") at import; without this the
        # sink receives nothing and the negative case passes for the wrong reason.
        logger.enable("fsm_llm")
        try:
            result = clf._parse_multi(data)
        finally:
            logger.remove(sink_id)

        assert len(result.intents) == min(n_intents, MAX_MULTI_INTENTS)
        return [r["message"] for r in records]

    # max_intents is now bounded at construction (1..MAX_MULTI_INTENTS), so the
    # over-return this class exercises is the LLM ignoring the prompt's cap, not
    # a config asking for more than the result model holds.


class TestClassificationPromptConfigValidation:
    """Classification audit #3 / #9: bounds checked at construction.

    `max_intents` above the `MultiClassificationResult.intents` cap used to be
    accepted and silently truncated at parse time; `max_tokens=0` and an
    out-of-range temperature surfaced only as a provider error (or, on Ollama,
    not at all, since `apply_ollama_params` forces temperature=0).
    """

    def test_bad_prompt_config_is_rejected_at_load(self):
        """Step 8 (D-011): the same bound now fails when the config is built."""
        with pytest.raises(ValueError, match="max_intents"):
            _make_config(prompt_config={"max_intents": 0})

    def test_bad_prompt_config_on_a_state_fails_the_turn(self, mock_llm2_interface):
        """Defence in depth: a bad `prompt_config` that bypassed load
        validation (plain attribute assignment) on a soft field.

        A broken configuration is not a classifier outage: since D-037 of plan
        944e2692 only `ClassificationError` is soft, so the turn fails (it was
        a logged warning with the key unset) and no classifier is built.
        """
        config = _make_config()
        config.prompt_config = {"max_intents": 0}
        fsm = _make_fsm(
            {
                "triage": _make_state(classification_extractions=[config]),
                "end": _terminal_state("end"),
            }
        )
        mock_llm2_interface.model = "gpt-4o"
        # An FSM that classifies needs an interface with `complete` (D-029 of
        # plan 944e2692); the failure under test is the prompt config's.
        mock_llm2_interface.complete = LiteLLMInterface(model="gpt-4o").complete
        api = API.from_definition(fsm, llm_interface=mock_llm2_interface)
        conv_id, _ = api.start_conversation()

        with (
            patch("fsm_llm.llm.providers.litellm.completion") as mock_completion,
            pytest.raises(FSMError, match="max_intents"),
        ):
            api.converse("I am furious", conv_id)

        assert not mock_completion.called, "classifier must not be built"
        assert "sentiment" not in api.get_data(conv_id)


_NON_ASCII_NAMES = ["café", "名前", "naïve_intent", "буя", "intent_µ"]
_ASCII_OK_NAMES = ["buy", "buy_now", "_private", "Intent2", "a", "A_1_b"]
_ASCII_BAD_NAMES = ["2fast", "buy-now", "buy now", "buy!", "", "buy\n", "buy\n\n"]


class TestIntentNameCharsetMatchesSiblingIdentifiers:
    """F-21 / SC-22.

    `IntentDefinition.name` used `self.name.replace("_", "").isalnum()`, which is
    Unicode-aware, while `State.id` and `Transition.target_state` use a strict
    ASCII `pattern=`. So `café`/名前 passed as an intent name and failed as a
    state id -- two identifier policies in one schema. The census that gated this
    change found zero non-ASCII intent names in the repo, so the hard alignment
    was taken.

    These assert LOCKSTEP with the sibling rather than mere rejection: a test that
    only said "IntentDefinition rejects 'café'" would still pass if the two rules
    drifted apart again in the other direction.
    """

    @staticmethod
    def _intent_accepts(name: str) -> bool:
        try:
            IntentDefinition(name=name, description="d")
            return True
        except ValueError:
            return False

    @staticmethod
    def _state_accepts(name: str) -> bool:
        try:
            State(id=name, description="d", purpose="p")
            return True
        except ValueError:
            return False

    def test_rejection_is_a_value_error_so_the_validator_reports_it_as_an_error(self):
        """The enforcement MECHANISM is load-bearing, not incidental.

        A `model_validator` raising ValueError yields `value_error`, which
        validator.py's ALLOW-list promotes to ERROR tier, so `fsm-llm-validate`
        and `API.from_file` agree on a non-conformant intent name. This test
        fails if someone "simplifies" the rule into a `Field(pattern=)`.

        # DECISION plan-2026-07-20T040150-876e7164/D-001 [STALE]
        The original rationale here was that `Field(pattern=)` emits
        `string_pattern_mismatch`, "which validator.py's ALLOW-list (D-013)
        deliberately excludes". That is NO LONGER TRUE: the D-013 carve-out was
        measured to be a live false green and `string_pattern_mismatch` is now
        promoted, so a `pattern=` rewrite would no longer break agreement. The
        `model_validator` shape is still preferred -- it produces the specific,
        actionable message this test asserts, rather than a raw regex dump -- but
        the agreement argument no longer applies and has been removed rather than
        left standing as a falsified comment.
        """
        import pydantic

        with pytest.raises(pydantic.ValidationError) as exc:
            IntentDefinition(name="café", description="d")
        assert [e["type"] for e in exc.value.errors()] == ["value_error"]


# ----------------------------------------------------------
# NL1: classification thinking-recovery must read reasoning_content
# ----------------------------------------------------------


class TestClassifierReasoningContentRecovery:
    """RED-before regression for NL1 (plan-2026-07-21T072826-e3131cc2).

    `Classifier._extract_response` recovered reasoning-only replies with
    `getattr(msg, "thinking", None)` only. The installed litellm range RENAMES
    the raw `thinking` field to `reasoning_content` and DELETES `thinking`
    before building the Message (see llm.py D-002 / C2). So on the project's own
    `DEFAULT_LLM_MODEL = ollama_chat/qwen3.5:4b`, a classification reply that
    puts its JSON in `reasoning_content` with empty `content` used to raise
    `ClassificationResponseError("LLM returned empty content")` instead of being
    recovered — crashing AMBIGUOUS-transition resolution.

    Driven by a REAL `litellm.types.utils.Message`, never a `.thinking` stub:
    a stub is GREEN on the broken pre-fix code (it never probes the gap), which
    is exactly how the original C2 bug shipped. See llm.py TestReasoningContentRecovery.
    """


class TestClassificationNaNConfidence:
    """G6: a ``NaN`` confidence must NOT be silently promoted to ``1.0`` (max
    certainty), which would defeat ``is_below_default_threshold``. ``float('nan')`` is
    what real ``json.loads('{"confidence": NaN}')`` yields, so it is passed to
    the already-parsed ``data`` dict exactly as production would.
    """


class _ClassifiedHarness:
    """`API.converse` with a scripted classifier and a spying fake completion.

    ``plain_calls`` records the system prompt of every per-field extraction
    call (the ones that carry a ``response_format`` and name a field).
    """

    def __init__(self, fsm: dict, intent: str, confidence: float, plain_value="buy"):
        self.fsm = fsm
        self.intent = intent
        self.confidence = confidence
        self.plain_value = plain_value
        self.plain_calls: list[str] = []

    def _completion(self, **kwargs):
        system = kwargs["messages"][0]["content"]
        if kwargs.get("response_format") is not None:
            self.plain_calls.append(system)
            return _fake_response(
                json.dumps(
                    {"field_name": "x", "value": self.plain_value, "confidence": 0.95}
                )
            )
        return _fake_response(json.dumps({"message": "ok", "reasoning": ""}))

    def run(self):
        from fsm_llm.core.definitions import ClassificationResult

        classifier = MagicMock()
        classifier.classify.return_value = ClassificationResult(
            reasoning="r", intent=self.intent, confidence=self.confidence
        )
        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion", side_effect=self._completion
            ),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=["response_format"],
            ),
            patch(
                "fsm_llm.engine.turn.transitions.Classifier", return_value=classifier
            ),
        ):
            api = API.from_definition(self.fsm, model="gpt-4o", api_key="test")
            cid, _ = api.start_conversation()
            api.converse("I would like to buy a phone", cid)
            return api.get_data(cid), api.get_current_state(cid)


class TestClassificationOwnedKeyIsNotPlainExtracted:
    def test_fallback_intent_is_still_stored(self):
        h = _ClassifiedHarness(_classified_fsm(), "browse", 0.1)
        data, state = h.run()
        assert data.get("intent") == "browse"
        assert state == "triage"


_A4_RESULTS_KEY = "classification_results"


# The documented metadata keys are pinned as literals: they are the public
# contract a monitor or debugger reads through get_complete_conversation.
def _a4_metadata(api: API, conv_id: str) -> dict[str, Any]:
    return api.fsm_manager.get_complete_conversation(conv_id)["metadata"]


class TestStep04A4:
    """A4: every classification-extraction result is recorded in full under
    ``context.metadata["classification_results"][field_name]`` and the
    transition-classification record is mirrored to
    ``context.metadata["transition_classification"]``. Both are readable via
    ``get_complete_conversation``, stay out of ``get_data`` and ``context.data``
    (except the back-compat transition key), are JSON-native, and roll back
    with the turn.
    """

    def test_a4_fallback_and_low_confidence_results_are_recorded(self):
        api, conv_id = _a3_api(_a3_extraction_fsm())
        with _ClassifierCapture("browse", 0.95):
            api.converse("just looking", conv_id)
        record = _a4_metadata(api, conv_id)[_A4_RESULTS_KEY]["intent"]
        assert record["intent"] == "browse"
        assert "low_confidence" not in record

        with _ClassifierCapture("buy", 0.2):
            api.converse("maybe buy?", conv_id)
        record = _a4_metadata(api, conv_id)[_A4_RESULTS_KEY]["intent"]
        assert record["intent"] == "buy"
        assert record["low_confidence"] is True
        # The discarded result never became the field value.
        assert api.get_data(conv_id)["intent"] == "browse"
        assert api.get_current_state(conv_id) == "triage"

    def test_a4_rollback_restores_metadata_result(self):
        llm = _mock_llm()
        api = API.from_definition(_a3_extraction_fsm(), llm_interface=llm)
        conv_id, _ = api.start_conversation()
        with _ClassifierCapture("browse", 0.95):
            api.converse("just looking", conv_id)
        prior = _a4_metadata(api, conv_id)[_A4_RESULTS_KEY]

        llm.generate_response.side_effect = RuntimeError("pass 2 down")
        with _ClassifierCapture("buy", 0.9), pytest.raises(FSMError):
            api.converse("buy it now", conv_id)

        assert api.get_current_state(conv_id) == "triage"
        assert _a4_metadata(api, conv_id)[_A4_RESULTS_KEY] == prior
        assert prior["intent"]["intent"] == "browse"

    def test_a4_context_snapshot_drops_secret_shaped_entries_at_every_depth(self):
        """D-031 of plan 8b258a25 (step 80 pins it: a scratch mutant that returned the
        unfiltered copy survived every test): the stored snapshot is filtered with the
        never-truncating data walker, so a secret-looking entry never reaches
        ``metadata``, which ``get_complete_conversation`` and the session file expose."""
        api = API.from_definition(
            _a3_extraction_fsm(context_keys=["topic", "profile", "api_key"]),
            llm_interface=_mock_llm(),
        )
        conv_id, _ = api.start_conversation(
            initial_context={
                "topic": "running shoes",
                "profile": {"name": "Ada", "password": "hunter2hunter2"},
                "api_key": "sk-abcdefghijklmnopqrstuvwxyz123456",
            }
        )
        with _ClassifierCapture("browse", 0.95):
            api.converse("just looking", conv_id)

        record = _a4_metadata(api, conv_id)[_A4_RESULTS_KEY]["intent"]
        assert record["context_snapshot"] == {
            "topic": "running shoes",
            "profile": {"name": "Ada"},
        }

    def test_a4_transition_low_confidence_and_failure_mirrored(self):
        api, conv_id, _ = _api(
            _ambiguous_then_blocked_fsm({"confidence_threshold": 0.9})
        )
        # One patch for both turns: the pipeline caches the classifier.
        with patch("fsm_llm.engine.turn.transitions.Classifier") as mock_cls:
            mock_cls.return_value.classify.side_effect = [
                _classification("a", 0.05),
                ClassificationError("down"),
            ]
            api.converse("maybe a?", conv_id)
            assert _a4_metadata(api, conv_id)[_A4_TRANSITION_KEY]["low_confidence"]
            api.converse("again", conv_id)
        mirrored = _a4_metadata(api, conv_id)[_A4_TRANSITION_KEY]
        assert mirrored == {"error": "down", "fallback": True}

    def test_a4_session_save_restore_unaffected(self, tmp_path):
        from fsm_llm.engine.session import FileSessionStore

        api = API.from_definition(
            _a3_extraction_fsm(),
            llm_interface=_mock_llm(),
            session_store=FileSessionStore(tmp_path),
        )
        conv_id, _ = api.start_conversation()
        with _ClassifierCapture("browse", 0.95):
            api.converse("just looking", conv_id)
        api.save_session(conv_id)

        restored = api.restore_session(conv_id)
        assert restored is not None
        new_conv_id, state = restored
        assert api.get_data(new_conv_id)["intent"] == "browse"
        # Per-turn debug records are not session state; only provenance is.
        assert set(state.metadata) == {"pipeline_extracted"}


def _a5_config(field_name: str) -> ClassificationExtractionConfig:
    return ClassificationExtractionConfig(
        field_name=field_name,
        intents=[
            IntentDefinition(name="buy", description="wants to buy"),
            IntentDefinition(name="browse", description="just looking"),
        ],
        fallback_intent="browse",
        confidence_threshold=0.5,
    )


def _a5_fsm(
    fields: tuple[str, ...] = ("intent",),
    handler_only_keys: list[str] | None = None,
) -> FSMDefinition:
    """``greet`` owns no extraction and always moves to ``triage`` (one
    unconditioned transition, DETERMINISTIC); ``triage`` owns one
    classification field per name in ``fields`` and never leaves (its one
    transition is gated on a key nobody sets), so no second transition runs."""
    states = {
        "greet": State(
            id="greet",
            description="Greet",
            purpose="Say hello",
            response_instructions="Respond",
            transitions=[Transition(target_state="triage", description="Always")],
        ),
        "triage": State(
            id="triage",
            description="Triage",
            purpose="Route the shopper",
            response_instructions="Respond",
            classification_extractions=[_a5_config(f) for f in fields],
            transitions=[
                Transition(
                    target_state="done",
                    description="Never",
                    conditions=[
                        TransitionCondition(
                            description="never set",
                            logic={"==": [{"var": "never_set_flag"}, True]},
                        )
                    ],
                )
            ],
        ),
        "done": State(id="done", description="Done", purpose="End", transitions=[]),
    }
    return FSMDefinition(
        name="a5_fsm",
        description="A5 FSM",
        initial_state="greet",
        states=states,
        handler_only_keys=handler_only_keys or [],
    )


def _a5_self_loop_fsm() -> FSMDefinition:
    """``triage`` owns ``intent``; its only passing transition is an
    unconditioned self-loop (the edge to ``done`` is gated on a key nobody
    sets)."""
    never = TransitionCondition(
        description="never set", logic={"==": [{"var": "never_set_flag"}, True]}
    )
    states = {
        "triage": State(
            id="triage",
            description="Triage",
            purpose="Route the shopper",
            response_instructions="Respond",
            classification_extractions=[_a5_config("intent")],
            transitions=[
                Transition(target_state="triage", description="Again"),
                Transition(
                    target_state="done", description="Never", conditions=[never]
                ),
            ],
        ),
        "done": State(id="done", description="Done", purpose="End", transitions=[]),
    }
    return FSMDefinition(
        name="a5_loop", description="A5 loop", initial_state="triage", states=states
    )


class TestStep05A5:
    """A5: after a transition into a different state, each of that state's
    classification fields that is still unset (absent or None) is classified
    on the same message, one classifier call per field. Self-loops,
    agent-managed FSMs and already-set fields cost no call
    (plan-2026-09-21T203800-8a03483a/D-006); a framework ``result_key`` is
    never classified, a listed ``handler_only_keys`` entry is."""


_TOOL = {"type": "function", "function": {"name": "f"}}
_FAILED_EDGE = {
    "target_state": "end",
    "description": "failed",
    "conditions": [
        {
            "description": "c",
            "requires_context_keys": ["synthesis_result"],
            "logic": {
                "in": [{"var": "synthesis_result.status"}, ["failed", "aborted"]]
            },
        },
    ],
}
_NEVER = {
    "description": "never",
    "logic": {"==": [{"var": "never_set_flag"}, True]},
}
_KIND_STATES = {
    "completion_result": {
        "llm": {"tools": [_TOOL]},
        "transitions": [{"target_state": "end", "description": "go"}],
    },
    "synthesis_result": {
        "synthesize": {"goal": "g", "return_keys": ["k"], "on_failure": "end"},
        "transitions": [_FAILED_EDGE],
    },
}


def _closed_fsm(
    result_key: str, *, after_transition: bool, required: bool = False
) -> dict[str, Any]:
    """State ``a`` classifies two fields: ``intent`` (listed in
    ``handler_only_keys``) and one named like the ``result_key`` of the completion
    or synthesize state ``c``. ``a`` is the initial state, or is entered from
    ``start`` on the first message."""

    def state(sid: str, **spec: Any) -> dict[str, Any]:
        return {"id": sid, "description": "d", "purpose": "p", **spec}

    fields = [
        {**_a5_config(name).model_dump(), "required": required}
        for name in ("intent", result_key)
    ]
    to_c = {"target_state": "c", "description": "never", "conditions": [_NEVER]}
    states = {
        "a": state("a", classification_extractions=fields, transitions=[to_c]),
        "c": state("c", **_KIND_STATES[result_key]),
        "end": state("end"),
    }
    if after_transition:
        states["start"] = state(
            "start", transitions=[{"target_state": "a", "description": "always"}]
        )
    return {
        "name": "closed",
        "description": "d",
        "initial_state": "start" if after_transition else "a",
        "handler_only_keys": ["intent"],
        "states": states,
    }


class TestResultKeyClosedToClassification:
    """D-002 of plan 52ce5464 (option A, approved by the owner): the ``result_key``
    of a completion or synthesize state is written by that kind alone, so no
    classification channel (Pass 1, its retry, after a transition) may write it; a
    listed ``handler_only_keys`` entry stays classifiable on all of them."""
