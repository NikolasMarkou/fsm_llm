"""
Unit tests for the MessagePipeline class.

Tests cover: pipeline creation, get_state resolution, execute_handlers context
management, generate_initial_response, full 2-pass process(), and the
context-key cleaning the extraction commit relies on.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest


def configure_mock_extract_field(mock_llm, mock_data=None):
    """Configure a mock LLM with extract_field support."""
    from fsm_llm.core.definitions import FieldExtractionResponse

    data = mock_data or {}

    def _side_effect(request):
        value = data.get(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=1.0 if value is not None else 0.0,
            reasoning="Mock field extraction",
            is_valid=value is not None,
        )

    mock_llm.extract_field.side_effect = _side_effect
    return mock_llm


import math
from contextlib import contextmanager
from decimal import Decimal
from typing import Any, ClassVar
from unittest.mock import patch

from fsm_llm.context import clean_context_keys
from fsm_llm.context.layout import (
    DataExtractionPromptBuilder,
    ResponseGenerationPromptBuilder,
)
from fsm_llm.core.coerce import coerce_confidence, coerce_float, coerce_int
from fsm_llm.core.definitions import (
    ContextScope,
    FieldExtractionConfig,
    FieldExtractionResponse,
    FSMContext,
    FSMDefinition,
    FSMInstance,
    ResponseGenerationResponse,
    State,
    StateNotFoundError,
    Transition,
)
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.engine.api.conversation import API
from fsm_llm.engine.kinds.conversation.executor import ConversationPass1
from fsm_llm.engine.turn.message_pipeline import MessagePipeline
from fsm_llm.handlers import BaseHandler, HandlerSystem, HandlerTiming
from fsm_llm.llm import LLMInterface
from fsm_llm.llm.providers.embedder import _embedding_vectors
from fsm_llm.logging import logger
from fsm_llm.testing import MockLLM2Interface
from tests.test_fsm_llm.support import _TWO_STATE, _c_log_capture

# ── Helpers ───────────────────────────────────────────────────


def _make_state(state_id, transitions=None, purpose="Test purpose"):
    """Create a minimal State object."""
    return State(
        id=state_id,
        description=f"{state_id} description",
        purpose=purpose,
        transitions=transitions or [],
    )


def _make_fsm_definition(states_dict, initial_state="start"):
    """Create a minimal FSMDefinition from a dict of {id: State}."""
    return FSMDefinition(
        name="test_fsm",
        description="Test FSM for pipeline tests",
        initial_state=initial_state,
        states=states_dict,
    )


def _make_instance(fsm_id="test_fsm", current_state="start", context_data=None):
    """Create a minimal FSMInstance."""
    ctx = FSMContext(data=context_data or {})
    return FSMInstance(
        fsm_id=fsm_id,
        current_state=current_state,
        context=ctx,
    )


def _make_mock_llm():
    """Create a mock LLM interface with default responses."""
    llm = MagicMock(spec=LLMInterface)
    llm.generate_response.return_value = ResponseGenerationResponse(
        message="Hello from mock LLM",
        message_type="response",
        reasoning="mock response",
    )
    configure_mock_extract_field(llm)
    return llm


def _make_pipeline(
    fsm_def=None,
    llm=None,
    handler_system=None,
    handler_error_mode="continue",
):
    """Create a MessagePipeline with defaults wired up."""
    if fsm_def is None:
        fsm_def = _make_fsm_definition(
            {
                "start": _make_state(
                    "start",
                    transitions=[
                        Transition(
                            target_state="end",
                            description="Go to end",
                            priority=100,
                        )
                    ],
                ),
                "end": _make_state("end"),
            }
        )

    if llm is None:
        llm = _make_mock_llm()

    if handler_system is None:
        handler_system = HandlerSystem(handler_error_mode=handler_error_mode)

    # Real prompt builders (they only build strings)
    dep = DataExtractionPromptBuilder()
    rgp = ResponseGenerationPromptBuilder()
    te = TransitionEvaluator()

    def resolver(fsm_id):
        return fsm_def

    return MessagePipeline(
        llm_interface=llm,
        data_extraction_prompt_builder=dep,
        response_generation_prompt_builder=rgp,
        transition_evaluator=te,
        handler_system=handler_system,
        fsm_resolver=resolver,
    )


# ══════════════════════════════════════════════════════════════
# 1. Pipeline creation
# ══════════════════════════════════════════════════════════════


class TestPipelineCreation:
    """Tests for MessagePipeline construction."""

    def test_create_with_all_dependencies(self):
        pipeline = _make_pipeline()
        assert pipeline.llm_interface is not None
        assert pipeline.handler_system is not None
        assert pipeline.fsm_resolver is not None

    def test_stores_prompt_builders(self):
        pipeline = _make_pipeline()
        assert isinstance(
            pipeline.data_extraction_prompt_builder, DataExtractionPromptBuilder
        )
        assert isinstance(
            pipeline.response_generation_prompt_builder, ResponseGenerationPromptBuilder
        )

    def test_stores_transition_evaluator(self):
        pipeline = _make_pipeline()
        assert isinstance(pipeline.transition_evaluator, TransitionEvaluator)


# ══════════════════════════════════════════════════════════════
# 2. get_state()
# ══════════════════════════════════════════════════════════════


class TestGetState:
    """Tests for MessagePipeline.get_state()."""

    def test_resolves_valid_state(self):
        pipeline = _make_pipeline()
        instance = _make_instance()
        state = pipeline.get_state(instance)
        assert state.id == "start"

    def test_resolves_end_state(self):
        pipeline = _make_pipeline()
        instance = _make_instance(current_state="end")
        state = pipeline.get_state(instance)
        assert state.id == "end"

    def test_raises_state_not_found_for_invalid_state(self):
        pipeline = _make_pipeline()
        instance = _make_instance(current_state="nonexistent")
        with pytest.raises(StateNotFoundError, match="nonexistent"):
            pipeline.get_state(instance)

    def test_passes_conversation_id_for_logging(self):
        pipeline = _make_pipeline()
        instance = _make_instance()
        # Should not raise when conversation_id is provided
        state = pipeline.get_state(instance, conversation_id="conv-123")
        assert state.id == "start"

    def test_works_without_conversation_id(self):
        pipeline = _make_pipeline()
        instance = _make_instance()
        state = pipeline.get_state(instance, conversation_id=None)
        assert state.id == "start"


# ══════════════════════════════════════════════════════════════
# 3. execute_handlers()
# ══════════════════════════════════════════════════════════════


class _ContextCapturingHandler(BaseHandler):
    """Handler that records the context it received and returns updates."""

    def __init__(self, name="capturing", result=None):
        super().__init__(name=name, priority=100)
        self._result = result or {}
        self.captured_context = None

    def should_execute(
        self, timing, current_state, target_state, context, updated_keys=None
    ):
        return True

    def execute(self, context):
        self.captured_context = context.copy()
        return self._result.copy()


class TestExecuteHandlers:
    """Tests for MessagePipeline.execute_handlers()."""

    def test_deep_copies_context_before_passing_to_handlers(self):
        """Handler mutations should not affect the original instance context."""
        handler = _ContextCapturingHandler(result={"added_key": "value"})
        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(handler)

        pipeline = _make_pipeline(handler_system=hs)
        instance = _make_instance(context_data={"original": "data"})

        pipeline.execute_handlers(
            instance, HandlerTiming.PRE_PROCESSING, current_state="start"
        )

        # Handler should have seen the original data
        assert handler.captured_context["original"] == "data"

    def test_merges_handler_results_into_instance_context(self):
        handler = _ContextCapturingHandler(result={"new_key": "new_value"})
        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(handler)

        pipeline = _make_pipeline(handler_system=hs)
        instance = _make_instance(context_data={"existing": "data"})

        pipeline.execute_handlers(
            instance, HandlerTiming.PRE_PROCESSING, current_state="start"
        )

        assert instance.context.data["new_key"] == "new_value"
        assert instance.context.data["existing"] == "data"

    def test_none_value_deletes_key_from_context(self):
        """A handler returning None for a key requests deletion."""
        handler = _ContextCapturingHandler(result={"to_delete": None})
        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(handler)

        pipeline = _make_pipeline(handler_system=hs)
        instance = _make_instance(
            context_data={"to_delete": "old_value", "keep": "yes"}
        )

        pipeline.execute_handlers(
            instance, HandlerTiming.PRE_PROCESSING, current_state="start"
        )

        assert "to_delete" not in instance.context.data
        assert instance.context.data["keep"] == "yes"

    def test_none_value_for_nonexistent_key_is_harmless(self):
        handler = _ContextCapturingHandler(result={"nonexistent": None})
        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(handler)

        pipeline = _make_pipeline(handler_system=hs)
        instance = _make_instance()

        # Should not raise
        pipeline.execute_handlers(
            instance, HandlerTiming.PRE_PROCESSING, current_state="start"
        )
        assert "nonexistent" not in instance.context.data

    def test_error_context_merged_before_handler_call(self):
        """error_context dict should be visible to handlers."""
        handler = _ContextCapturingHandler()
        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(handler)

        pipeline = _make_pipeline(handler_system=hs)
        instance = _make_instance(context_data={"base": "data"})

        pipeline.execute_handlers(
            instance,
            HandlerTiming.ERROR,
            current_state="start",
            error_context={"error_type": "TestError", "error_msg": "something failed"},
        )

        assert handler.captured_context["error_type"] == "TestError"
        assert handler.captured_context["error_msg"] == "something failed"
        assert handler.captured_context["base"] == "data"

    def test_handler_exception_swallowed_in_continue_mode(self):
        class FailHandler(BaseHandler):
            def should_execute(self, *args, **kwargs):
                return True

            def execute(self, context):
                raise RuntimeError("handler boom")

        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(FailHandler(name="fail"))

        pipeline = _make_pipeline(handler_system=hs)
        instance = _make_instance()

        # Should not raise
        pipeline.execute_handlers(
            instance, HandlerTiming.PRE_PROCESSING, current_state="start"
        )

    def test_handler_exception_propagated_in_raise_mode(self):
        class FailHandler(BaseHandler):
            def should_execute(self, *args, **kwargs):
                return True

            def execute(self, context):
                raise RuntimeError("handler boom")

        hs = HandlerSystem(handler_error_mode="raise")
        hs.register_handler(FailHandler(name="fail"))

        pipeline = _make_pipeline(handler_system=hs)
        instance = _make_instance()

        with pytest.raises(Exception):
            pipeline.execute_handlers(
                instance, HandlerTiming.PRE_PROCESSING, current_state="start"
            )

    def test_uses_instance_current_state_when_current_state_not_provided(self):
        handler = _ContextCapturingHandler()
        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(handler)

        pipeline = _make_pipeline(handler_system=hs)
        instance = _make_instance(current_state="start")

        pipeline.execute_handlers(instance, HandlerTiming.PRE_PROCESSING)

        # Handler should have been called (indicating current_state was resolved)
        assert handler.captured_context is not None

    def test_passes_updated_keys_to_handler_system(self):
        """updated_keys should be forwarded to handler system."""
        # Use a handler that only fires on specific updated_keys
        h = _ContextCapturingHandler(result={"saw_update": True})

        # Override should_execute to check updated_keys
        def custom_should(
            timing, current_state, target_state, context, updated_keys=None
        ):
            if updated_keys and "user_name" in updated_keys:
                return True
            return False

        h.should_execute = custom_should

        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(h)
        pipeline = _make_pipeline(handler_system=hs)
        instance = _make_instance()

        pipeline.execute_handlers(
            instance,
            HandlerTiming.CONTEXT_UPDATE,
            current_state="start",
            updated_keys={"user_name"},
        )

        assert instance.context.data.get("saw_update") is True


# ══════════════════════════════════════════════════════════════
# 4. generate_initial_response()
# ══════════════════════════════════════════════════════════════


class TestGenerateInitialResponse:
    """Tests for MessagePipeline.generate_initial_response()."""

    def test_calls_llm_generate_response(self):
        llm = _make_mock_llm()
        pipeline = _make_pipeline(llm=llm)
        instance = _make_instance()

        response = pipeline.generate_initial_response(instance, "conv-1")

        assert response == "Hello from mock LLM"
        llm.generate_response.assert_called_once()

    def test_stores_response_on_instance(self):
        llm = _make_mock_llm()
        pipeline = _make_pipeline(llm=llm)
        instance = _make_instance()

        pipeline.generate_initial_response(instance, "conv-1")

        assert instance.last_response_generation is not None
        assert instance.last_response_generation.message == "Hello from mock LLM"

    def test_adds_response_to_conversation_history(self):
        llm = _make_mock_llm()
        pipeline = _make_pipeline(llm=llm)
        instance = _make_instance()

        pipeline.generate_initial_response(instance, "conv-1")

        exchanges = instance.context.conversation.exchanges
        assert len(exchanges) == 1
        assert exchanges[0].get("system") == "Hello from mock LLM"

    def test_returns_response_message_string(self):
        llm = _make_mock_llm()
        llm.generate_response.return_value = ResponseGenerationResponse(
            message="Welcome to the conversation!",
            message_type="response",
        )
        pipeline = _make_pipeline(llm=llm)
        instance = _make_instance()

        result = pipeline.generate_initial_response(instance, "conv-1")

        assert isinstance(result, str)
        assert result == "Welcome to the conversation!"

    def test_raises_state_not_found_for_invalid_instance_state(self):
        pipeline = _make_pipeline()
        instance = _make_instance(current_state="nonexistent")

        with pytest.raises(StateNotFoundError):
            pipeline.generate_initial_response(instance, "conv-1")


def _think_initial_fsm_dict(response_instructions) -> dict:
    """Two-state FSM whose initial state carries the given response_instructions.

    ``""`` models a ReAct-style ``think`` initial state (agent intermediate
    state); ``None`` is the ordinary greeting state used as the control.
    """
    return {
        "name": "think_initial_test",
        "description": "FSM for the greeting Pass-2 skip tests",
        "initial_state": "think",
        "persona": "Test bot",
        "states": {
            "think": {
                "id": "think",
                "description": "Agent think state",
                "purpose": "Decide which tool to call",
                "response_instructions": response_instructions,
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "Never fires",
                        "conditions": [
                            {"description": "Never", "logic": {"==": [1, 2]}}
                        ],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "Terminal state",
                "purpose": "Finish",
                "response_instructions": "Say goodbye",
                "transitions": [],
            },
        },
    }


class TestSilentGreetingLeavesHistoryEmpty:
    """plan-2026-09-30T062855-07ad3f8c/D-028: the greeting of a silent initial
    state appends nothing to history and a spoken greeting is recorded. D-029
    and D-037 (step 16): a ``converse`` turn on a silent state records the
    user exchange only, returns no text and makes no Pass-2 call."""

    def test_silent_initial_state_appends_nothing(self):
        from fsm_llm.engine.api.conversation import API

        api = API(
            fsm_definition=_think_initial_fsm_dict(""), llm_interface=_make_mock_llm()
        )

        conv_id, _ = api.start_conversation({"task": "sum 2 and 3"})

        assert api.get_conversation_history(conv_id) == []

    def test_speaking_initial_state_still_records_its_greeting(self):
        from fsm_llm.engine.api.conversation import API

        api = API(
            fsm_definition=_think_initial_fsm_dict("Greet the user"),
            llm_interface=_make_mock_llm(),
        )

        conv_id, greeting = api.start_conversation()

        assert api.get_conversation_history(conv_id) == [{"system": greeting}]

    def test_converse_on_a_silent_state_appends_the_user_exchange_only(self):
        from fsm_llm.engine.api.conversation import API

        llm = _make_mock_llm()
        api = API(fsm_definition=_think_initial_fsm_dict(""), llm_interface=llm)
        conv_id, _ = api.start_conversation()

        assert api.converse("go", conv_id) == ""

        assert api.get_conversation_history(conv_id) == [{"user": "go"}]
        llm.generate_response.assert_not_called()


class TestGenerateInitialResponseSkipsEmptyInstructions:
    """F-LIVE-01 (plan-2026-09-20-0d9c218e iter-2 step 1): the greeting of a
    silent initial state must say nothing, as the sync and streaming Pass-2
    sites do. Without it, an agent whose initial state is a ``think`` state
    gets one unsuppressed completion whose prose lands in history before any
    tool runs. Plan 07ad3f8c step 16 (D-037): no LLM interface call at all."""

    def test_empty_instructions_make_no_call_and_return_no_text(self):
        from fsm_llm.engine.api.conversation import API

        llm = _make_mock_llm()
        api = API(fsm_definition=_think_initial_fsm_dict(""), llm_interface=llm)

        conv_id, greeting = api.start_conversation()

        assert greeting == ""
        llm.generate_response.assert_not_called()
        assert api.get_conversation_history(conv_id) == []

    def test_none_instructions_still_builds_full_prompt(self):
        from fsm_llm.engine.api.conversation import API

        llm = _make_mock_llm()
        api = API(fsm_definition=_think_initial_fsm_dict(None), llm_interface=llm)

        conv_id, greeting = api.start_conversation()

        assert greeting == "Hello from mock LLM"
        llm.generate_response.assert_called_once()
        request = llm.generate_response.call_args.args[0]
        assert request.system_prompt != "."
        assert "Decide which tool to call" in request.system_prompt
        history = api.get_conversation_history(conv_id)
        assert history[0] == {"system": "Hello from mock LLM"}


# ══════════════════════════════════════════════════════════════
# 5. process() — full 2-pass pipeline
# ══════════════════════════════════════════════════════════════


class TestProcess:
    """Tests for MessagePipeline.process() — the full 2-pass orchestration."""

    def test_returns_response_string(self):
        llm = _make_mock_llm()
        pipeline = _make_pipeline(llm=llm)
        instance = _make_instance()

        result = pipeline.process(instance, "Hello", "conv-1")

        assert isinstance(result, str)
        assert result == "Hello from mock LLM"

    def test_calls_extract_data_then_generate_response(self):
        """Pipeline calls extract_field per field then generate_response."""
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"user_name": "Alice"})
        fsm_def = _make_fsm_definition(
            {
                "start": State(
                    id="start",
                    description="start description",
                    purpose="Test purpose",
                    required_context_keys=["user_name"],
                    transitions=[
                        Transition(
                            target_state="end",
                            description="Go to end",
                            priority=100,
                        )
                    ],
                ),
                "end": _make_state("end"),
            }
        )
        pipeline = _make_pipeline(llm=llm, fsm_def=fsm_def)
        instance = _make_instance()

        pipeline.process(instance, "Hello", "conv-1")

        # Pass 1 calls extract_field, Pass 2 calls generate_response
        assert llm.extract_field.called
        llm.generate_response.assert_called_once()

    def test_pre_processing_handlers_run_before_extraction(self):
        """PRE_PROCESSING handlers should run before data extraction."""
        call_order = []

        class OrderTracker(BaseHandler):
            def __init__(self, label, timing):
                super().__init__(name=label, priority=100)
                self._timing = timing

            def should_execute(self, timing, *args, **kwargs):
                return timing == self._timing

            def execute(self, context):
                call_order.append(self.name)
                return {}

        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(OrderTracker("pre_proc", HandlerTiming.PRE_PROCESSING))
        hs.register_handler(OrderTracker("post_proc", HandlerTiming.POST_PROCESSING))

        llm = _make_mock_llm()
        pipeline = _make_pipeline(llm=llm, handler_system=hs)
        instance = _make_instance()

        pipeline.process(instance, "Hello", "conv-1")

        assert "pre_proc" in call_order
        assert "post_proc" in call_order
        assert call_order.index("pre_proc") < call_order.index("post_proc")

    def test_extracted_data_updates_context(self):
        """Data extracted by LLM should be merged into instance context."""
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"user_name": "Alice"})
        fsm_def = _make_fsm_definition(
            {
                "start": State(
                    id="start",
                    description="start description",
                    purpose="Test purpose",
                    required_context_keys=["user_name"],
                    transitions=[
                        Transition(
                            target_state="end",
                            description="Go to end",
                            priority=100,
                        )
                    ],
                ),
                "end": _make_state("end"),
            }
        )
        pipeline = _make_pipeline(llm=llm, fsm_def=fsm_def)
        instance = _make_instance()

        pipeline.process(instance, "My name is Alice", "conv-1")

        assert instance.context.data.get("user_name") == "Alice"

    def test_stores_extraction_response_on_instance(self):
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"key": "value"})
        fsm_def = _make_fsm_definition(
            {
                "start": State(
                    id="start",
                    description="start description",
                    purpose="Test purpose",
                    required_context_keys=["key"],
                    transitions=[
                        Transition(
                            target_state="end",
                            description="Go to end",
                            priority=100,
                        )
                    ],
                ),
                "end": _make_state("end"),
            }
        )
        pipeline = _make_pipeline(llm=llm, fsm_def=fsm_def)
        instance = _make_instance()

        pipeline.process(instance, "test message", "conv-1")

        assert instance.last_extraction_response is not None

    def test_stores_response_generation_on_instance(self):
        llm = _make_mock_llm()
        pipeline = _make_pipeline(llm=llm)
        instance = _make_instance()

        pipeline.process(instance, "test message", "conv-1")

        assert instance.last_response_generation is not None
        assert instance.last_response_generation.message == "Hello from mock LLM"

    def test_no_extraction_data_skips_context_update(self):
        """When no fields are configured, context should not change."""
        llm = _make_mock_llm()
        pipeline = _make_pipeline(llm=llm)
        instance = _make_instance(context_data={"original": "data"})

        pipeline.process(instance, "Hello", "conv-1")

        # Original data should be preserved, no new keys added
        # (internal keys like _previous_state may not be added if no transition)
        assert instance.context.data.get("original") == "data"

    def test_process_with_terminal_state_no_transition(self):
        """In a terminal state (no transitions), no transition should occur."""
        llm = _make_mock_llm()
        pipeline = _make_pipeline(llm=llm)
        instance = _make_instance(current_state="end")

        result = pipeline.process(instance, "Hello", "conv-1")

        assert isinstance(result, str)
        assert instance.current_state == "end"  # Stays in terminal state

    def test_process_response_added_to_conversation(self):
        llm = _make_mock_llm()
        pipeline = _make_pipeline(llm=llm)
        instance = _make_instance()

        pipeline.process(instance, "Hello", "conv-1")

        exchanges = instance.context.conversation.exchanges
        assert any("system" in e for e in exchanges)


class TestProcessPass2FailureIsAtomic:
    """H2: a Pass-2 (response-generation) failure must not leave a half-applied
    turn. Pass 1 may commit a transition + extracted data; if Pass 2 raises,
    the caller-visible state must be restored to pre-turn so a retry evaluates
    against the state the user was actually responded from. See decisions.md D-012.
    """

    def _transition_fsm(self):
        from fsm_llm.core.definitions import TransitionCondition

        return _make_fsm_definition(
            {
                "start": State(
                    id="start",
                    description="start description",
                    purpose="Collect the name",
                    required_context_keys=["user_name"],
                    transitions=[
                        Transition(
                            target_state="end",
                            description="name captured",
                            priority=100,
                            conditions=[
                                TransitionCondition(
                                    description="user_name present",
                                    requires_context_keys=["user_name"],
                                )
                            ],
                        )
                    ],
                ),
                "end": _make_state("end"),
            }
        )

    def test_pass2_failure_reverts_transition_and_extraction(self):
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"user_name": "Alice"})
        # Pass 2 blows up AFTER Pass 1 has committed the transition + extraction.
        llm.generate_response.side_effect = RuntimeError("pass-2 boom")

        pipeline = _make_pipeline(llm=llm, fsm_def=self._transition_fsm())
        instance = _make_instance()

        # The exception must propagate to the caller.
        with pytest.raises(RuntimeError, match="pass-2 boom"):
            pipeline.process(instance, "My name is Alice", "conv-1")

        # ...but the turn must be atomic: state and context reverted to pre-turn.
        assert instance.current_state == "start", (
            "Pass-2 failure left the Pass-1 transition committed"
        )
        assert "user_name" not in instance.context.data, (
            "Pass-2 failure left the Pass-1 extraction committed"
        )

    def test_pass2_failure_with_no_transition_leaves_state_intact(self):
        """No-transition / no-extraction turn: the restore is a correct no-op."""
        llm = _make_mock_llm()
        llm.generate_response.side_effect = RuntimeError("pass-2 boom")

        pipeline = _make_pipeline(llm=llm)  # no required_context_keys, no extraction
        instance = _make_instance(
            current_state="end", context_data={"original": "data"}
        )

        with pytest.raises(RuntimeError, match="pass-2 boom"):
            pipeline.process(instance, "Hello", "conv-1")

        assert instance.current_state == "end"
        assert instance.context.data.get("original") == "data"

    def test_pass2_failure_reverts_working_memory_and_metadata(self):
        """H2 completeness (D-013): `context.working_memory` and `context.metadata`
        are separate handler-mutable fields; a Pass-2 failure must revert them too,
        not just current_state + context.data. A handler that writes a working-memory
        buffer value and a metadata key during the turn must see both rolled back
        when Pass 2 raises."""
        from fsm_llm.memory import WorkingMemory

        instance = _make_instance()
        instance.context.working_memory = WorkingMemory()
        # Pre-turn baselines: neither the buffer value nor the metadata key exist.
        assert instance.context.working_memory.get("scratch", "turn_key") is None
        assert "turn_meta" not in instance.context.metadata

        captured = instance  # closure ref for the mutating handler

        class _WmMetaMutatingHandler(BaseHandler):
            """Writes the two separate FSMContext fields directly (the delta
            mechanism only reaches context.data)."""

            def __init__(self):
                super().__init__(name="wm_meta_mutator", priority=100)

            def should_execute(
                self, timing, current_state, target_state, context, updated_keys=None
            ):
                return True

            def execute(self, context):
                captured.context.working_memory.set("scratch", "turn_key", "turn_value")
                captured.context.metadata["turn_meta"] = "turn_value"
                return {}

        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(_WmMetaMutatingHandler())

        llm = _make_mock_llm()
        llm.generate_response.side_effect = RuntimeError("pass-2 boom")
        pipeline = _make_pipeline(llm=llm, handler_system=hs)

        with pytest.raises(RuntimeError, match="pass-2 boom"):
            pipeline.process(instance, "Hello", "conv-1")

        # The handler ran (mutated the live fields), but the Pass-2 failure must
        # have restored the pre-turn snapshot of BOTH fields.
        assert instance.context.working_memory.get("scratch", "turn_key") is None, (
            "Pass-2 failure left the working_memory mutation committed"
        )
        assert "turn_meta" not in instance.context.metadata, (
            "Pass-2 failure left the metadata mutation committed"
        )

    # -- 8525c797 D-002: an interrupt rolls the whole turn back, like a cancel --------

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
    def test_an_interrupt_in_pass2_reverts_transition_and_extraction(self, interrupt):
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"user_name": "Alice"})
        llm.generate_response.side_effect = interrupt()

        pipeline = _make_pipeline(llm=llm, fsm_def=self._transition_fsm())
        instance = _make_instance()

        # The interrupt is the exact type that was raised: never wrapped or swallowed.
        with pytest.raises(interrupt):
            pipeline.process(instance, "My name is Alice", "conv-1")

        assert instance.current_state == "start", (
            "an interrupt in Pass 2 left the Pass-1 transition committed"
        )
        assert "user_name" not in instance.context.data, (
            "an interrupt in Pass 2 left the Pass-1 extraction committed"
        )

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
    async def test_an_interrupt_in_async_pass2_reverts_transition_and_extraction(
        self, interrupt
    ):
        class _Interrupting(MockLLM2Interface):
            async def agenerate_response(self, request):
                raise interrupt()

        llm = _Interrupting(extraction_data={"user_name": "Alice"})
        pipeline = _make_pipeline(llm=llm, fsm_def=self._transition_fsm())
        instance = _make_instance()

        # Caught inside the coroutine: an interrupt that left the task would leave the loop.
        with pytest.raises(interrupt):
            await pipeline.aprocess(instance, "My name is Alice", "conv-1")

        assert instance.current_state == "start"
        assert "user_name" not in instance.context.data

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
    def test_an_interrupt_in_post_processing_reverts_pass_1_too(self, interrupt):
        class _Interrupting(BaseHandler):
            def __init__(self):
                super().__init__(name="interrupting", priority=100)

            def should_execute(
                self, timing, current_state, target_state, context, updated_keys=None
            ):
                return timing is HandlerTiming.POST_PROCESSING

            def execute(self, context):
                raise interrupt()

        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(_Interrupting())
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"user_name": "Alice"})
        pipeline = _make_pipeline(
            llm=llm, fsm_def=self._transition_fsm(), handler_system=hs
        )
        instance = _make_instance()

        with pytest.raises(interrupt):
            pipeline.process(instance, "My name is Alice", "conv-1")

        assert instance.current_state == "start"
        assert "user_name" not in instance.context.data

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
    def test_a_rolled_back_turn_keeps_the_previous_turns_records(self, interrupt):
        """The three introspection records are part of what a turn rolls back: a failed
        turn must not leave its own extraction, transition decision or reply visible."""
        from fsm_llm.core.definitions import (
            ClassificationResult,
            DataExtractionResponse,
        )

        prior = {
            "last_extraction_response": DataExtractionResponse(
                extracted_data={"old": 1}, confidence=0.5
            ),
            "last_transition_decision": ClassificationResult(
                reasoning="old", intent="stay", confidence=0.5
            ),
            "last_response_generation": ResponseGenerationResponse(
                message="old reply", message_type="response", reasoning="old"
            ),
        }
        instance = _make_instance()
        for name, record in prior.items():
            setattr(instance, name, record)

        class _Overwriting(BaseHandler):
            """Stands in for what Pass 1 and Pass 2 do: replace the three records."""

            def __init__(self):
                super().__init__(name="overwriting", priority=100)

            def should_execute(
                self, timing, current_state, target_state, context, updated_keys=None
            ):
                return timing is HandlerTiming.POST_PROCESSING

            def execute(self, context):
                instance.last_extraction_response = DataExtractionResponse(
                    extracted_data={"new": 2}, confidence=0.9
                )
                instance.last_transition_decision = ClassificationResult(
                    reasoning="new", intent="go", confidence=0.9
                )
                instance.last_response_generation = ResponseGenerationResponse(
                    message="new reply", message_type="response", reasoning="new"
                )
                return {}

        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(_Overwriting())
        llm = _make_mock_llm()
        llm.generate_response.side_effect = interrupt()
        pipeline = _make_pipeline(llm=llm, handler_system=hs)

        with pytest.raises(interrupt):
            pipeline.process(instance, "Hello", "conv-1")

        for name, record in prior.items():
            assert getattr(instance, name) is record, (
                f"a rolled back turn left its own {name} behind"
            )


class TestProcessStreamPass2FailureIsAtomic:
    """NC2: the H2 turn-atomicity contract must hold for the STREAMING path too.
    `process_stream` runs Pass 1 fully (may commit a transition + extracted data),
    then streams Pass 2. A mid-stream Pass-2 failure must restore the pre-turn
    in-memory instance state (current_state / context.data / working_memory /
    metadata) so a retry evaluates against the state the user was actually
    responded from — byte-for-byte the same guarantee `process()` gives. See
    decisions.md D-004 (mirrors H2/D-012/D-013).
    """

    def _transition_fsm(self):
        from fsm_llm.core.definitions import TransitionCondition

        return _make_fsm_definition(
            {
                "start": State(
                    id="start",
                    description="start description",
                    purpose="Collect the name",
                    required_context_keys=["user_name"],
                    transitions=[
                        Transition(
                            target_state="end",
                            description="name captured",
                            priority=100,
                            conditions=[
                                TransitionCondition(
                                    description="user_name present",
                                    requires_context_keys=["user_name"],
                                )
                            ],
                        )
                    ],
                ),
                "end": _make_state("end"),
            }
        )

    def test_stream_pass2_failure_reverts_transition_and_extraction(self):
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"user_name": "Alice"})
        # Streaming Pass 2 blows up mid-stream, AFTER Pass 1 committed the
        # deterministic start -> end transition and the user_name extraction.
        llm.generate_response_stream.side_effect = RuntimeError("stream boom")

        pipeline = _make_pipeline(llm=llm, fsm_def=self._transition_fsm())
        instance = _make_instance()

        # Consuming the generator must surface the mid-stream exception.
        with pytest.raises(RuntimeError, match="stream boom"):
            list(pipeline.process_stream(instance, "My name is Alice", "conv-1"))

        # ...and the turn must be atomic: state + context reverted to pre-turn.
        assert instance.current_state == "start", (
            "Streaming Pass-2 failure left the Pass-1 transition committed"
        )
        assert "user_name" not in instance.context.data, (
            "Streaming Pass-2 failure left the Pass-1 extraction committed"
        )

    def test_stream_pass2_failure_reverts_working_memory_and_metadata(self):
        """NC2 completeness (mirrors D-013): a mid-stream Pass-2 failure must also
        revert the two separate handler-mutable FSMContext fields — working_memory
        and metadata — not just current_state + context.data."""
        from fsm_llm.memory import WorkingMemory

        instance = _make_instance()
        instance.context.working_memory = WorkingMemory()
        assert instance.context.working_memory.get("scratch", "turn_key") is None
        assert "turn_meta" not in instance.context.metadata

        captured = instance

        class _WmMetaMutatingHandler(BaseHandler):
            def __init__(self):
                super().__init__(name="wm_meta_mutator", priority=100)

            def should_execute(
                self, timing, current_state, target_state, context, updated_keys=None
            ):
                return True

            def execute(self, context):
                captured.context.working_memory.set("scratch", "turn_key", "turn_value")
                captured.context.metadata["turn_meta"] = "turn_value"
                return {}

        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(_WmMetaMutatingHandler())

        llm = _make_mock_llm()
        llm.generate_response_stream.side_effect = RuntimeError("stream boom")
        pipeline = _make_pipeline(llm=llm, handler_system=hs)

        with pytest.raises(RuntimeError, match="stream boom"):
            list(pipeline.process_stream(instance, "Hello", "conv-1"))

        assert instance.context.working_memory.get("scratch", "turn_key") is None, (
            "Streaming Pass-2 failure left the working_memory mutation committed"
        )
        assert "turn_meta" not in instance.context.metadata, (
            "Streaming Pass-2 failure left the metadata mutation committed"
        )

    def test_process_stream_rollback_after_partial_yield(self):
        """NC2 TRUE mid-stream case (reviewer C3): the streaming LLM YIELDS a few
        chunks (already delivered to the consumer) and THEN raises. The rollback
        must still fire — a chunk cannot be un-yielded, but current_state /
        context.data / working_memory / metadata must all revert to pre-turn.

        The sibling tests above force the failure with ``side_effect =
        RuntimeError``, which raises when ``generate_response_stream`` is *called*
        — i.e. BEFORE any chunk is produced. This one exercises the harder path
        the plan's atomicity claim actually rests on: the exception surfaces from
        INSIDE ``_stream_response_generation_pass``'s ``for chunk in ...: yield``
        loop, after real chunks were emitted, and must propagate through
        ``process_stream``'s ``except Exception`` guard.
        """
        from fsm_llm.memory import WorkingMemory

        instance = _make_instance()
        instance.context.working_memory = WorkingMemory()
        captured = instance

        class _WmMetaMutatingHandler(BaseHandler):
            def __init__(self):
                super().__init__(name="wm_meta_mutator", priority=100)

            def should_execute(
                self, timing, current_state, target_state, context, updated_keys=None
            ):
                return True

            def execute(self, context):
                captured.context.working_memory.set("scratch", "turn_key", "turn_value")
                captured.context.metadata["turn_meta"] = "turn_value"
                return {}

        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(_WmMetaMutatingHandler())

        def _yield_then_raise(_request):
            # Deliver real chunks to the consumer, THEN drop the backend stream.
            yield "Hel"
            yield "lo, Al"
            yield "ice"
            raise RuntimeError("backend dropped mid-stream")

        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"user_name": "Alice"})
        llm.generate_response_stream.side_effect = _yield_then_raise

        pipeline = _make_pipeline(
            llm=llm, fsm_def=self._transition_fsm(), handler_system=hs
        )

        delivered: list[str] = []
        with pytest.raises(RuntimeError, match="backend dropped mid-stream"):
            for chunk in pipeline.process_stream(
                instance, "My name is Alice", "conv-1"
            ):
                delivered.append(chunk)

        # The consumer really did see the partial reply before the drop...
        assert delivered == ["Hel", "lo, Al", "ice"], (
            "Chunks were not delivered to the consumer before the mid-stream raise"
        )

        # ...yet the turn is atomic: all four handler-mutable fields reverted.
        assert instance.current_state == "start", (
            "Mid-stream Pass-2 failure left the Pass-1 transition committed"
        )
        assert "user_name" not in instance.context.data, (
            "Mid-stream Pass-2 failure left the Pass-1 extraction committed"
        )
        assert instance.context.working_memory.get("scratch", "turn_key") is None, (
            "Mid-stream Pass-2 failure left the working_memory mutation committed"
        )
        assert "turn_meta" not in instance.context.metadata, (
            "Mid-stream Pass-2 failure left the metadata mutation committed"
        )

    # -- 8525c797 D-002 and D-010: interrupts and the stream's reply record ----------

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
    def test_stream_interrupt_after_chunks_reverts_the_whole_turn(self, interrupt):
        def _yield_then_interrupt(_request):
            yield "Hel"
            raise interrupt()

        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"user_name": "Alice"})
        llm.generate_response_stream.side_effect = _yield_then_interrupt
        pipeline = _make_pipeline(llm=llm, fsm_def=self._transition_fsm())
        instance = _make_instance()

        delivered: list[str] = []
        with pytest.raises(interrupt):
            for chunk in pipeline.process_stream(
                instance, "My name is Alice", "conv-1"
            ):
                delivered.append(chunk)

        assert delivered == ["Hel"]
        assert instance.current_state == "start"
        assert "user_name" not in instance.context.data
        # No partial reply is kept for an interrupt.
        assert not any("system" in e for e in instance.context.conversation.exchanges)

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
    async def test_async_stream_interrupt_reverts_the_whole_turn(self, interrupt):
        class _Interrupting(MockLLM2Interface):
            async def agenerate_response_stream(self, request):
                yield "Hel"
                raise interrupt()

        llm = _Interrupting(extraction_data={"user_name": "Alice"})
        pipeline = _make_pipeline(llm=llm, fsm_def=self._transition_fsm())
        instance = _make_instance()

        delivered: list[str] = []
        with pytest.raises(interrupt):
            async for chunk in pipeline.aprocess_stream(
                instance, "My name is Alice", "conv-1"
            ):
                delivered.append(chunk)

        assert delivered == ["Hel"]
        assert instance.current_state == "start"
        assert "user_name" not in instance.context.data

    def test_a_stream_turn_does_not_leave_the_previous_reply_as_its_own(self):
        """A stream has no response object: the record is cleared at the start of the turn
        and stays `None`, instead of showing the reply of an earlier non-stream turn."""
        llm = _make_mock_llm()
        llm.generate_response_stream.side_effect = lambda _request: iter(["str", "eam"])
        pipeline = _make_pipeline(llm=llm, fsm_def=self._transition_fsm())
        instance = _make_instance()
        instance.last_response_generation = ResponseGenerationResponse(
            message="previous reply", message_type="response", reasoning="old"
        )

        assert "".join(pipeline.process_stream(instance, "Hi", "conv-1")) == "stream"

        assert instance.last_response_generation is None

    def test_a_rolled_back_stream_turn_restores_the_previous_reply_record(self):
        llm = _make_mock_llm()
        llm.generate_response_stream.side_effect = RuntimeError("stream boom")
        pipeline = _make_pipeline(llm=llm, fsm_def=self._transition_fsm())
        instance = _make_instance()
        previous = ResponseGenerationResponse(
            message="previous reply", message_type="response", reasoning="old"
        )
        instance.last_response_generation = previous

        with pytest.raises(RuntimeError, match="stream boom"):
            list(pipeline.process_stream(instance, "Hi", "conv-1"))

        assert instance.last_response_generation is previous


class TestIntrospectionRecordsBelongToTheTurn:
    """`last_transition_decision` and `last_response_generation` describe the LAST
    turn: a silent state runs no Pass 2 and a BLOCKED turn runs no classifier, so the
    records of an earlier turn must not stay visible beside a cleared
    `transition_classification` (plan d8354ea3, A5). The rollback rows above and
    `test_a_rolled_back_stream_turn_restores_the_previous_reply_record` keep the
    prior records on a failed turn: the clear sits after the snapshot."""

    @staticmethod
    def _fsm() -> dict:
        def state(sid, reply, transitions):
            data = {
                "id": sid,
                "description": sid,
                "purpose": sid,
                "transitions": transitions,
            }
            # an empty string is a silent state; an absent key is not
            data["response_instructions"] = reply
            return data

        def edge(target, priority=100, gated=False):
            data = {
                "target_state": target,
                "description": f"to {target}",
                "priority": priority,
            }
            if gated:
                data["conditions"] = [
                    {
                        "description": "go is set",
                        "requires_context_keys": ["go"],
                        "logic": {"==": [{"var": "go"}, True]},
                    }
                ]
            return data

        return {
            "name": "Records",
            "description": "records of the last turn",
            "version": "4.1",
            "initial_state": "hub",
            "states": {
                "hub": state("hub", "Reply.", [edge("billing"), edge("support")]),
                # silent, and every edge gated: a turn here is BLOCKED
                "billing": state(
                    "billing",
                    "",
                    [edge("done", gated=True), edge("support", 200, gated=True)],
                ),
                "support": state("support", "Reply.", []),
                "done": state("done", "Bye.", []),
            },
        }

    @contextmanager
    def _api_in_the_silent_state(self):
        """Yield `(api, conversation_id, instance)` after an AMBIGUOUS turn from the
        speaking `hub` into the silent `billing`, with both records standing."""
        from unittest.mock import AsyncMock

        from fsm_llm.core.definitions import ClassificationResult

        result = ClassificationResult(reasoning="r", intent="billing", confidence=0.95)
        classifier = MagicMock()
        classifier.classify.return_value = result
        classifier.aclassify = AsyncMock(return_value=result)
        with patch(
            "fsm_llm.engine.turn.transitions.Classifier", return_value=classifier
        ):
            api = API.from_definition(
                self._fsm(), llm_interface=MockLLM2Interface(response_text="spoken")
            )
            conv_id, _ = api.start_conversation()
            instance = api.fsm_manager.instances[conv_id]
            assert api.converse("hello", conv_id) == ""
            assert api.get_current_state(conv_id) == "billing"
            assert instance.last_transition_decision.intent == "billing"
            # the earlier reply, as a pre-fix silent turn left it standing
            instance.last_response_generation = ResponseGenerationResponse(
                message="earlier reply", message_type="response", reasoning="old"
            )
            yield api, conv_id, instance

    def test_a_silent_blocked_sync_turn_clears_both_records(self):
        with self._api_in_the_silent_state() as (api, conv_id, instance):
            assert api.converse("anything", conv_id) == ""
            assert api.get_current_state(conv_id) == "billing"
            assert instance.last_transition_decision is None
            assert instance.last_response_generation is None
            complete = api.fsm_manager.get_complete_conversation(conv_id)
            assert complete["last_transition_decision"] is None
            assert complete["last_response_generation"] is None

    def test_a_silent_blocked_async_turn_clears_both_records(self):
        import asyncio

        with self._api_in_the_silent_state() as (api, conv_id, instance):
            assert asyncio.run(api.aconverse("anything", conv_id)) == ""
            assert api.get_current_state(conv_id) == "billing"
            assert instance.last_transition_decision is None
            assert instance.last_response_generation is None

    def test_a_silent_blocked_stream_turn_clears_the_transition_decision(self):
        with self._api_in_the_silent_state() as (api, conv_id, instance):
            assert list(api.converse_stream("anything", conv_id)) == []
            assert api.get_current_state(conv_id) == "billing"
            assert instance.last_transition_decision is None
            assert instance.last_response_generation is None

    def test_a_speaking_turn_still_reports_its_own_reply(self):
        with self._api_in_the_silent_state() as (api, conv_id, instance):
            api.fsm_manager.instances[conv_id].context.data["go"] = True
            assert api.converse("anything", conv_id) == "spoken"
            assert api.get_current_state(conv_id) == "done"
            assert instance.last_response_generation.message == "spoken"
            assert instance.last_transition_decision is None

    @staticmethod
    def _arm_failing_pre_transition(api, instance) -> None:
        """A critical PRE_TRANSITION handler: it raises in Pass 1, which sits outside
        the two restore arms of the turn driver (D-002 of plan 089d0ec7). `go` opens the
        edge of the silent `billing`, so the handler fires on the next turn."""

        def boom(context):
            raise RuntimeError("pre-transition boom")

        api.register_handler(
            api.create_handler("boom")
            .at(HandlerTiming.PRE_TRANSITION)
            .critical()
            .do(boom)
        )
        instance.context.data["go"] = True

    def _assert_the_earlier_records_stand(self, instance, decision, reply) -> None:
        assert instance.last_transition_decision is decision
        assert instance.last_response_generation is reply

    def test_a_pass_one_failure_keeps_both_records_sync(self):
        """A5, review W1: Pass 1 raising an Exception left the two records cleared at
        the turn start wiped; the failed turn must leave the previous turn's."""
        with self._api_in_the_silent_state() as (api, conv_id, instance):
            decision = instance.last_transition_decision
            reply = instance.last_response_generation
            assert decision is not None and reply is not None
            self._arm_failing_pre_transition(api, instance)
            with pytest.raises(Exception, match="pre-transition boom"):
                api.converse("anything", conv_id)
            self._assert_the_earlier_records_stand(instance, decision, reply)

    def test_a_pass_one_failure_keeps_both_records_async(self):
        import asyncio

        with self._api_in_the_silent_state() as (api, conv_id, instance):
            decision = instance.last_transition_decision
            reply = instance.last_response_generation
            self._arm_failing_pre_transition(api, instance)
            with pytest.raises(Exception, match="pre-transition boom"):
                asyncio.run(api.aconverse("anything", conv_id))
            self._assert_the_earlier_records_stand(instance, decision, reply)

    def test_a_pass_one_failure_keeps_both_records_stream(self):
        with self._api_in_the_silent_state() as (api, conv_id, instance):
            decision = instance.last_transition_decision
            reply = instance.last_response_generation
            self._arm_failing_pre_transition(api, instance)
            with pytest.raises(Exception, match="pre-transition boom"):
                list(api.converse_stream("anything", conv_id))
            self._assert_the_earlier_records_stand(instance, decision, reply)

    def test_a_pass_one_failure_keeps_the_committed_pass_one_data(self):
        """The fix restores the two records only: the data Pass 1 committed before
        the failure stays (TestPreTransitionContextUpdateRollback pins the scoped
        rule), so the restore is not the whole snapshot."""
        with self._api_in_the_silent_state() as (api, conv_id, instance):
            instance.context.data["marker"] = "kept"
            self._arm_failing_pre_transition(api, instance)
            with pytest.raises(Exception, match="pre-transition boom"):
                api.converse("anything", conv_id)
            assert instance.context.data["marker"] == "kept"


# ══════════════════════════════════════════════════════════════
# 6. clean_context_keys()
# ══════════════════════════════════════════════════════════════


class TestCleanEmptyContextKeys:
    """Tests for ``context.clean_context_keys``, which the pipeline calls directly."""

    def test_drops_internal_keys(self):
        """The pipeline's extraction commit goes through clean_context_keys."""
        data = {"user_name": "Alice", "_internal": "hidden"}
        result = clean_context_keys(data, "conv-1")
        # Internal keys should be removed
        assert "_internal" not in result
        assert result["user_name"] == "Alice"

    def test_removes_none_values_by_default(self):
        data = {"name": "Alice", "age": None}
        result = clean_context_keys(data, "conv-1")
        assert "age" not in result
        assert result["name"] == "Alice"

    def test_preserves_none_when_disabled(self):
        data = {"name": "Alice", "age": None}
        result = clean_context_keys(data, "conv-1", remove_none_values=False)
        assert result["age"] is None

    def test_removes_internal_prefix_keys(self):
        data = {
            "user_data": "keep",
            "_private": "remove",
            "system_info": "remove",
            "internal_state": "remove",
            "__dunder": "remove",
        }
        result = clean_context_keys(data, "conv-1")
        assert "user_data" in result
        assert "_private" not in result
        assert "system_info" not in result
        assert "internal_state" not in result
        assert "__dunder" not in result

    def test_removes_empty_string_keys(self):
        data = {"": "empty_key_value", "valid": "data"}
        result = clean_context_keys(data, "conv-1")
        assert "" not in result
        assert result["valid"] == "data"

    def test_preserves_empty_lists_and_strings(self):
        """Empty lists and empty string values are semantically meaningful."""
        data = {"allergies": [], "note": "", "name": "Alice"}
        result = clean_context_keys(data, "conv-1")
        assert result["allergies"] == []
        assert result["note"] == ""
        assert result["name"] == "Alice"


# ══════════════════════════════════════════════════════════════
# Context Scope Tests
# ══════════════════════════════════════════════════════════════


class TestApplyContextScope:
    """Tests for _apply_context_scope static method."""

    def test_no_scope_returns_full_context(self):
        """When context_scope is None, all context is returned."""
        state = _make_state("start")
        context = {"name": "Alice", "email": "alice@test.com", "age": 30}
        result = MessagePipeline._apply_context_scope(context, state, "conv-1")
        assert result == context

    def test_scope_filters_to_read_keys(self):
        state = _make_state("start")
        state.context_scope = ContextScope(read_keys=["name", "email"])
        context = {"name": "Alice", "email": "alice@test.com", "age": 30}
        result = MessagePipeline._apply_context_scope(context, state, "conv-1")
        assert result == {"name": "Alice", "email": "alice@test.com"}

    def test_scope_missing_keys_ignored(self):
        state = _make_state("start")
        state.context_scope = ContextScope(read_keys=["name", "missing_key"])
        context = {"name": "Alice", "age": 30}
        result = MessagePipeline._apply_context_scope(context, state, "conv-1")
        assert result == {"name": "Alice"}

    def test_scope_empty_read_keys_returns_all(self):
        state = _make_state("start")
        state.context_scope = ContextScope(read_keys=[])
        context = {"name": "Alice"}
        result = MessagePipeline._apply_context_scope(context, state, "conv-1")
        assert result == context

    def test_scope_no_read_keys_in_dict_returns_all(self):
        state = _make_state("start")
        state.context_scope = ContextScope(write_keys=["output"])
        context = {"name": "Alice"}
        result = MessagePipeline._apply_context_scope(context, state, "conv-1")
        assert result == context

    def test_scope_with_response_generation(self):
        """Integration: verify context_scope is respected during response gen."""
        llm = _make_mock_llm()
        state = _make_state("start")
        state.context_scope = ContextScope(read_keys=["visible_key"])
        fsm_def = _make_fsm_definition({"start": state})
        pipeline = _make_pipeline(llm=llm, fsm_def=fsm_def)
        instance = _make_instance(
            context_data={"visible_key": "show", "hidden_key": "hide"}
        )

        pipeline.process(instance, "test", "conv-1")

        # Verify the Pass-2 prompt (the only context channel) is scoped
        gen_call = llm.generate_response.call_args
        request = gen_call[0][0] if gen_call[0] else gen_call.kwargs.get("request")
        assert "visible_key" in request.system_prompt
        assert "hidden_key" not in request.system_prompt
        assert "hide" not in request.system_prompt

    @staticmethod
    def _scope_notes(read_keys: list[str]) -> list[str]:
        """The DEBUG lines a scoped Pass 2 writes about keys it could not find (D6)."""
        state = _make_state("start")
        state.context_scope = ContextScope(read_keys=read_keys)
        pipeline = _make_pipeline(
            llm=_make_mock_llm(), fsm_def=_make_fsm_definition({"start": state})
        )
        instance = _make_instance(context_data={"visible_key": "show"})
        with _c_log_capture() as messages:
            pipeline.process(instance, "test", "conv-1")
        return [m for m in messages if "requested keys" in m]

    def test_a_scope_whose_keys_are_all_present_logs_no_missing_key_line(self):
        """The refused-corrections channel is scoped only when it holds something: an empty
        one used to log every read key as missing on every turn of such a state."""
        assert self._scope_notes(["visible_key"]) == []

    def test_a_key_that_is_really_missing_is_still_logged_once(self):
        (note,) = self._scope_notes(["visible_key", "absent_key"])
        assert "['absent_key']" in note


class TestContextScopeInFSMDefinition:
    """Test that context_scope works in FSM JSON definitions."""

    def test_state_accepts_context_scope(self):
        state = State(
            id="test",
            description="Test state",
            purpose="Testing",
            context_scope={"read_keys": ["name"], "write_keys": ["output"]},
        )
        assert state.context_scope == ContextScope(
            read_keys=["name"], write_keys=["output"]
        )

    def test_state_context_scope_none_by_default(self):
        state = State(
            id="test",
            description="Test state",
            purpose="Testing",
        )
        assert state.context_scope is None

    def test_fsm_definition_with_scoped_states(self):
        """Full FSM definition with context_scope parses correctly."""
        fsm_dict = {
            "name": "test",
            "description": "Test FSM",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "Start state",
                    "purpose": "Collect name",
                    "context_scope": {
                        "read_keys": ["greeting"],
                        "write_keys": ["name"],
                    },
                    "transitions": [],
                }
            },
        }
        fsm_def = FSMDefinition(**fsm_dict)
        assert fsm_def.states["start"].context_scope.read_keys == ["greeting"]


# ══════════════════════════════════════════════════════════════
# Additive bulk extraction (DECISION plan_2026-05-30_26c9510a/D-001 [STALE])
# ══════════════════════════════════════════════════════════════


def _mock_bulk_extract_data(extracted: dict):
    """Build a MagicMock ``extract_bulk_data`` returning a bulk-extraction
    response.

    Post-D-015 (Step D dedup): the turn pipeline (engine/turn/) now calls
    ``self.llm_interface.extract_bulk_data(request)`` through the public
    ``LLMInterface`` ABC surface instead of reaching into
    ``LiteLLMInterface._make_llm_call`` directly, so these tests mock at the
    new call site.
    """
    from fsm_llm.core.definitions import DataExtractionResponse

    return MagicMock(
        return_value=DataExtractionResponse(extracted_data=extracted, confidence=0.9)
    )


class TestAdditiveBulkExtraction:
    """A field named only in extraction_instructions (not in
    required_context_keys / transition conditions) must still be extracted
    via an additive bulk pass — covering the ~50% multi-field drop."""

    def _state_with_instruction_only_field(self):
        # policyholder_name has a config (required key); policy_number is
        # mentioned ONLY in extraction_instructions → no per-field config.
        return State(
            id="start",
            description="claim intake",
            purpose="collect claim info",
            required_context_keys=["policyholder_name"],
            extraction_instructions=(
                "Extract the policyholder_name and the policy_number."
            ),
            transitions=[],
        )

    def test_instruction_only_field_is_extracted(self):
        state = self._state_with_instruction_only_field()
        fsm_def = _make_fsm_definition({"start": state})
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"policyholder_name": "David Wilson"})
        llm.extract_bulk_data = _mock_bulk_extract_data(
            {"policy_number": "GS-2024-88431"}
        )

        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance(current_state="start")

        resp = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "...", "conv-1"
        )

        # Per-field config field captured AND instruction-only field merged in.
        assert resp.extracted_data.get("policyholder_name") == "David Wilson"
        assert resp.extracted_data.get("policy_number") == "GS-2024-88431"

    def test_bulk_does_not_overwrite_extracted_field(self):
        state = self._state_with_instruction_only_field()
        fsm_def = _make_fsm_definition({"start": state})
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"policyholder_name": "David Wilson"})
        # Bulk tries to clobber the per-field value — must be ignored.
        llm.extract_bulk_data = _mock_bulk_extract_data(
            {"policyholder_name": "WRONG", "policy_number": "GS-1"}
        )

        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance(current_state="start")

        resp = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "...", "conv-1"
        )

        assert resp.extracted_data["policyholder_name"] == "David Wilson"
        assert resp.extracted_data["policy_number"] == "GS-1"

    def test_bulk_does_not_overwrite_handler_set_context(self):
        state = self._state_with_instruction_only_field()
        fsm_def = _make_fsm_definition({"start": state})
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"policyholder_name": "David Wilson"})
        llm.extract_bulk_data = _mock_bulk_extract_data({"policy_number": "BULK"})

        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        # policy_number already set (e.g. by a handler) → bulk must not touch it.
        instance = _make_instance(
            current_state="start", context_data={"policy_number": "PRESET"}
        )

        resp = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "...", "conv-1"
        )

        assert resp.extracted_data.get("policy_number") != "BULK"

    def test_no_bulk_call_without_extraction_instructions(self):
        # No extraction_instructions → additive bulk pass must not fire.
        state = State(
            id="start",
            description="d",
            purpose="p",
            required_context_keys=["policyholder_name"],
            transitions=[],
        )
        fsm_def = _make_fsm_definition({"start": state})
        llm = _make_mock_llm()
        configure_mock_extract_field(llm, {"policyholder_name": "David Wilson"})
        llm.extract_bulk_data = _mock_bulk_extract_data(
            {"policy_number": "SHOULD_NOT_APPEAR"}
        )

        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance(current_state="start")

        resp = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "...", "conv-1"
        )

        assert "policy_number" not in resp.extracted_data
        llm.extract_bulk_data.assert_not_called()

    def test_overlong_user_message_degrades_to_empty_dict(self):
        """Regression (review-iter-1 concern 1 / D-017): BulkExtractionRequest
        carries a pydantic max_length=10000 on user_message. Construction used
        to happen OUTSIDE the try: block, so an over-length message raised
        ValidationError out of the function instead of degrading to {} like
        every other failure mode here. Must not raise."""
        state = self._state_with_instruction_only_field()
        fsm_def = _make_fsm_definition({"start": state})
        llm = _make_mock_llm()
        llm.extract_bulk_data = _mock_bulk_extract_data({"policy_number": "X"})

        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance(current_state="start")

        overlong_message = "y" * 10001

        result = ConversationPass1(pipeline)._bulk_extract_from_instructions(
            instance, overlong_message, state, "conv-1"
        )

        assert result == {}
        llm.extract_bulk_data.assert_not_called()


class TestFieldTypeCoercionRejectsWrongTypes:
    """T6 / D-018: `list`/`dict` coercers must fail loudly like their 4 siblings.

    Both used to end in a bare `return v`, so a wrong-typed value passed through
    unconverted, the call site's `except (ValueError, TypeError, JSONDecodeError)`
    never fired, and the field was recorded `is_valid=True` with a wrong-typed value
    written into FSM context. Every assertion below drives the real
    `_validate_field_extraction` seam, never a coercer in isolation.
    """

    @staticmethod
    def _validate(field_type: str, value):
        """Drive the real validation seam the pipeline uses for every extracted field."""
        return ConversationPass1._validate_field_extraction(
            FieldExtractionResponse(
                field_name="items",
                value=value,
                confidence=1.0,
                reasoning="r",
                is_valid=True,
            ),
            FieldExtractionConfig(
                field_name="items",
                field_type=field_type,
                extraction_instructions="extract the items",
                confidence_threshold=0.0,
            ),
        )

    # --- the defect: wrong-typed input must be marked invalid, not accepted ---

    @pytest.mark.parametrize("bad", [5, 3.5, {"a": 1}, (1, 2), object()])
    def test_list_field_rejects_wrong_typed_values(self, bad):
        resp = self._validate("list", bad)
        assert resp.is_valid is False
        assert resp.validation_error
        assert "list" in resp.validation_error

    @pytest.mark.parametrize("bad", [5, 3.5, [1, 2], (1, 2), object()])
    def test_dict_field_rejects_wrong_typed_values(self, bad):
        resp = self._validate("dict", bad)
        assert resp.is_valid is False
        assert resp.validation_error
        assert "dict" in resp.validation_error

    def test_json_string_of_the_wrong_shape_is_still_rejected(self):
        """Pre-existing behavior, pinned: a parsed str of the wrong shape already raised."""
        assert self._validate("list", '{"a": 1}').is_valid is False
        assert self._validate("dict", "[1, 2]").is_valid is False

    def test_malformed_json_string_is_rejected(self):
        """JSONDecodeError is caught by the same already-wired except tuple."""
        assert self._validate("list", "[1, 2").is_valid is False

    # --- non-regression: valid inputs still coerce exactly as before ---

    def test_list_passthrough_and_json_parse_still_work(self):
        assert self._validate("list", [1, 2]).value == [1, 2]
        assert self._validate("list", "[1, 2]").value == [1, 2]

    def test_dict_passthrough_and_json_parse_still_work(self):
        assert self._validate("dict", {"a": 1}).value == {"a": 1}
        assert self._validate("dict", '{"a": 1}').value == {"a": 1}

    def test_none_never_reaches_the_coercer(self):
        """The call site returns early on a None value, so raising cannot break it."""
        resp = self._validate("list", None)
        assert resp.is_valid is True
        assert resp.value is None

    @pytest.mark.parametrize(
        ("field_type", "value", "expected"),
        [
            ("int", "5", 5),
            ("float", "2.5", 2.5),
            ("str", 5, "5"),
            ("bool", "yes", True),
            ("any", {"anything": 1}, {"anything": 1}),
        ],
    )
    def test_sibling_coercers_are_unchanged(self, field_type, value, expected):
        resp = self._validate(field_type, value)
        assert resp.is_valid is True
        assert resp.value == expected

    def test_str_and_bool_reject_containers_but_stay_total_for_scalars(self):
        """SUPERSEDED (plan-2026-09-19T175721-21cd7f8e/D-002): this used to pin
        that str()/bool() are total, so a dict/list "coerced" to a repr string or
        True and was stored (LV-01). Containers now fail like int/float; scalars
        still coerce."""
        for field_type in ("str", "bool"):
            for bad in ([1, 2], {"blue": "blue"}, {}, []):
                resp = self._validate(field_type, bad)
                assert resp.is_valid is False
                assert field_type in (resp.validation_error or "")
        assert self._validate("str", 5).value == "5"
        assert self._validate("str", 2.5).value == "2.5"
        assert self._validate("bool", 1).value is True
        assert self._validate("bool", "no").value is False

    def test_int_and_float_already_failed_loudly(self):
        """The shape T6 brings list/dict into line with. Pinned as the reference."""
        assert self._validate("int", "abc").is_valid is False
        assert self._validate("float", {"a": 1}).is_valid is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ══════════════════════════════════════════════════════════════
# Plan 07ad3f8c step 4: Pass-1 prompts for a turn with no user message
# ══════════════════════════════════════════════════════════════


def _research_fsm(read_keys=None, required=None):
    """Initial ``start`` and a bulk-extracting second state ``research``."""
    research = State(
        id="research",
        description="research step",
        purpose="Work out the findings",
        required_context_keys=required,
        extraction_instructions="Extract the findings and the next_action.",
        context_scope=ContextScope(read_keys=read_keys) if read_keys else None,
        transitions=[],
    )
    start = _make_state(
        "start",
        transitions=[
            Transition(target_state="research", description="go", priority=100)
        ],
    )
    return _make_fsm_definition({"start": start, "research": research}), research


class _RecordingBulk:
    """``extract_bulk_data`` stand-in that keeps every request."""

    def __init__(self, extracted=None):
        from fsm_llm.core.definitions import DataExtractionResponse

        self.requests = []
        self._response = DataExtractionResponse(
            extracted_data=extracted or {}, confidence=0.9
        )

    def __call__(self, request):
        self.requests.append(request)
        return self._response


class TestBulkPromptWithoutUserMessage:
    """``_bulk_extract_from_instructions(instance, None, ...)`` builds its
    prompt from the scoped, security-filtered context."""

    def _run(self, context_data, *, read_keys=None, exchanges=None, message=None):
        fsm_def, research = _research_fsm(read_keys=read_keys)
        llm = _make_mock_llm()
        llm.extract_bulk_data = _RecordingBulk({"findings": "42"})
        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance(current_state="research", context_data=context_data)
        for role, text in exchanges or []:
            if role == "user":
                instance.context.conversation.add_user_message(text)
            else:
                instance.context.conversation.add_system_message(text)
        result = ConversationPass1(pipeline)._bulk_extract_from_instructions(
            instance, message, research, "conv-1"
        )
        (request,) = llm.extract_bulk_data.requests
        return request, result

    def test_prompt_has_no_user_message_line_and_no_continue(self):
        request, result = self._run({"task": "sum 2 and 3"})
        prompt = request.system_prompt
        assert "User message" not in prompt
        assert "user's message" not in prompt
        assert "Continue" not in prompt
        assert result == {"findings": "42"}

    def test_prompt_says_what_to_extract_from_and_carries_the_context(self):
        request, _ = self._run(
            {"task": "sum 2 and 3"},
            exchanges=[("user", "use whole numbers"), ("system", "Understood.")],
        )
        prompt = request.system_prompt
        assert prompt.startswith(
            "Extract information from the current context and the recent "
            "conversation below.\n\nInstructions: Extract the findings and "
            "the next_action.\n\nThere is no user message."
        )
        assert "<current_context>" in prompt
        assert "sum 2 and 3" in prompt
        assert "use whole numbers" in prompt
        assert "present in the context or the conversation above" in prompt

    def test_request_carries_none_not_an_empty_string(self):
        request, _ = self._run({"task": "sum 2 and 3"})
        assert request.user_message is None

    def test_forbidden_and_internal_keys_never_reach_the_prompt(self):
        request, _ = self._run(
            {
                "task": "sum 2 and 3",
                "api_key": "sk-live-abcdef0123456789abcdef",
                "db_password": "hunter2",
                "_approval_granted": {"tool": "wire_money"},
                "system_secret_note": "sys-only",
                "internal_trace": "int-only",
                "account": {"token": "tok-nested-9f8e7d6c5b4a", "owner": "bo"},
            }
        )
        prompt = request.system_prompt
        assert "sum 2 and 3" in prompt
        assert '"owner": "bo"' in prompt
        for leaked in (
            "sk-live-abcdef0123456789abcdef",
            "hunter2",
            "_approval_granted",
            "wire_money",
            "sys-only",
            "int-only",
            "tok-nested-9f8e7d6c5b4a",
        ):
            assert leaked not in prompt

    def test_read_keys_scope_is_honoured(self):
        request, _ = self._run(
            {"task": "sum 2 and 3", "salary": 90210, "notes": "private-notes"},
            read_keys=["task"],
        )
        prompt = request.system_prompt
        assert "sum 2 and 3" in prompt
        assert "salary" not in prompt
        assert "90210" not in prompt
        assert "private-notes" not in prompt

    def test_read_keys_cannot_expose_a_secret(self):
        request, _ = self._run(
            {"task": "t", "password": "hunter2"}, read_keys=["task", "password"]
        )
        assert "hunter2" not in request.system_prompt

    def test_no_context_and_no_history_still_builds_a_prompt(self):
        request, _ = self._run({})
        assert "(no context available)" in request.system_prompt

    def test_message_prompt_is_byte_identical(self):
        request, _ = self._run({"task": "hidden from a message prompt"}, message="hi")
        assert request.system_prompt == (
            "Extract information from the user's message.\n\n"
            "Instructions: Extract the findings and the next_action.\n\n"
            "User message: hi\n\n"
            'Respond with JSON: {"extracted_data": {"key": "value", ...}, '
            '"confidence": 0.95, "reasoning": "..."}\n\n'
            "Only include keys for information actually present in the "
            "user's message. Use descriptive snake_case key names."
        )
        assert request.user_message == "hi"

    def test_empty_string_message_keeps_the_message_prompt(self):
        request, _ = self._run({"task": "t"}, message="")
        assert "User message: \n\n" in request.system_prompt
        assert "<current_context>" not in request.system_prompt


class TestFieldExtractionWithoutUserMessage:
    """``_execute_field_extractions`` with ``None`` sends the context-only
    prompt and an empty string on the request."""

    def test_request_and_prompt(self):
        fsm_def, _ = _research_fsm()
        llm = _make_mock_llm()
        requests = []

        def _extract(request):
            requests.append(request)
            return FieldExtractionResponse(
                field_name=request.field_name, value="done", confidence=1.0
            )

        llm.extract_field.side_effect = _extract
        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance(
            current_state="research",
            context_data={"task": "sum 2 and 3", "password": "hunter2"},
        )
        config = FieldExtractionConfig(
            field_name="next_action",
            field_type="str",
            extraction_instructions="Extract the next action.",
        )

        results = ConversationPass1(pipeline)._execute_field_extractions(
            instance, None, [config], "conv-1"
        )

        assert [r.value for r in results] == ["done"]
        (request,) = requests
        assert request.user_message is None
        assert "User message" not in request.system_prompt
        assert "Continue" not in request.system_prompt
        assert "sum 2 and 3" in request.system_prompt
        assert "hunter2" not in request.system_prompt


class TestValueDigestIsStable:
    """The provenance digest of a context value (step 80 pins it: a scratch mutant that cut
    it to 15 characters survived every test). Digests are persisted by ``save_session`` and
    compared by equality after ``restore_session``, so the recipe is a wire format: the first
    16 hex characters of the sha256 of the sorted-key JSON, or of ``repr`` when the value has
    no JSON form."""

    def test_the_recipe_is_the_documented_one(self):
        import hashlib

        from fsm_llm.engine.kinds.records import _value_digest

        value = {"b": [1, "x"], "a": None}
        payload = '{"a": null, "b": [1, "x"]}'
        expected = hashlib.sha256(payload.encode()).hexdigest()[:16]
        assert _value_digest(value) == expected
        assert len(expected) == 16

    def test_key_order_does_not_change_it(self):
        from fsm_llm.engine.kinds.records import _value_digest

        assert _value_digest({"a": 1, "b": 2}) == _value_digest({"b": 2, "a": 1})

    def test_a_value_with_no_json_form_digests_its_repr(self):
        import hashlib

        from fsm_llm.engine.kinds.records import _value_digest

        value = {1: "a", "b": 2}  # keys that cannot be sorted
        assert (
            _value_digest(value)
            == hashlib.sha256(repr(value).encode()).hexdigest()[:16]
        )


class TestNoCorrectionWithoutUserMessage:
    """A correction is something a user message asks for: a message-free
    turn neither overwrites a set key nor reports a rejected correction."""

    def _setup(self, *, with_provenance):
        from fsm_llm.engine.kinds.records import _record_provenance

        fsm_def, _ = _research_fsm(required=["findings"])
        llm = _make_mock_llm()
        llm.extract_bulk_data = _RecordingBulk({"findings": "navy"})
        pipeline = _make_pipeline(fsm_def=fsm_def, llm=llm)
        instance = _make_instance(
            current_state="research", context_data={"findings": "red"}
        )
        if with_provenance:
            _record_provenance(instance, {"findings": "red"})
        return pipeline, instance

    def test_message_turn_reports_a_grounded_rejected_correction(self):
        pipeline, instance = self._setup(with_provenance=False)
        resp = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "make it navy", "c"
        )
        assert resp.rejected_corrections == {"findings": "navy"}

    def test_no_message_produces_no_rejected_correction(self):
        pipeline, instance = self._setup(with_provenance=False)
        resp = ConversationPass1(pipeline)._execute_data_extraction(instance, None, "c")
        assert resp.rejected_corrections == {}
        assert "findings" not in resp.extracted_data

    def test_message_turn_corrects_a_pipeline_extracted_value(self):
        pipeline, instance = self._setup(with_provenance=True)
        resp = ConversationPass1(pipeline)._execute_data_extraction(
            instance, "make it navy", "c"
        )
        assert resp.extracted_data == {"findings": "navy"}

    def test_no_message_does_not_overwrite_a_pipeline_extracted_value(self):
        pipeline, instance = self._setup(with_provenance=True)
        resp = ConversationPass1(pipeline)._execute_data_extraction(instance, None, "c")
        assert resp.extracted_data == {}
        assert resp.rejected_corrections == {}

    def test_no_message_still_fills_an_unset_key(self):
        pipeline, instance = self._setup(with_provenance=False)
        instance.context.data.pop("findings")
        configure_mock_extract_field(pipeline.llm_interface, {})
        resp = ConversationPass1(pipeline)._execute_data_extraction(instance, None, "c")
        assert resp.extracted_data == {"findings": "navy"}


# ══════════════════════════════════════════════════════════════
# An over-cap prompt is a typed error that names what to shrink
# (plan 0068b055, D-002)
# ══════════════════════════════════════════════════════════════


def _cap_fsm(*, extraction_instructions=None, max_message_length=None):
    """start (replies, may bulk-extract) -> done; ``max_message_length`` is not
    part of the definition, the caller passes it to the API."""
    start = {
        "id": "start",
        "description": "start",
        "purpose": "talk",
        "response_instructions": "Reply briefly.",
        "transitions": [
            {
                "target_state": "done",
                "description": "when the user says bye",
                "priority": 100,
                "conditions": [
                    {
                        "description": "bye is set",
                        "requires_context_keys": ["bye"],
                        "logic": {"==": [{"var": "bye"}, True]},
                    }
                ],
            }
        ],
    }
    if extraction_instructions:
        start["extraction_instructions"] = extraction_instructions
    return {
        "name": "CapBot",
        "description": "prompt cap",
        "initial_state": "start",
        "states": {
            "start": start,
            "done": {
                "id": "done",
                "description": "done",
                "purpose": "wrap up",
                "response_instructions": "Say goodbye.",
            },
        },
    }


class TestPromptTooLargeError:
    def _api(self, fsm, **kwargs):
        from fsm_llm import API
        from fsm_llm.testing import MockLLM2Interface

        llm = MockLLM2Interface()
        return API.from_definition(fsm, llm_interface=llm, **kwargs), llm

    def test_oversized_context_value_names_key_and_cap(self):
        from fsm_llm.core.definitions import FSMError, LLMResponseError

        api, _ = self._api(_cap_fsm())
        conv, _ = api.start_conversation()
        api.update_context(conv, {"big_notes": "x" * 40000})
        with pytest.raises(FSMError) as info:
            api.converse("hello", conv)
        text = str(info.value)
        chain = []
        exc = info.value
        while exc is not None:
            chain.append(exc)
            exc = exc.__cause__ or exc.__context__
        assert "big_notes" in text and "30000" in text
        assert any(isinstance(c, LLMResponseError) for c in chain)
        assert "validation error" not in text.lower()
        assert "pydantic" not in text.lower()

    def test_oversized_message_names_max_message_length(self):
        from fsm_llm.core.definitions import FSMError

        api, _ = self._api(_cap_fsm(), max_message_length=50000)
        conv, _ = api.start_conversation()
        with pytest.raises(FSMError) as info:
            api.converse("y" * 12000, conv)
        text = str(info.value)
        assert "max_message_length" in text and "10000" in text
        assert "validation error" not in text.lower()

    def test_bulk_site_warning_names_the_key(self):
        from loguru import logger

        from fsm_llm.engine.kinds.conversation.bulk import _BulkFailed

        state = State(
            id="start",
            description="start",
            purpose="collect",
            extraction_instructions="Extract the notes.",
            transitions=[],
        )
        pipeline = _make_pipeline(fsm_def=_make_fsm_definition({"start": state}))
        instance = _make_instance(context_data={"big_notes": "x" * 40000})
        records: list[str] = []
        sink = logger.add(lambda m: records.append(m.record["message"]))
        logger.enable("fsm_llm")
        try:
            # A message-free turn builds the bulk prompt from the context.
            result = ConversationPass1(pipeline)._bulk_extract_from_instructions(
                instance, None, state, "conv-1"
            )
        finally:
            logger.disable("fsm_llm")
            logger.remove(sink)
        assert isinstance(result, _BulkFailed)  # the soft site stays soft
        warned = [r for r in records if "Bulk extraction fallback failed" in r]
        assert warned and "big_notes" in warned[0] and "30000" in warned[0]

    def test_failed_turn_rolls_back_and_next_turn_works(self):
        from fsm_llm.core.definitions import FSMError

        api, _ = self._api(_cap_fsm())
        conv, _ = api.start_conversation()
        before_history = list(api.get_conversation_history(conv))
        api.update_context(conv, {"big_notes": "x" * 40000})
        with pytest.raises(FSMError):
            api.converse("hello", conv)
        assert api.get_current_state(conv) == "start"
        assert api.get_conversation_history(conv) == before_history
        api.update_context(conv, {"big_notes": "small"})
        assert api.converse("hello again", conv)

    def test_prompt_under_cap_is_unchanged(self):
        api, llm = self._api(_cap_fsm())
        conv, _ = api.start_conversation()
        value = "z" * 20000
        api.update_context(conv, {"big_notes": value})
        api.converse("hello", conv)
        prompts = [r.system_prompt for kind, r in llm.call_history]
        assert any(value in p for p in prompts)

    def test_internal_and_secret_keys_are_never_named(self):
        from fsm_llm.core.definitions import LLMResponseError, ResponseGenerationRequest

        # The helper is reached directly: update_context refuses these keys.
        with pytest.raises(LLMResponseError) as info:
            ResponseGenerationRequest.checked(
                prompt_context={
                    "_hidden_blob": "h" * 40000,
                    "api_key": "k" * 40000,
                    "big_notes": "x" * 35000,
                    "other": "o" * 100,
                },
                system_prompt="p" * 40000,
                user_message="hi",
            )
        text = str(info.value)
        assert "big_notes (35000 characters)" in text
        assert "_hidden_blob" not in text and "api_key" not in text
        assert "x" * 50 not in text and "k" * 50 not in text

    # -- step 12.3: interaction pins (steps 1+2, 1+3) and the no-keys wording --

    def test_bare_system_key_is_named_while_system_x_and_secrets_are_not(self):
        """PIN (steps 1 and 2): a bare ``system`` entry is public and reaches
        the prompt, so the step-1 error names it; ``system_x`` (internal
        prefix) never reaches a prompt and a secret-looking key is never named."""
        from fsm_llm.core.definitions import FSMError, LLMResponseError

        api, _ = self._api(_cap_fsm())
        conv, _ = api.start_conversation()
        api.update_context(conv, {"system": "s" * 40000})
        with pytest.raises(FSMError) as info:
            api.converse("hello", conv)
        assert "system (40000 characters)" in str(info.value)

        # A 40,000-char ``system_x`` is kept out of every prompt: no error.
        api2, _ = self._api(_cap_fsm())
        conv2, _ = api2.start_conversation()
        api2.update_context(conv2, {"system_x": "s" * 40000})
        assert api2.converse("hello", conv2)

        # And through the helper, a prompt that is over the cap for another
        # reason never names ``system_x`` or a secret-looking key.
        with pytest.raises(LLMResponseError) as direct:
            from fsm_llm.core.definitions import ResponseGenerationRequest

            ResponseGenerationRequest.checked(
                prompt_context={
                    "system_x": "s" * 40000,
                    "api_key": "k" * 40000,
                    "system": "s" * 35000,
                },
                system_prompt="p" * 40000,
                user_message="hi",
            )
        text = str(direct.value)
        assert "system (35000 characters)" in text
        assert "system_x" not in text and "api_key" not in text

    def test_over_cap_prompt_with_a_larger_history_window_raises_the_typed_error(
        self,
    ):
        """PIN (steps 1 and 3): with ``max_history_size=20`` the cap still
        applies and the step-1 error is the one raised. The overflow comes from
        the 40,000-char ``big_notes`` context entry, not from the wider history
        window (the history holds no long message), so this pins that a larger
        window changes neither the cap nor the error, not a history overflow."""
        from fsm_llm.core.definitions import FSMError, LLMResponseError

        api, _ = self._api(_cap_fsm(), max_history_size=20)
        conv, _ = api.start_conversation()
        api.update_context(conv, {"big_notes": "x" * 40000})
        with pytest.raises(FSMError) as info:
            api.converse("hello", conv)
        text = str(info.value)
        assert "big_notes" in text and "30000" in text
        assert "validation error" not in text.lower()
        exc, chain = info.value, []
        while exc is not None:
            chain.append(exc)
            exc = exc.__cause__ or exc.__context__
        assert any(isinstance(c, LLMResponseError) for c in chain)

    def test_no_keys_named_gives_site_neutral_advice(self):
        """A call with no ``prompt_context`` (a workflow prompt, a long user
        message folded into the prompt) names no entries, so the advice about
        context entries is not given."""
        from fsm_llm.core.definitions import LLMResponseError, ResponseGenerationRequest

        with pytest.raises(LLMResponseError) as info:
            ResponseGenerationRequest.checked(
                system_prompt="p" * 40000, user_message="hi"
            )
        text = str(info.value)
        assert "the system prompt is 40000 characters" in text and "30000" in text
        assert "shorten the prompt or the history" in text
        assert "context_scope" not in text and "shrink or remove" not in text
        assert "largest context entries" not in text

    def test_keys_named_keeps_the_context_entry_advice(self):
        from fsm_llm.core.definitions import LLMResponseError, ResponseGenerationRequest

        with pytest.raises(LLMResponseError) as info:
            ResponseGenerationRequest.checked(
                prompt_context={"big_notes": "x" * 35000},
                system_prompt="p" * 40000,
                user_message="hi",
            )
        text = str(info.value)
        assert "big_notes (35000 characters)" in text
        assert "shrink or remove them, scope the state with" in text
        assert "context_scope read_keys, or shorten the history" in text

    def test_user_message_branch_wording_is_unchanged(self):
        from fsm_llm.core.definitions import LLMResponseError, ResponseGenerationRequest

        with pytest.raises(LLMResponseError) as info:
            ResponseGenerationRequest.checked(
                prompt_context={"big_notes": "x" * 100},
                system_prompt="p",
                user_message="m" * 12000,
            )
        text = str(info.value)
        assert "the user message is 12000 characters" in text
        assert "send a shorter message" in text
        assert "context_scope" not in text


class TestSeededTimestampFormats:
    """F-AF-23 (D-006): the formats of the seeded timestamp keys, as the docs
    state them. A pin: the stored values are kept, not changed."""

    def test_conversation_start_is_naive_local_iso_and_not_persisted(self, tmp_path):
        import time
        from datetime import datetime

        from fsm_llm import API, FileSessionStore
        from fsm_llm.testing import MockLLM2Interface

        store = FileSessionStore(tmp_path)
        api = API.from_definition(
            _cap_fsm(), llm_interface=MockLLM2Interface(), session_store=store
        )
        wall_before = datetime.now()
        epoch_before = time.time()
        conv, _ = api.start_conversation()
        wall_after = datetime.now()
        epoch_after = time.time()

        fsm_conv_id = api.conversation_stacks[conv][0].conversation_id
        data = api.fsm_manager.instances[fsm_conv_id].context.data

        # `_conversation_start`: ISO text, no UTC offset, local wall clock.
        start = data["_conversation_start"]
        assert isinstance(start, str)
        parsed = datetime.fromisoformat(start)
        assert parsed.tzinfo is None
        assert wall_before <= parsed <= wall_after
        # `_timestamp`: epoch seconds (a float), the same instant, never updated.
        assert isinstance(data["_timestamp"], float)
        assert epoch_before <= data["_timestamp"] <= epoch_after
        assert abs(parsed.timestamp() - data["_timestamp"]) < 1.0

        # `_transition_timestamp`: epoch seconds, set when the state changes.
        assert "_transition_timestamp" not in data
        api.update_context(conv, {"bye": True})
        transition_before = time.time()
        api.converse("bye", conv)
        transition_after = time.time()
        assert api.get_current_state(conv) == "done"
        stamp = data["_transition_timestamp"]
        assert isinstance(stamp, float)
        assert transition_before <= stamp <= transition_after
        assert data["_timestamp"] <= epoch_after <= stamp

        # None of the three is persisted: a saved session carries no `_` key.
        api.save_session(conv)
        saved = store.load(conv)
        assert saved is not None
        for key in ("_conversation_start", "_timestamp", "_transition_timestamp"):
            assert key not in saved.context_data


class TestDecisionAnchorsArePlacedAndQualified:
    _PLAN = "plan-2026-09-19T175721-21cd7f8e"

    @pytest.mark.parametrize(
        ("module", "decision"),
        [
            ("fsm_llm.engine.kinds.conversation.fields", "D-016"),
            ("fsm_llm.core.verify.structure", "D-011"),
        ],
    )
    def test_qualified_anchor_present(self, module, decision):
        import importlib
        import inspect

        src = inspect.getsource(importlib.import_module(module))
        assert f"# DECISION {self._PLAN}/{decision}" in src


class TestEmptyContainerIsSetForNonAgentFsms:
    def test_a_seeded_empty_list_makes_no_per_field_extraction_call(self):
        """GUARD: a non-agent FSM keeps the existing skip-if-set behaviour, an
        empty list counts as set (D-046 changes only agent-managed FSMs)."""
        import json
        from unittest.mock import patch

        from fsm_llm import API
        from tests.test_fsm_llm.support import _correction_fsm, _fake_response

        fsm = _correction_fsm()
        fsm["states"]["profile"]["field_extractions"] = [
            {
                "field_name": "favorite_color",
                "field_type": "list",
                "extraction_instructions": "the colors",
                "required": True,
            }
        ]
        prompts: list[str] = []

        def completion(**kwargs):
            prompts.append(kwargs["messages"][0]["content"])
            if '"extracted_data"' in prompts[-1]:
                return _fake_response(
                    json.dumps({"extracted_data": {}, "confidence": 0.9})
                )
            if kwargs.get("response_format") is not None:
                return _fake_response(
                    json.dumps({"field_name": "x", "value": None, "confidence": 0.0})
                )
            return _fake_response(json.dumps({"message": "ok", "reasoning": ""}))

        with (
            patch("fsm_llm.llm.providers.litellm.completion", side_effect=completion),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=["response_format"],
            ),
        ):
            api = API.from_definition(fsm, model="gpt-4o", api_key="test")
            cid, _ = api.start_conversation({"favorite_color": []})
            prompts.clear()
            api.converse("hello", cid)
        asked = [p for p in prompts if "Extract the field 'favorite_color'" in p]
        assert asked == []


class _RecordingLLM(LLMInterface):
    """A custom interface that records every Pass-2 request it is sent."""

    def __init__(self) -> None:
        self.requests: list[Any] = []
        self.stream_requests: list[Any] = []

    def generate_response(self, request):
        from fsm_llm.core.definitions import ResponseGenerationResponse

        self.requests.append(request)
        return ResponseGenerationResponse(message="real reply")

    def generate_response_stream(self, request):
        self.stream_requests.append(request)
        yield "real reply"


def _step11_fsm(initial_instructions: str) -> FSMDefinition:
    """``start`` moves unconditionally to ``think`` (empty instructions)."""
    states = {
        "start": State(
            id="start",
            description="Start",
            purpose="Start",
            response_instructions=initial_instructions,
            transitions=[Transition(target_state="think", description="Always")],
        ),
        "think": State(
            id="think",
            description="Think",
            purpose="Think",
            response_instructions="",
            transitions=[Transition(target_state="end", description="Done")],
        ),
        "end": State(id="end", description="End", purpose="End", transitions=[]),
    }
    return FSMDefinition(
        name="step11",
        description="Silent-state sites",
        initial_state="start",
        states=states,
    )


def _step11_request(**overrides: Any) -> Any:
    from fsm_llm.core.definitions import ResponseGenerationRequest

    fields: dict[str, Any] = {"system_prompt": "A real prompt", "user_message": "hi"}
    fields.update(overrides)
    return ResponseGenerationRequest(**fields)


class TestSilentStateMakesNoInterfaceCall:
    def test_silent_greeting_makes_no_call_and_returns_no_text(self):
        llm = _RecordingLLM()
        api = API.from_definition(_step11_fsm(""), llm_interface=llm)
        conv_id, greeting = api.start_conversation()
        assert greeting == ""
        assert llm.requests == []
        assert api.get_conversation_history(conv_id) == []

    def test_silent_sync_turn_makes_no_call_and_returns_no_text(self):
        llm = _RecordingLLM()
        api = API.from_definition(_step11_fsm("Greet"), llm_interface=llm)
        conv_id, greeting = api.start_conversation()
        assert greeting == "real reply"
        assert api.converse("go", conv_id) == ""
        assert api.get_current_state(conv_id) == "think"
        assert len(llm.requests) == 1
        assert api.get_conversation_history(conv_id) == [
            {"system": "real reply"},
            {"user": "go"},
        ]

    def test_silent_stream_turn_makes_no_call_and_yields_nothing(self):
        llm = _RecordingLLM()
        api = API.from_definition(_step11_fsm("Greet"), llm_interface=llm)
        conv_id, _ = api.start_conversation()
        assert list(api.converse_stream("go", conv_id)) == []
        assert api.get_current_state(conv_id) == "think"
        assert len(llm.requests) == 1
        assert llm.stream_requests == []
        assert api.get_conversation_history(conv_id) == [
            {"system": "real reply"},
            {"user": "go"},
        ]

    def test_request_has_no_skip_field(self):
        from fsm_llm.core.definitions import ResponseGenerationRequest

        assert "skip_generation" not in ResponseGenerationRequest.model_fields
        # The model refuses unknown keywords (07ad3f8c/D-044): an old caller's
        # flag fails loudly instead of being dropped.
        with pytest.raises(ValueError, match="skip_generation"):
            _step11_request(skip_generation=True)

    def test_dot_system_prompt_is_an_ordinary_prompt(self):
        from fsm_llm.llm import LiteLLMInterface

        reply = MagicMock()
        reply.choices = [MagicMock()]
        reply.choices[0].message.content = '{"message": "Hello", "reasoning": ""}'
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta.content = "Hi"
        chunk.choices[0].delta.reasoning_content = None
        llm = LiteLLMInterface(model="gpt-4o-mini")
        request = _step11_request(system_prompt=".")
        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion", return_value=reply
            ) as completion,
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=[],
            ),
        ):
            response = llm.generate_response(request)
        assert completion.call_count == 1
        sent = completion.call_args.kwargs["messages"]
        assert sent[0] == {"role": "system", "content": "."}
        assert response.message == "Hello"
        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion", return_value=iter([chunk])
            ) as completion,
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=[],
            ),
        ):
            assert list(llm.generate_response_stream(request)) == ["Hi"]
        assert completion.call_count == 1

    def test_write_only_fields_are_gone_and_old_kwargs_are_refused(self):
        from fsm_llm.core.definitions import ResponseGenerationRequest

        for name in ("extracted_data", "context", "previous_state"):
            assert name not in ResponseGenerationRequest.model_fields
            with pytest.raises(ValueError, match=name):
                _step11_request(**{name: "x"})


_ONE_STATE = {
    "name": "one",
    "description": "d",
    "initial_state": "a",
    "states": {
        "a": {
            "id": "a",
            "description": "d",
            "purpose": "p",
            "response_instructions": "hi",
        }
    },
}


@contextmanager
def _debug_records():
    """fsm_llm DEBUG records (the package is disabled at import)."""
    records: list[str] = []
    logger.enable("fsm_llm")
    sink_id = logger.add(lambda msg: records.append(str(msg)), level="DEBUG")
    try:
        yield records
    finally:
        logger.remove(sink_id)
        logger.disable("fsm_llm")


def _validate(field_type: str, value: Any) -> FieldExtractionResponse:
    return ConversationPass1._validate_field_extraction(
        FieldExtractionResponse(
            field_name="n", value=value, confidence=1.0, is_valid=True
        ),
        FieldExtractionConfig(
            field_name="n",
            field_type=field_type,  # type: ignore[arg-type]
            extraction_instructions="get n",
            confidence_threshold=0.0,
        ),
    )


class TestNumericCoercionRejectsWhatIsNotANumber:
    """F-PI-01: inf / nan / bool / truncation for int and float fields."""

    @pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan, 3.7, True, False])
    def test_int_field_marks_the_value_invalid_and_never_raises(self, bad):
        out = _validate("int", bad)
        assert out.is_valid is False
        assert out.validation_error

    @pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan, True, "nan", "inf"])
    def test_float_field_rejects_non_finite_and_bool(self, bad):
        out = _validate("float", bad)
        assert out.is_valid is False

    @pytest.mark.parametrize(
        ("field_type", "huge"),
        [
            pytest.param("float", 10**400, id="float-int-1e400"),
            pytest.param("float", -(10**400), id="float-int-neg-1e400"),
            pytest.param("float", "1" * 400, id="float-400-digit-string"),
            pytest.param("float", Decimal("Infinity"), id="float-decimal-inf"),
            pytest.param("int", Decimal("Infinity"), id="int-decimal-inf"),
            pytest.param("int", Decimal("-Infinity"), id="int-decimal-neg-inf"),
        ],
    )
    def test_a_number_too_large_for_a_float_is_invalid_not_an_exception(
        self, field_type, huge
    ):
        """REVIEW-C3: ``float(10**400)`` and ``int(Decimal('Infinity'))`` raise
        ``OverflowError``, which ``_validate_field_extraction`` does not name;
        a model-written 400-digit JSON number reached it on both extraction
        paths (per field and bulk), which share this function."""
        out = _validate(field_type, huge)
        assert out.is_valid is False
        assert out.validation_error

    def test_the_helpers_keep_their_value_error_contract(self):
        with pytest.raises(ValueError):
            coerce_float(10**400)
        with pytest.raises(ValueError):
            coerce_int(Decimal("Infinity"))

    @pytest.mark.parametrize("good", [7, 3.0, "12", -4])
    def test_int_field_still_takes_integral_values(self, good):
        out = _validate("int", good)
        assert out.is_valid is True
        assert out.value == int(good)
        assert isinstance(out.value, int)

    @pytest.mark.parametrize("good", [7, 3.5, "2.25", -1e3])
    def test_float_field_still_takes_finite_numbers(self, good):
        out = _validate("float", good)
        assert out.is_valid is True
        assert out.value == float(good)


def _validate_with_rules(
    field_type: str, value: Any, rules: dict[str, Any]
) -> FieldExtractionResponse:
    return ConversationPass1._validate_field_extraction(
        FieldExtractionResponse(
            field_name="n", value=value, confidence=1.0, is_valid=True
        ),
        FieldExtractionConfig(
            field_name="n",
            field_type=field_type,  # type: ignore[arg-type]
            extraction_instructions="get n",
            confidence_threshold=0.0,
            validation_rules=rules,
        ),
    )


def _range_machine(field_type: str, rules: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "R",
        "description": "d",
        "initial_state": "ask",
        "states": {
            "ask": {
                "id": "ask",
                "description": "ask",
                "purpose": "get n",
                "field_extractions": [
                    {
                        "field_name": "n",
                        "field_type": field_type,
                        "extraction_instructions": "n",
                        "validation_rules": rules,
                    }
                ],
                "response_instructions": "ask",
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "has n",
                        "priority": 1,
                        "conditions": [
                            {"description": "n", "requires_context_keys": ["n"]}
                        ],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "end",
                "purpose": "end",
                "response_instructions": "bye",
            },
        },
    }


_HUGE_VALUES = [
    pytest.param(10**400, id="int-1e400"),
    pytest.param(-(10**400), id="int-neg-1e400"),
    pytest.param("1" * 400, id="digit-string-400"),
]


class TestRangeRulesNeverOverflow:
    """REVIEW2-C1 (F-PI-01): ``float(10**400)`` raised ``OverflowError`` out of
    the ``min_value``/``max_value`` checks, so a 400-digit number from the model
    ended the turn with ``FSMError``. A huge value is out of range: an invalid
    extraction, never an exception."""

    @pytest.mark.parametrize("field_type", ["int", "any"])
    @pytest.mark.parametrize("huge", _HUGE_VALUES)
    @pytest.mark.parametrize("rule", ["min_value", "max_value"])
    def test_a_huge_value_with_a_range_rule_is_decided_not_raised(
        self, field_type, huge, rule
    ):
        out = _validate_with_rules(field_type, huge, {rule: 10})
        positive = isinstance(huge, str) or huge > 0
        out_of_range = positive if rule == "max_value" else not positive
        assert out.is_valid is (not out_of_range)
        if out_of_range:
            assert out.validation_error

    @pytest.mark.parametrize("huge", _HUGE_VALUES)
    def test_a_huge_value_is_rejected_by_the_matching_bound_of_a_closed_range(
        self, huge
    ):
        positive = isinstance(huge, str) or huge > 0
        out = _validate_with_rules("int", huge, {"min_value": 0, "max_value": 10})
        assert out.is_valid is False
        assert ("exceeds maximum" if positive else "below minimum") in (
            out.validation_error or ""
        )

    def test_a_huge_value_below_an_enormous_max_still_passes(self):
        """The check is numeric, not skipped: 10**308 fits a float bound of
        1e308 * 1.5 only as an exact comparison, and 10**309 does not."""
        rules = {"max_value": 1.7e308}
        assert _validate_with_rules("int", 10**308, rules).is_valid is True
        assert _validate_with_rules("int", 10**309, rules).is_valid is False
        assert _validate_with_rules("int", 10**400, rules).is_valid is False
        low = {"min_value": -1.7e308}
        assert _validate_with_rules("int", -(10**308), low).is_valid is True
        assert _validate_with_rules("int", -(10**309), low).is_valid is False

    @pytest.mark.parametrize("field_type", ["int", "float", "any"])
    @pytest.mark.parametrize(
        ("value", "valid"), [(5, True), (0, True), (10, True), (11, False), (-1, False)]
    )
    def test_a_normal_value_keeps_its_verdict(self, field_type, value, valid):
        out = _validate_with_rules(field_type, value, {"min_value": 0, "max_value": 10})
        assert out.is_valid is valid

    def test_a_float_field_with_a_huge_value_is_invalid_with_a_range_rule(self):
        for huge in (10**400, -(10**400), "1" * 400):
            out = _validate_with_rules("float", huge, {"min_value": 0, "max_value": 10})
            assert out.is_valid is False

    @pytest.mark.parametrize("field_type", ["int", "any"])
    @pytest.mark.parametrize("huge", _HUGE_VALUES)
    def test_converse_survives_a_huge_number_and_stays_in_the_state(
        self, field_type, huge
    ):
        machine = _range_machine(field_type, {"min_value": 0, "max_value": 10})
        llm = MockLLM2Interface(extraction_data={"n": huge})
        api = API.from_definition(machine, llm_interface=llm)
        cid, _ = api.start_conversation()
        api.converse("a very big number", cid)
        assert api.get_current_state(cid) == "ask"
        assert "n" not in api.get_data(cid)

    def test_converse_still_accepts_an_in_range_number(self):
        machine = _range_machine("int", {"min_value": 0, "max_value": 10})
        llm = MockLLM2Interface(extraction_data={"n": 7})
        api = API.from_definition(machine, llm_interface=llm)
        cid, _ = api.start_conversation()
        api.converse("seven", cid)
        assert api.get_current_state(cid) == "done"
        assert api.get_data(cid)["n"] == 7


class TestOtherFloatSitesDoNotOverflow:
    """REVIEW2-C1 sweep: the same ``float()``/``math.isfinite`` on an integer
    too large for a float, at the two other model/provider-fed sites."""

    @pytest.mark.parametrize("huge", [10**400, -(10**400)], ids=["pos", "neg"])
    def test_a_huge_confidence_reads_as_the_default_like_infinity(self, huge):
        assert coerce_confidence(huge, 0.5) == 0.5
        assert coerce_confidence(math.inf, 0.5) == 0.5

    @pytest.mark.parametrize("huge", [10**400, -(10**400)], ids=["pos", "neg"])
    def test_an_embedding_with_a_huge_integer_is_a_refused_reply(self, huge):
        from fsm_llm.core.definitions import LLMResponseError

        reply = {"data": [{"index": 0, "embedding": [0.5, huge]}]}
        with pytest.raises(LLMResponseError, match="non-finite"):
            _embedding_vectors(reply, 1)


class TestGreetingHonoursTheOutputResponseFormat:
    """F-PI-09: a terminal-initial FSM's only reply carries the format."""

    _FORMAT: ClassVar[dict[str, str]] = {"type": "json_object"}

    def _greeting_request(self, context):
        llm = MockLLM2Interface(response_text="hello")
        api = API.from_definition(_ONE_STATE, llm_interface=llm)
        api.start_conversation(initial_context=context)
        (request,) = [r for kind, r in llm.call_history if kind == "generate_response"]
        return request

    def test_terminal_initial_state_sends_the_format(self):
        request = self._greeting_request({"_output_response_format": self._FORMAT})
        assert request.response_format == self._FORMAT

    def test_no_format_in_context_sends_none(self):
        assert self._greeting_request(None).response_format is None

    def test_non_terminal_initial_state_still_sends_none(self):
        llm = MockLLM2Interface(response_text="hello")
        api = API.from_definition(_TWO_STATE, llm_interface=llm)
        api.start_conversation(
            initial_context={"_output_response_format": self._FORMAT}
        )
        (request,) = [r for kind, r in llm.call_history if kind == "generate_response"]
        assert request.response_format is None


class TestRejectedExtractionReasonIsLogged:
    """F-XC-12: ``validation_error`` reaches the DEBUG line."""

    def test_the_reason_is_in_the_log(self):
        fsm = {
            "name": "f",
            "description": "d",
            "initial_state": "a",
            "states": {
                "a": {
                    "id": "a",
                    "description": "d",
                    "purpose": "p",
                    "response_instructions": "hi",
                    "field_extractions": [
                        {
                            "field_name": "n",
                            "field_type": "int",
                            "extraction_instructions": "get n",
                        }
                    ],
                    "transitions": [
                        {"target_state": "b", "description": "go", "priority": 1}
                    ],
                },
                "b": {"id": "b", "description": "d", "purpose": "p"},
            },
        }
        llm = MockLLM2Interface(extraction_data={"n": 3.7})
        api = API.from_definition(fsm, llm_interface=llm)
        cid, _ = api.start_conversation()
        with _debug_records() as records:
            api.converse("my number is 3.7", cid)
        joined = "\n".join(records)
        assert "Type coercion to int failed" in joined
