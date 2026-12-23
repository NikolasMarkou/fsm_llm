"""Regression tests for plan 4 verified bugs in fsm_llm."""

import inspect
from unittest.mock import MagicMock, patch

import pytest

# ── B1: the context names the state a transition entered ─────


class TestTransitionBookkeeping:
    """B1: after a transition A->B the instance and its context name B as the current state."""

    def test_the_context_names_the_new_state_after_a_transition(self):
        from fsm_llm.core.definitions import FSMContext, FSMDefinition, FSMInstance
        from fsm_llm.engine.fsm.manager import FSMManager

        # The transition reads the entered state (its arrival effects), so the id resolves.
        definition = FSMDefinition(
            name="T",
            description="d",
            initial_state="state_A",
            states={
                "state_A": {
                    "id": "state_A",
                    "description": "a",
                    "conversation": {
                        "purpose": "p",
                    },
                    "transitions": [{"target_state": "state_B", "description": "go"}],
                },
                "state_B": {
                    "id": "state_B",
                    "description": "b",
                    "conversation": {
                        "purpose": "p",
                    },
                },
            },
        )
        manager = FSMManager(fsm_loader=lambda _: definition, llm_interface=MagicMock())
        instance = FSMInstance(
            fsm_id="test",
            current_state="state_A",
            persona=None,
            context=FSMContext(),
        )
        manager.instances["conv1"] = instance

        manager._pipeline._execute_state_transition(instance, "state_B", "conv1")

        assert instance.current_state == "state_B"
        assert instance.context.data["_current_state"] == "state_B"
        assert instance.context.data["_previous_state"] == "state_A"


# ── B3: Empty string default causes ValidationError ──────────


class TestEmptyStringMessageFallback:
    """B3: Missing 'message' key in JSON should fall through to unstructured handling."""

    def test_missing_message_key_falls_through(self):
        """JSON without 'message' key should not raise ValidationError."""
        from fsm_llm.llm import LiteLLMInterface

        interface = LiteLLMInterface.__new__(LiteLLMInterface)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        # JSON is valid but missing "message" key
        mock_response.choices[0].message.content = '{"reasoning": "some reasoning"}'

        # Should NOT raise ValidationError — should fall through to unstructured handling
        result = interface._parse_response_generation_response(mock_response)
        assert result.message is not None
        assert len(result.message) > 0


# ── B4: None content crashes with AttributeError ─────────────


class TestNoneContentHandling:
    """B4: _make_llm_call should reject None content from LLM responses."""

    def test_none_content_raises_clean_error(self):
        """None content should raise LLMResponseError, not AttributeError."""
        from fsm_llm.llm import LiteLLMInterface, LLMResponseError

        interface = LiteLLMInterface.__new__(LiteLLMInterface)
        interface.model = "test-model"
        interface.temperature = 0.5
        interface.max_tokens = 100
        interface.timeout = 120.0
        interface.retries = 0
        interface.kwargs = {}

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = None

        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion", return_value=mock_response
            ),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=None,
            ),
        ):
            with pytest.raises(LLMResponseError):
                interface._make_llm_call(
                    [{"role": "user", "content": "test"}], "data_extraction"
                )


# ── B6: Double period typo ────────────────────────────────────


class TestDoublePeriodinPrompt:
    """B6: prompts.py has a double period in task description."""

    def test_no_double_period_in_response_task(self):
        """_build_response_task_section should not contain '..'."""
        from fsm_llm.context.layout import ResponseGenerationPromptBuilder

        builder = ResponseGenerationPromptBuilder()
        sections = builder._build_response_task_section()
        joined = "\n".join(sections)
        assert ".." not in joined, (
            f"Double period found in response task section: {joined}"
        )


# ── B7: Dead KeyError in exception handlers ───────────────────


class TestDeadKeyErrorCatch:
    """B7: Parse functions catch KeyError but .get() never raises it."""

    def test_no_keyerror_in_parse_response_generation(self):
        """_parse_response_generation_response should not catch KeyError."""
        from fsm_llm.llm import LiteLLMInterface

        source = inspect.getsource(LiteLLMInterface._parse_response_generation_response)
        assert "KeyError" not in source, (
            "_parse_response_generation_response catches KeyError but uses .get() — dead code"
        )

    def test_parse_transition_removed(self):
        """_parse_transition_response was removed (classification replaces it)."""
        from fsm_llm.llm import LiteLLMInterface

        assert not hasattr(LiteLLMInterface, "_parse_transition_response")
