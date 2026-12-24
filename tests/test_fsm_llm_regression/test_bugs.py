"""Regression tests for identified bugs in fsm_llm."""

from __future__ import annotations

import ast
import os
import re
import tempfile
from collections import Counter
from unittest.mock import MagicMock, patch

import pytest

# ── B1: JSON escape handling ──────────────────────────────────


class TestJsonEscapeHandling:
    """B1: escape_next flag in balanced brace extraction is dead code."""

    def test_escaped_quote_inside_json_string(self):
        """Escaped quotes within JSON string values must not break extraction."""
        from fsm_llm.llm.json_extraction import extract_json_from_text

        text = r'Here is JSON: {"msg": "He said \"hello\"", "count": 1}'
        result = extract_json_from_text(text)
        assert result is not None
        assert result["count"] == 1
        assert "hello" in result["msg"]

    def test_escaped_backslash_before_quote(self):
        """A double backslash before a quote should NOT escape the quote."""
        from fsm_llm.llm.json_extraction import extract_json_from_text

        # \\\" means: escaped backslash + closing quote
        text = r'{"path": "C:\\Users\\", "ok": true}'
        result = extract_json_from_text(text)
        assert result is not None
        assert result["ok"] is True

    def test_nested_json_with_escapes(self):
        """Nested braces with escaped characters."""
        from fsm_llm.llm.json_extraction import extract_json_from_text

        text = 'Some text {"outer": {"inner": "val\\"ue"}, "x": 1} trailing'
        result = extract_json_from_text(text)
        assert result is not None
        assert result["x"] == 1


# ── B2: Import-time side effects ─────────────────────────────


class TestLoggingSideEffects:
    """B2: importing fsm_llm.logging creates logs/ directory."""

    def test_import_does_not_create_logs_dir(self, reloadable_logging_module):
        """Importing fsm_llm should not create a logs/ directory in CWD.

        The reload runs the module body again; the fixture restores the
        module afterwards so no later test sees fresh handler registries.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            original_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                # The logs/ dir should not exist before or after import
                assert not os.path.exists(os.path.join(tmpdir, "logs")), (
                    "logs/ directory should not exist before import"
                )

                # Force re-import of the logging module
                import importlib

                importlib.reload(reloadable_logging_module)

                assert not os.path.exists(os.path.join(tmpdir, "logs")), (
                    "logs/ directory should not be created at import time"
                )
            finally:
                os.chdir(original_cwd)


# ── B-NEW-1: Missing commas in prompts.py ────────────────────


class TestMissingCommasInPrompts:
    """B-NEW-1: Missing commas cause implicit string concatenation in list literals."""

    def test_response_format_list_elements_are_separate(self):
        """Each instruction in the response format list should be a separate element.

        Retargeted to the live Pass-2 format: the Pass-1 builder this pinned
        was dead code and was deleted.
        """
        from fsm_llm.context.layout import ResponseGenerationPromptBuilder

        sections = ResponseGenerationPromptBuilder()._build_response_format_section()

        for element in sections:
            assert not (
                "</response_format>" in element
                and element.strip() != "</response_format>"
            ), f"Closing tag concatenated with instruction: {element!r}"

    def test_response_format_closing_tag_standalone(self):
        """The </response_format> closing tag should be its own list element."""
        from fsm_llm.context.layout import ResponseGenerationPromptBuilder

        sections = ResponseGenerationPromptBuilder()._build_response_format_section()

        # Find the element containing </response_format>
        closing_tags = [e for e in sections if "</response_format>" in e]
        assert len(closing_tags) == 1, (
            "Should have exactly one </response_format> element"
        )
        assert closing_tags[0].strip() == "</response_format>", (
            f"</response_format> should be standalone, got: {closing_tags[0]!r}"
        )


# ── B-NEW-4: Initialization order in API ─────────────────────


class TestApiInitOrder:
    """B-NEW-4: _temp_fsm_definitions initialized after closure that uses it."""

    def test_temp_fsm_definitions_initialized_before_fsm_manager(self):
        """_temp_fsm_definitions should be initialized before FSMManager creation."""

        api_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "src",
            "fsm_llm",
            "engine",
            "api",
            "conversation.py",
        )
        with open(api_path, encoding="utf-8") as f:
            source = f.read()

        tree = ast.parse(source)

        # Find the __init__ method of the API class
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "API":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                        # Find line numbers for key assignments
                        # Check both Assign and AnnAssign (type-annotated assignments)
                        temp_fsm_line = None
                        fsm_manager_line = None
                        for stmt in ast.walk(item):
                            target = None
                            if isinstance(stmt, ast.Assign):
                                for t in stmt.targets:
                                    if isinstance(t, ast.Attribute):
                                        target = t
                            elif isinstance(stmt, ast.AnnAssign):
                                if isinstance(stmt.target, ast.Attribute):
                                    target = stmt.target

                            if target is not None:
                                if target.attr == "_temp_fsm_definitions":
                                    temp_fsm_line = stmt.lineno
                                elif target.attr == "fsm_manager":
                                    fsm_manager_line = stmt.lineno

                        assert temp_fsm_line is not None, (
                            "_temp_fsm_definitions assignment not found"
                        )
                        assert fsm_manager_line is not None, (
                            "fsm_manager assignment not found"
                        )
                        assert temp_fsm_line < fsm_manager_line, (
                            f"_temp_fsm_definitions (line {temp_fsm_line}) should be "
                            f"initialized before fsm_manager (line {fsm_manager_line})"
                        )


# ══════════════════════════════════════════════════════════════
# Plan 3 regression tests (plan_2026-03-07_b55f9c34)
# ── P3-B2: Memory leak in conversation stacks ────────────────


class TestConversationMemoryLeak:
    """P3-B2: end_conversation doesn't clean up conversation_stacks."""

    def test_end_conversation_cleans_up_stacks(self):
        """end_conversation should remove entries from conversation_stacks."""
        from fsm_llm.core.definitions import FSMDefinition, State
        from fsm_llm.engine.api.conversation import API
        from fsm_llm.engine.api.stack import FSMStackFrame

        api = API.__new__(API)
        api.conversation_stacks = {
            "conv1": [
                FSMStackFrame(
                    fsm_definition=FSMDefinition(
                        name="test",
                        description="d",
                        initial_state="s",
                        states={
                            "s": State(
                                id="s",
                                description="d",
                                conversation={
                                    "purpose": "p",
                                },
                            )
                        },
                    ),
                    conversation_id="conv1_inner",
                )
            ]
        }
        api.fsm_manager = MagicMock()
        api._temp_fsm_definitions = {"temp_fsm_1": MagicMock()}
        # _release_unreferenced_temp_definitions (reached via end_conversation)
        # reads _pending_push_ids; __new__ bypasses __init__, so mirror it here.
        api._pending_push_ids = Counter()
        api._stack_lock = __import__("threading").Lock()
        api._last_accessed = {"conv1": 0.0}
        # end_conversation writes the ended-conversation cache after the frames
        # end, no longer inside a swallow-everything try; mirror __init__.
        api._ended_conversations = {}
        api._MAX_ENDED_CACHE = 10_000
        # end_conversation also forgets what settle kept for the child frames
        # (the call kind); mirror __init__ again.
        from fsm_llm.engine.api.calls import CallMarks

        api._call_marks = CallMarks()
        # ... and tells a run launcher to stop the runs of the ended conversation (the
        # delegated mode of the call kind): no resolver, none to tell.
        api._targets = None
        # ... and drops the inbox of the notices of the ended conversation (a dict under a leaf
        # lock): mirror __init__ once more. A step gate of that plan never ran
        # this file, so the row was red from step 9 until the gate of the fix round (step 13).
        api._inbox = {}
        api._inbox_lock = __import__("threading").Lock()
        # ... and releases the conversation in its event log, which every API has (in memory
        # by default): mirror __init__ a last time.
        from fsm_llm.engine.api.events import open_event_log

        api._event_log, api._owns_event_log = open_event_log(None)

        # Bypass the decorator by calling the underlying logic
        api.end_conversation.__wrapped__(api, "conv1")

        assert "conv1" not in api.conversation_stacks, (
            "conversation_stacks should be cleaned up after end_conversation"
        )


# ── P3-B3: api_errors masks ValueError ───────


class TestHandleConversationErrorsMasking:
    """P3-B3: Decorator catches all ValueError as 'Conversation not found'."""

    def test_non_conversation_valueerror_not_masked(self):
        """A ValueError about invalid state should NOT become 'Conversation not found'."""
        from fsm_llm.engine.api.helpers import api_errors

        @api_errors("Error in a method", "Failed in a method")
        def method_that_raises_state_error(self, conversation_id):
            raise ValueError("Invalid FSM state: 'nonexistent_state'")

        class FakeAPI:
            pass

        with pytest.raises(ValueError) as exc_info:
            method_that_raises_state_error(FakeAPI(), "conv1")

        # The original message should be preserved, not replaced with "Conversation not found"
        assert "Conversation not found" not in str(exc_info.value), (
            f"ValueError was masked: {exc_info.value}"
        )


# ── P3-B4: Global environment mutation ────────────────────────


class TestApiKeyEnvironmentMutation:
    """P3-B4: _configure_api_keys sets os.environ directly."""

    def test_configure_api_keys_does_not_set_env_vars(self):
        """API key configuration should NOT mutate os.environ."""
        from fsm_llm.llm import LiteLLMInterface

        interface = LiteLLMInterface.__new__(LiteLLMInterface)
        interface.model = "gpt-4o"
        interface.kwargs = {}

        original_env = os.environ.get("OPENAI_API_KEY")
        try:
            # Remove env var if it exists
            os.environ.pop("OPENAI_API_KEY", None)

            interface._configure_api_keys("test-key-12345")

            assert os.environ.get("OPENAI_API_KEY") != "test-key-12345", (
                "_configure_api_keys should not set os.environ directly"
            )
        finally:
            # Restore original state
            if original_env is not None:
                os.environ["OPENAI_API_KEY"] = original_env
            else:
                os.environ.pop("OPENAI_API_KEY", None)


# ── P3-B9: get_supported_openai_params returns None ──────────


class TestGetSupportedParamsNone:
    """P3-B9: get_supported_openai_params returns None for unknown models."""

    def test_make_llm_call_handles_none_supported_params(self):
        """_make_llm_call should not crash when get_supported_openai_params returns None."""
        from fsm_llm.llm import LiteLLMInterface

        interface = LiteLLMInterface.__new__(LiteLLMInterface)
        interface.model = "unknown-model-xyz"
        interface.temperature = 0.5
        interface.max_tokens = 100
        interface.timeout = 120.0
        interface.retries = 0
        interface.kwargs = {}

        # Mock completion to avoid actual API call, mock get_supported_openai_params to return None
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"message": "hello"}'

        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion", return_value=mock_response
            ),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=None,
            ),
        ):
            # Should not raise TypeError
            result = interface._make_llm_call(
                [{"role": "user", "content": "test"}], "data_extraction"
            )
            assert result is not None


# ── P3-B10: soft_equals boolean-string comparison ────────────


class TestSoftEqualsBoolString:
    """P3-B10: soft_equals(True, 'true') returns False due to case mismatch."""

    def test_true_equals_lowercase_true(self):
        """soft_equals(True, 'true') should return True (case-insensitive)."""
        from fsm_llm.core.expressions import soft_equals

        assert soft_equals(True, "true"), (
            "soft_equals(True, 'true') should be True — JSON booleans are lowercase"
        )

    def test_false_equals_lowercase_false(self):
        """soft_equals(False, 'false') should return True (case-insensitive)."""
        from fsm_llm.core.expressions import soft_equals

        assert soft_equals(False, "false"), (
            "soft_equals(False, 'false') should be True — JSON booleans are lowercase"
        )

    def test_true_string_equals_bool_true(self):
        """soft_equals('true', True) should also work (reversed order)."""
        from fsm_llm.core.expressions import soft_equals

        assert soft_equals("true", True), "soft_equals('true', True) should be True"

    def test_non_boolean_string_comparison_unchanged(self):
        """Normal string comparisons should not be affected."""
        from fsm_llm.core.expressions import soft_equals

        assert soft_equals("hello", "hello")
        assert not soft_equals("hello", "world")
        assert soft_equals(1, "1")


# ── C1: FORBIDDEN_CONTEXT_PATTERNS enforcement ──────────────


class TestForbiddenContextPatterns:
    """C1: FORBIDDEN_CONTEXT_PATTERNS must be enforced, not just defined."""

    def test_forbidden_patterns_warn_on_sensitive_keys(self):
        """Context keys matching forbidden patterns should trigger a warning."""
        from fsm_llm.constants import FORBIDDEN_CONTEXT_PATTERNS

        # Verify patterns match expected sensitive key names
        sensitive_keys = ["user_password", "api_secret", "auth_token", "my_key_api_v2"]
        safe_keys = ["username", "email", "preference"]

        for key in sensitive_keys:
            matches = any(
                re.match(pattern, key, re.IGNORECASE)
                for pattern in FORBIDDEN_CONTEXT_PATTERNS
            )
            assert matches, f"FORBIDDEN_CONTEXT_PATTERNS should match '{key}'"

        for key in safe_keys:
            matches = any(
                re.match(pattern, key, re.IGNORECASE)
                for pattern in FORBIDDEN_CONTEXT_PATTERNS
            )
            assert not matches, f"FORBIDDEN_CONTEXT_PATTERNS should NOT match '{key}'"


class TestLLMTimeout:
    """H1: LiteLLMInterface should support timeout."""

    def test_default_timeout_is_120(self):
        from fsm_llm.llm import LiteLLMInterface

        interface = LiteLLMInterface(model="test-model")
        assert interface.timeout == 120.0

    def test_custom_timeout(self):
        from fsm_llm.llm import LiteLLMInterface

        interface = LiteLLMInterface(model="test-model", timeout=30.0)
        assert interface.timeout == 30.0

    def test_none_timeout_disables(self):
        from fsm_llm.llm import LiteLLMInterface

        interface = LiteLLMInterface(model="test-model", timeout=None)
        assert interface.timeout is None

    def test_timeout_passed_to_completion(self):
        from fsm_llm.llm import LiteLLMInterface

        interface = LiteLLMInterface(model="test-model", timeout=45.0)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"message": "hello"}'

        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion", return_value=mock_response
            ) as mock_comp,
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=None,
            ),
        ):
            interface._make_llm_call(
                [{"role": "user", "content": "test"}], "response_generation"
            )
            call_kwargs = mock_comp.call_args
            assert call_kwargs[1].get("timeout") == 45.0

    def test_none_timeout_not_passed_to_completion(self):
        from fsm_llm.llm import LiteLLMInterface

        interface = LiteLLMInterface(model="test-model", timeout=None)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"message": "hello"}'

        with (
            patch(
                "fsm_llm.llm.providers.litellm.completion", return_value=mock_response
            ) as mock_comp,
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=None,
            ),
        ):
            interface._make_llm_call(
                [{"role": "user", "content": "test"}], "response_generation"
            )
            call_kwargs = mock_comp.call_args
            assert "timeout" not in call_kwargs[1]
