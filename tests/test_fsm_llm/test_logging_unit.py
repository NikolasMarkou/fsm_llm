"""Unit tests for fsm_llm.logging module."""

from __future__ import annotations

import pytest

from fsm_llm.engine.api.helpers import handle_conversation_errors
from fsm_llm.engine.fsm.helpers import with_conversation_context


class TestWithConversationContext:
    """Tests for the with_conversation_context decorator."""

    def test_injects_log_kwarg(self):
        """Decorator should inject a 'log' keyword argument."""
        received_log = None

        class FakeManager:
            @with_conversation_context
            def my_method(self, conversation_id, log=None):
                nonlocal received_log
                received_log = log
                return "ok"

        mgr = FakeManager()
        result = mgr.my_method("conv-123")
        assert result == "ok"
        assert received_log is not None

    def test_preserves_function_name(self):
        """Decorator should preserve the original function's name."""

        class FakeManager:
            @with_conversation_context
            def my_method(self, conversation_id, log=None):
                pass

        assert FakeManager.my_method.__name__ == "my_method"

    def test_passes_additional_args(self):
        """Decorator should forward extra args and kwargs."""
        received_args = None

        class FakeManager:
            @with_conversation_context
            def my_method(self, conversation_id, message, option=None, log=None):
                nonlocal received_args
                received_args = (message, option)
                return "ok"

        mgr = FakeManager()
        mgr.my_method("conv-123", "hello", option="fast")
        assert received_args == ("hello", "fast")


class TestHandleConversationErrors:
    """Tests for the handle_conversation_errors decorator."""

    def test_passes_through_on_success(self):
        """Successful calls should pass through unchanged."""

        class FakeAPI:
            @handle_conversation_errors
            def my_method(self, conversation_id):
                return "result"

        api = FakeAPI()
        assert api.my_method("conv-123") == "result"

    def test_reraises_value_error(self):
        """ValueError should be re-raised as-is."""

        class FakeAPI:
            @handle_conversation_errors
            def my_method(self, conversation_id):
                raise ValueError("not found")

        api = FakeAPI()
        with pytest.raises(ValueError, match="not found"):
            api.my_method("conv-123")

    def test_reraises_fsm_error(self):
        """FSMError should be re-raised as-is."""
        from fsm_llm.core.definitions import FSMError

        class FakeAPI:
            @handle_conversation_errors
            def my_method(self, conversation_id):
                raise FSMError("fsm issue")

        api = FakeAPI()
        with pytest.raises(FSMError, match="fsm issue"):
            api.my_method("conv-123")

    def test_wraps_generic_exception_as_fsm_error(self):
        """Other exceptions should be wrapped in FSMError."""
        from fsm_llm.core.definitions import FSMError

        class FakeAPI:
            @handle_conversation_errors
            def my_method(self, conversation_id):
                raise RuntimeError("something broke")

        api = FakeAPI()
        with pytest.raises(FSMError, match="something broke"):
            api.my_method("conv-123")

    def test_custom_error_message(self):
        """Custom error message should be used when provided."""
        from fsm_llm.core.definitions import FSMError

        class FakeAPI:
            @handle_conversation_errors("Custom failure")
            def my_method(self, conversation_id):
                raise RuntimeError("boom")

        api = FakeAPI()
        with pytest.raises(FSMError, match="Custom failure"):
            api.my_method("conv-123")

    def test_preserves_function_name(self):
        """Decorator should preserve the original function's name."""

        class FakeAPI:
            @handle_conversation_errors
            def my_method(self, conversation_id):
                pass

        assert FakeAPI.my_method.__name__ == "my_method"


class TestHandlerCriticalFlag:
    """Tests for the critical handler flag added in step 7."""

    def test_critical_handler_raises_in_continue_mode(self):
        """Critical handlers should raise even when handler_error_mode='continue'."""
        from fsm_llm.handlers import (
            BaseHandler,
            HandlerExecutionError,
            HandlerSystem,
            HandlerTiming,
        )

        class FailingHandler(BaseHandler):
            def __init__(self):
                super().__init__(name="Failing", critical=True)

            def should_execute(
                self, timing, current_state, target_state, context, updated_keys=None
            ):
                return True

            def execute(self, context):
                raise RuntimeError("critical failure")

        system = HandlerSystem(handler_error_mode="continue")
        system.register_handler(FailingHandler())

        with pytest.raises(HandlerExecutionError, match="critical failure"):
            system.execute_handlers(
                timing=HandlerTiming.PRE_PROCESSING,
                current_state="start",
                target_state=None,
                context={},
            )

    def test_non_critical_handler_continues_in_continue_mode(self):
        """Non-critical handlers should be swallowed in continue mode."""
        from fsm_llm.handlers import BaseHandler, HandlerSystem, HandlerTiming

        class FailingHandler(BaseHandler):
            def __init__(self):
                super().__init__(name="Failing", critical=False)

            def should_execute(
                self, timing, current_state, target_state, context, updated_keys=None
            ):
                return True

            def execute(self, context):
                raise RuntimeError("non-critical failure")

        system = HandlerSystem(handler_error_mode="continue")
        system.register_handler(FailingHandler())

        # Should not raise
        result = system.execute_handlers(
            timing=HandlerTiming.PRE_PROCESSING,
            current_state="start",
            target_state=None,
            context={},
        )
        # Result may be empty dict since handler failed
        assert isinstance(result, dict)
