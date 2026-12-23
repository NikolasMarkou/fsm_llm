"""Unit tests for fsm_llm.logging module."""

from __future__ import annotations

import pytest

from fsm_llm.engine.api.helpers import handle_conversation_errors
from fsm_llm.engine.fsm.helpers import with_conversation_context


class TestWithConversationContext:
    """Tests for the with_conversation_context decorator."""

    def test_preserves_function_name(self):
        """Decorator should preserve the original function's name."""

        class FakeManager:
            @with_conversation_context
            def my_method(self, conversation_id, log=None):
                pass

        assert FakeManager.my_method.__name__ == "my_method"


class TestHandleConversationErrors:
    """Tests for the handle_conversation_errors decorator."""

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


@pytest.fixture
def _c5_clean_logging():
    """Snapshot and restore every piece of global logging state C5 touches."""
    from loguru import logger

    import fsm_llm.logging as log_module

    before_ids = list(log_module._library_handler_ids)
    before_streams = dict(log_module._stream_handler_ids)
    added: list[int] = []
    yield log_module, added
    for hid in added:
        try:
            logger.remove(hid)
        except ValueError:
            pass
    for hid in list(log_module._library_handler_ids):
        if hid not in before_ids:
            try:
                logger.remove(hid)
            except ValueError:
                pass
    log_module._library_handler_ids[:] = before_ids
    log_module._stream_handler_ids.clear()
    log_module._stream_handler_ids.update(before_streams)
    logger.disable("fsm_llm")


class TestAFailedFileSink:
    def test_a_failed_add_does_not_disable_file_logging(
        self, tmp_path, _c5_clean_logging
    ):
        from fsm_llm.logging import setup_logging

        log_module, added = _c5_clean_logging
        with pytest.raises(ValueError):
            setup_logging(sink="file", level="NOT_A_LEVEL", log_dir=str(tmp_path))
        hid = setup_logging(sink="file", level="INFO", log_dir=str(tmp_path))
        added.append(hid)
        assert hid != -1
        assert hid in log_module._stream_handler_ids.values()
