"""
Integration tests using Ollama + qwen3.5:9b-q8_0 to verify end-to-end FSM-LLM functionality.

These tests require a running Ollama instance with the qwen3.5:9b-q8_0 model pulled.
They exercise the full 2-pass architecture: data extraction, transition evaluation,
and response generation against a real LLM.

Bumped from qwen3.5:4b: test_extraction_populates_context was unreliable against
the 4b model (a model-capability gap, not a fsm_llm bug -- confirmed by running
the same test 3/3 clean against 9b vs failing against 4b at an unchanged commit).
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.real_llm, pytest.mark.slow]
from pathlib import Path

# Enable logging for test visibility
from fsm_llm.logging import logger

logger.enable("fsm_llm")

from fsm_llm import (
    API,
    LiteLLMInterface,
)
from fsm_llm.runtime import EventLog
from tests.conftest import ollama_available

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL = "ollama_chat/qwen3.5:9b-q8_0"
# Disable thinking mode for qwen3.5 to get cleaner JSON output
MODEL_KWARGS = {"extra_body": {"options": {"num_predict": 200}}}
EXAMPLE_DIR = Path(__file__).parent.parent / "examples"
SIMPLE_GREETING_FSM = str(EXAMPLE_DIR / "basic" / "simple_greeting" / "fsm.json")

MAX_RETRIES = 3


def _ollama_available() -> bool:
    """Check if Ollama is reachable and the model is pulled."""
    return ollama_available("qwen3.5:9b-q8_0")


def _retry(fn, retries=MAX_RETRIES):
    """Retry a callable up to `retries` times, returning first success."""
    last_err = None
    for _i in range(retries):
        try:
            return fn()
        except Exception as e:
            last_err = e
    raise last_err


requires_ollama = pytest.mark.skipif(
    not _ollama_available(),
    reason="Ollama not running or qwen3.5:9b-q8_0 not available",
)


# ---------------------------------------------------------------------------
# Test: Basic Conversation Flow
# ---------------------------------------------------------------------------


@requires_ollama
class TestBasicConversationFlow:
    """End-to-end conversation using the simple greeting FSM."""

    def test_start_conversation_returns_greeting(self):
        """The initial response should be a non-empty greeting string."""

        def run():
            api = API.from_file(
                SIMPLE_GREETING_FSM,
                model=MODEL,
                temperature=0.5,
                max_tokens=200,
            )
            _conv_id, response = api.start_conversation()
            assert isinstance(response, str)
            assert len(response) > 5
            api.close()

        _retry(run)

    def test_conversation_turn(self):
        """A single conversation turn should produce a response."""

        def run():
            api = API.from_file(
                SIMPLE_GREETING_FSM,
                model=MODEL,
                temperature=0.3,
                max_tokens=200,
            )
            conv_id, greeting = api.start_conversation()
            assert greeting
            response = api.converse("I'm doing great, thanks for asking!", conv_id)
            assert isinstance(response, str)
            assert len(response) > 0
            api.close()

        _retry(run)

    def test_context_manager_cleanup(self):
        """API context manager should clean up without errors."""

        def run():
            with API.from_file(SIMPLE_GREETING_FSM, model=MODEL, max_tokens=200) as api:
                conv_id, _ = api.start_conversation()
                api.converse("Hello!", conv_id)

        _retry(run)


# ---------------------------------------------------------------------------
# Test: Data Extraction
# ---------------------------------------------------------------------------


@requires_ollama
class TestDataExtraction:
    """Verify data extraction pass works with a form-filling FSM."""

    @pytest.fixture
    def form_fsm(self):
        """A minimal FSM that collects a name."""
        return {
            "name": "Name Collection FSM",
            "description": "Collect user name",
            "initial_state": "ask_name",
            "version": "1.0",
            "states": {
                "ask_name": {
                    "id": "ask_name",
                    "description": "Ask for user name",
                    "conversation": {
                        "purpose": "Collect the user's name",
                        "required_context_keys": ["name"],
                    },
                    "transitions": [
                        {
                            "target_state": "confirm",
                            "description": "Name provided",
                            "priority": 0,
                            "condition": {"has_context": "name"},
                        },
                        {
                            "target_state": "ask_name",
                            "description": "Still need name",
                            "priority": 1,
                        },
                    ],
                    "instructions": "Ask the user for their name.",
                },
                "confirm": {
                    "id": "confirm",
                    "description": "Confirm collected data",
                    "conversation": {
                        "purpose": "Confirm the user's name",
                    },
                    "transitions": [],
                    "instructions": "Confirm the name back to the user.",
                },
            },
            "persona": "A polite assistant collecting information.",
        }

    def test_extraction_populates_context(self, form_fsm):
        """Providing a name should populate the context via data extraction."""

        def run():
            api = API.from_definition(
                form_fsm,
                model=MODEL,
                temperature=0.3,
                max_tokens=200,
            )
            conv_id, _ = api.start_conversation()
            api.converse("My name is Alice", conv_id)
            data = api.get_data(conv_id)
            context_str = str(data).lower()
            assert "alice" in context_str, f"Expected 'alice' in context, got: {data}"
            api.close()

        _retry(run)


# ---------------------------------------------------------------------------
# Test: Event Log Integration
# ---------------------------------------------------------------------------


@requires_ollama
class TestEventLogIntegration:
    """Verify the event log records a turn end-to-end with real LLM calls."""

    def test_a_turn_is_written_to_the_log_the_host_gave(self):
        """The log holds the start of the turn before its end, and the model calls between."""

        def run():
            log = EventLog()
            api = API.from_file(
                SIMPLE_GREETING_FSM,
                model=MODEL,
                max_tokens=200,
                event_log=log,
            )

            conv_id, _ = api.start_conversation()
            api.converse("Hello!", conv_id)

            types = [event["type"] for event in log.read(conv_id)]
            assert types.index("turn/start") < types.index("turn/end")
            assert "llm/request" in types[types.index("turn/start") :]
            api.close()

        _retry(run)


# ---------------------------------------------------------------------------
# Test: LLM Interface Directly
# ---------------------------------------------------------------------------


@requires_ollama
class TestLLMInterfaceDirect:
    """Test the LiteLLMInterface directly against Ollama."""

    def test_generate_response_returns_message(self):
        """generate_response should return a ResponseGenerationResponse with a message."""
        from fsm_llm.core.definitions import (
            ResponseGenerationRequest,
            ResponseGenerationResponse,
        )

        def run():
            llm = LiteLLMInterface(model=MODEL, temperature=0.5, max_tokens=200)
            request = ResponseGenerationRequest(
                system_prompt=(
                    "You are a friendly assistant. Respond warmly to the user. "
                    'Return ONLY this JSON: {"message": "Hello! How can I help you today?"}'
                ),
                user_message="Hello!",
                transition_occurred=False,
            )
            response = llm.generate_response(request)
            assert isinstance(response, ResponseGenerationResponse)
            assert len(response.message) > 0

        _retry(run)


# ---------------------------------------------------------------------------
# Test: Thread Safety (C1 fix validation)
# ---------------------------------------------------------------------------


@requires_ollama
class TestThreadSafety:
    """Verify per-conversation locking prevents concurrent mutations."""

    def test_concurrent_same_conversation_blocked(self):
        """Two threads on one conversation: never two concurrent turns.

        Counts only guard outcomes (a success, or an FSMError "already being
        processed"). A barrier timeout or a live-model error says nothing about
        the guard, so the test skips on it instead of failing. The guard itself
        is pinned deterministically in
        tests/test_fsm_llm/test_turn_guard_deterministic.py.
        """
        import threading

        from fsm_llm.core.definitions import FSMError

        api = API.from_file(
            SIMPLE_GREETING_FSM,
            model=MODEL,
            max_tokens=100,
        )
        try:
            conv_id, _ = api.start_conversation()

            results = {"success": 0, "blocked": 0}
            other: list[BaseException] = []
            lock = threading.Lock()
            barrier = threading.Barrier(2)

            def worker(msg):
                try:
                    barrier.wait(timeout=5)
                    api.converse(msg, conv_id)
                    outcome = "success"
                except FSMError as e:
                    if "already being processed" not in str(e):
                        with lock:
                            other.append(e)
                        return
                    outcome = "blocked"
                except Exception as e:  # BrokenBarrierError, live LLM errors
                    with lock:
                        other.append(e)
                    return
                with lock:
                    results[outcome] += 1

            threads = [
                threading.Thread(target=worker, args=(m,), daemon=True)
                for m in ("Hello!", "Hi!")
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=120)
            if any(t.is_alive() for t in threads):
                pytest.skip(f"live turn did not finish in time: {results}")
            if other:
                pytest.skip(
                    f"non-guard live error, guard not measured: "
                    f"{[type(e).__name__ + ': ' + str(e)[:120] for e in other]}"
                )

            # Both threads reached a guard outcome: at least one ran, and no
            # outcome other than success/blocked occurred.
            assert results["success"] >= 1, results
            assert results["success"] + results["blocked"] == 2, results
        finally:
            api.close()


# ---------------------------------------------------------------------------
# Test: Classification Extension
# ---------------------------------------------------------------------------


@requires_ollama
class TestClassificationIntegration:
    """End-to-end classification using Ollama."""

    def test_single_intent_classification(self):
        """Classify a simple message into a single intent."""
        from fsm_llm import (
            ClassificationSchema,
            Classifier,
            IntentDefinition,
        )

        def run():
            schema = ClassificationSchema(
                intents=[
                    IntentDefinition(
                        name="greeting", description="User is greeting or saying hello"
                    ),
                    IntentDefinition(
                        name="farewell", description="User is saying goodbye"
                    ),
                    IntentDefinition(
                        name="question", description="User is asking a question"
                    ),
                ],
                fallback_intent="question",
            )

            classifier = Classifier(schema=schema, model=MODEL, temperature=0.1)
            result = classifier.classify("Hello, how are you?")

            assert result.intent in {"greeting", "farewell", "question"}
            assert 0.0 <= result.confidence <= 1.0

        _retry(run)
