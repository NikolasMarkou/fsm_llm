"""Tests for Strands-adapted features: schema enforcement, invocation state, streaming, resume from a log."""

from __future__ import annotations

from pathlib import Path

import pytest

from fsm_llm import API, FSMError, HandlerTiming, WorkingMemory
from fsm_llm.core.definitions import (
    ResponseGenerationResponse,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.logging import logger as _fsm_logger
from fsm_llm.runtime.stores import SessionProjection

# ================================================================
# Helpers
# ================================================================


def _minimal_fsm_dict(name: str = "test") -> dict:
    """Minimal valid FSM definition for testing."""
    return {
        "name": name,
        "description": "Test FSM",
        "initial_state": "start",
        "persona": "Test bot",
        "states": {
            "start": {
                "id": "start",
                "description": "Start state",
                "purpose": "Begin conversation",
                "response_instructions": "Say hello",
                "transitions": [
                    {
                        "target_state": "end",
                        "description": "Move to end",
                        "conditions": [
                            {
                                "description": "Always",
                                "logic": {"==": [1, 1]},
                            }
                        ],
                    }
                ],
            },
            "end": {
                "id": "end",
                "description": "End state",
                "purpose": "End conversation",
                "response_instructions": "Say goodbye",
                "transitions": [],
            },
        },
    }


class MockLLM(LLMInterface):
    """Mock LLM that returns canned responses."""

    def __init__(self, response_text: str = "Hello!"):
        self.response_text = response_text
        self.last_request = None

    def generate_response(self, request):
        self.last_request = request
        return ResponseGenerationResponse(
            message=self.response_text,
            message_type="response",
        )

    def generate_response_stream(self, request):
        self.last_request = request
        for word in self.response_text.split():
            yield word + " "

    def extract_field(self, request):
        from fsm_llm.core.definitions import FieldExtractionResponse

        return FieldExtractionResponse(
            field_name=request.field_name,
            value="test",
            confidence=1.0,
        )


# ================================================================
# Feature #12: Schema-Enforced Output
# ================================================================


class TestSchemaEnforcedOutput:
    """Tests for response_format on ResponseGenerationRequest."""


# ================================================================
# Feature #11: Invocation State (Hidden Metadata Buffer)
# ================================================================


class TestInvocationState:
    """Tests for hidden metadata buffer in WorkingMemory."""


# ================================================================
# Feature #2: Response Streaming
# ================================================================


class TestResponseStreaming:
    """Tests for streaming response generation."""


# ================================================================
# Resume from a directory log: state, no start side effects, WorkingMemory
# ================================================================


def _api(directory: Path, name: str = "test", llm: MockLLM | None = None) -> API:
    return API(
        fsm_definition=_minimal_fsm_dict(name),
        llm_interface=llm or MockLLM(),
        event_log=directory,
    )


def _advance_off_start(
    directory: Path, name: str = "test", memory: WorkingMemory | None = None
) -> tuple[API, str]:
    """Build an API on a directory log, attach *memory*, move the FSM off `start` to `end`.

    The log records a working memory with the state of a turn boundary, so it is attached
    before the turn.
    """
    api = _api(directory, name)
    conv_id, _ = api.start_conversation()
    if memory is not None:
        api.fsm_manager.instances[conv_id].context.working_memory = memory
    api.converse("go", conv_id)
    # The always-true start->end transition is rule-deterministic.
    assert api.get_current_state(conv_id) == "end"
    return api, conv_id


def _bad_state(api: API) -> SessionProjection:
    return SessionProjection(
        conversation_id="conv-bad", fsm_id=api.fsm_id, current_state="does_not_exist"
    )


class TestResumeRoundTrip:
    """A resume reinstates the logged state, fires no start-of-conversation side effect and
    brings the WorkingMemory buffers back."""

    def test_resume_roundtrip(self, tmp_path: Path):
        """A new API over the same directory resumes in the logged state with the
        WorkingMemory the conversation had."""
        wm = WorkingMemory()
        wm.set("core", "resume_marker", "alive")
        api, conv_id = _advance_off_start(tmp_path, memory=wm)
        api.close()

        api2 = _api(tmp_path)
        rid, state = api2.resume(conv_id)

        assert rid == conv_id and state.current_state == "end"
        assert api2.get_current_state(rid) == "end"
        restored_wm = api2.fsm_manager.instances[rid].context.working_memory
        assert restored_wm is not None
        assert restored_wm.get("core", "resume_marker") == "alive"

    def test_a_restore_of_a_bad_state_leaks_nothing(self):
        """A projection naming a state the definition lacks raises ``FSMError`` and leaves
        no half-registered conversation."""
        api = API(fsm_definition=_minimal_fsm_dict(), llm_interface=MockLLM())
        with pytest.raises(FSMError):
            api._restore_conversation(_bad_state(api), lambda new_id: None)
        assert len(api.conversation_stacks) == 0
        assert len(api.fsm_manager.instances) == 0

    def test_a_failed_restore_fires_end_conversation_once(self):
        """The teardown of a failed restore fires END_CONVERSATION handlers exactly once, as
        any failed conversation setup does, and the original ``FSMError`` propagates."""
        api = API(fsm_definition=_minimal_fsm_dict(), llm_interface=MockLLM())
        end_calls: list[int] = []
        api.register_handler(
            api.create_handler("count_end")
            .at(HandlerTiming.END_CONVERSATION)
            .do(lambda ctx: end_calls.append(1) or {})
        )
        with pytest.raises(FSMError):
            api._restore_conversation(_bad_state(api), lambda new_id: None)
        assert end_calls == [1]
        assert len(api.conversation_stacks) == 0

    def test_resume_has_no_side_effects(self, tmp_path: Path):
        """A resume fires NO START_CONVERSATION handler and makes NO Pass-2 greeting call."""
        api, conv_id = _advance_off_start(tmp_path)
        api.close()

        start_calls: list[int] = []
        resume_llm = MockLLM("GREETING")
        api2 = _api(tmp_path, llm=resume_llm)
        api2.register_handler(
            api2.create_handler("count_start")
            .at(HandlerTiming.START_CONVERSATION)
            .do(lambda ctx: start_calls.append(1) or {})
        )
        resume_llm.last_request = None  # greeting spy baseline
        api2.resume(conv_id)

        assert start_calls == []
        assert resume_llm.last_request is None

    def test_a_hidden_buffer_stays_hidden_after_a_resume(self, tmp_path: Path):
        """A custom hidden buffer survives a resume AND stays hidden from aggregate views;
        a secret-looking entry comes back as the placeholder the log stored."""
        wm = WorkingMemory(
            buffers=("core", "scratch"),
            hidden_buffers=frozenset({"scratch"}),
        )
        wm.set("core", "name", "Alice")
        wm.set("scratch", "note", "kept apart")
        wm.set("scratch", "token", "sk-xyz")
        api, conv_id = _advance_off_start(tmp_path, memory=wm)
        api.close()

        api2 = _api(tmp_path)
        rid, _ = api2.resume(conv_id)
        restored_wm = api2.fsm_manager.instances[rid].context.working_memory

        assert restored_wm.get("scratch", "note") == "kept apart"
        assert restored_wm.get("scratch", "token") == "<redacted>"
        all_data = restored_wm.get_all_data()
        assert "note" not in all_data and "token" not in all_data
        assert "name" in all_data


class TestResumeFsmIdMismatch:
    """A resume logs a WARNING (it does not fail) when the logged ``fsm_id`` is not the one
    of the resuming API. Two definitions can share their state names and still differ:
    ``process_fsm_definition`` hashes the whole definition, ``name`` included."""

    def test_mismatched_fsm_id_warns_but_still_resumes(self, tmp_path: Path):
        api_a, conv_id = _advance_off_start(tmp_path, "fsm-a")
        api_a.close()
        api_b = _api(tmp_path, "fsm-b")
        assert api_a.fsm_id != api_b.fsm_id

        # The library disables its own logger at import: enable it or the sink collects nothing.
        _fsm_logger.enable("fsm_llm")
        records: list[dict] = []
        sink_id = _fsm_logger.add(
            lambda message: records.append(message.record), level="WARNING"
        )
        try:
            rid, _state = api_b.resume(conv_id)
        finally:
            _fsm_logger.remove(sink_id)
            _fsm_logger.disable("fsm_llm")

        assert api_b.get_current_state(rid) == "end"
        warnings = [r for r in records if r["level"].name == "WARNING"]
        assert len(warnings) == 1, [str(r["message"]) for r in records]
        msg = str(warnings[0]["message"])
        assert "fsm_id" in msg
        assert api_a.fsm_id in msg
        assert api_b.fsm_id in msg


class TestSnapshotSessionsAreGone:
    """The snapshot keyword is refused by name and the snapshot methods do not exist: a
    conversation is continued from the event log."""

    def test_the_session_store_keyword_is_refused_by_name(self):
        for settings in ({"llm_interface": MockLLM()}, {"model": "some-model"}):
            with pytest.raises(TypeError) as refused:
                API(_minimal_fsm_dict(), session_store=object(), **settings)
            message = str(refused.value)
            assert "'session_store'" in message
            assert "event_log=" in message and "resume(" in message

    def test_the_snapshot_names_are_not_public(self):
        import fsm_llm

        for name in ("save_session", "load_session", "restore_session"):
            assert not hasattr(API, name), name
        for name in ("SessionState", "SessionStore", "FileSessionStore"):
            assert not hasattr(fsm_llm, name), name
