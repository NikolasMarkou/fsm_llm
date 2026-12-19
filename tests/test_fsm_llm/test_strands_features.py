"""Tests for Strands-adapted features: schema enforcement, invocation state, streaming, session persistence."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from fsm_llm import (
    API,
    FileSessionStore,
    FSMError,
    HandlerTiming,
    SessionState,
    WorkingMemory,
)
from fsm_llm.core.definitions import (
    ResponseGenerationResponse,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.logging import logger as _fsm_logger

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
# Feature #9: Session Persistence
# ================================================================


class TestSessionPersistence:
    """Tests for SessionStore and FileSessionStore."""

    def test_file_session_store_load_missing(self):
        """Loading a non-existent session returns None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            assert store.load("nonexistent") is None

    def test_file_session_store_path_traversal_safety(self):
        """Path traversal attempts are rejected with ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            state = SessionState(
                conversation_id="test",
                fsm_id="f",
                current_state="start",
            )
            with pytest.raises(ValueError, match="Invalid session_id"):
                store.save("../etc/passwd", state)

    def test_api_no_session_store_raises(self):
        """save_session raises when no store is configured."""
        mock_llm = MockLLM()
        api = API(
            fsm_definition=_minimal_fsm_dict(),
            llm_interface=mock_llm,
        )
        conv_id, _ = api.start_conversation()
        with pytest.raises(Exception, match="No session store"):
            api.save_session(conv_id)


# ================================================================
# Session restore round-trip: state (C3) + suppress side effects (H9)
# + WorkingMemory persistence (H10)
# ================================================================


class TestSessionRestoreRoundTrip:
    """restore_session must reinstate saved state, not re-fire start-of-
    conversation side effects, and round-trip WorkingMemory buffers."""

    def _advance_off_start(self, store):
        """Build an API, move the FSM off `start` to `end`, return (api, conv_id)."""
        api = API(
            fsm_definition=_minimal_fsm_dict(),
            llm_interface=MockLLM(),
            session_store=store,
        )
        conv_id, _ = api.start_conversation()
        api.converse("go", conv_id)
        # The always-true start->end transition is rule-deterministic.
        assert api.get_current_state(conv_id) == "end"
        return api, conv_id

    def test_restore_roundtrip(self):
        """Restored current_state == saved state AND a WM buffer value survives.

        RED before the fix: restore restarted the FSM at `initial_state`
        ("start") and never persisted WorkingMemory.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            api, conv_id = self._advance_off_start(store)

            wm = WorkingMemory()
            wm.set("core", "resume_marker", "alive")
            api.fsm_manager.instances[conv_id].context.working_memory = wm
            api.save_session(conv_id)

            api2 = API(
                fsm_definition=_minimal_fsm_dict(),
                llm_interface=MockLLM(),
                session_store=store,
            )
            result = api2.restore_session(conv_id)
            assert result is not None
            rid, restored_state = result

            assert restored_state.current_state == "end"
            assert api2.get_current_state(rid) == "end"

            restored_wm = api2.fsm_manager.instances[rid].context.working_memory
            assert restored_wm is not None
            assert restored_wm.get("core", "resume_marker") == "alive"

    def test_restore_bad_state(self):
        """A session naming a nonexistent state raises FSMError (guard)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            api = API(
                fsm_definition=_minimal_fsm_dict(),
                llm_interface=MockLLM(),
                session_store=store,
            )
            store.save(
                "conv-bad",
                SessionState(
                    conversation_id="conv-bad",
                    fsm_id=api.fsm_id,
                    current_state="does_not_exist",
                ),
            )
            with pytest.raises(FSMError):
                api.restore_session("conv-bad")

    def test_restore_bad_state_no_leak(self):
        """A failed restore (nonexistent saved state) must NOT leak a
        half-registered conversation.

        RED before the NC1 fix: restore_session registers the conversation
        via start_conversation(_suppress_start=True), replays history/WM,
        then set_conversation_state raises FSMError -- but nothing tears the
        just-created conversation down, so conversation_stacks /
        fsm_manager.instances both grow by 1 and the
        leaked conv_id is invisible to the caller (never returned).
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            api = API(
                fsm_definition=_minimal_fsm_dict(),
                llm_interface=MockLLM(),
                session_store=store,
            )
            store.save(
                "conv-bad",
                SessionState(
                    conversation_id="conv-bad",
                    fsm_id=api.fsm_id,
                    current_state="does_not_exist",
                ),
            )

            before_active = len(api.conversation_stacks)
            before_stacks = len(api.conversation_stacks)
            before_instances = len(api.fsm_manager.instances)

            with pytest.raises(FSMError):
                api.restore_session("conv-bad")

            # No half-restored conversation may survive the failure.
            assert len(api.conversation_stacks) == before_active
            assert len(api.conversation_stacks) == before_stacks
            assert len(api.fsm_manager.instances) == before_instances

    def test_restore_failure_fires_end_conversation_once(self):
        """Behavior pin (reviewer C2): the NC1 teardown fires END_CONVERSATION
        handlers EXACTLY ONCE on a failed restore. This is intentional and
        consistent with engine/fsm/starts.py:_cleanup_after_failed_start (prior plan D-006):
        any failed conversation setup fires END on teardown. Pinning it here so a
        future change that silently stops firing END handlers -- or double-fires
        them -- on the restore-failure path is caught. Also re-asserts no leak and
        that the original FSMError still propagates.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            api = API(
                fsm_definition=_minimal_fsm_dict(),
                llm_interface=MockLLM(),
                session_store=store,
            )
            end_calls: list[int] = []
            handler = (
                api.create_handler("count_end")
                .at(HandlerTiming.END_CONVERSATION)
                .do(lambda ctx: end_calls.append(1) or {})
            )
            api.register_handler(handler)

            store.save(
                "conv-bad",
                SessionState(
                    conversation_id="conv-bad",
                    fsm_id=api.fsm_id,
                    current_state="does_not_exist",
                ),
            )

            before_active = len(api.conversation_stacks)

            with pytest.raises(FSMError):
                api.restore_session("conv-bad")

            # END_CONVERSATION handler fired exactly once during teardown...
            assert end_calls == [1], (
                "restore-failure teardown must fire END_CONVERSATION exactly once "
                "(consistent with _cleanup_after_failed_start / D-006)"
            )
            # ...and no conversation leaked.
            assert len(api.conversation_stacks) == before_active

    def test_restore_no_side_effects(self):
        """restore_session fires NO START_CONVERSATION handler and burns NO
        Pass-2 greeting."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            api, conv_id = self._advance_off_start(store)
            api.save_session(conv_id)

            start_calls: list[int] = []
            restore_llm = MockLLM("GREETING")
            api2 = API(
                fsm_definition=_minimal_fsm_dict(),
                llm_interface=restore_llm,
                session_store=store,
            )
            handler = (
                api2.create_handler("count_start")
                .at(HandlerTiming.START_CONVERSATION)
                .do(lambda ctx: start_calls.append(1) or {})
            )
            api2.register_handler(handler)

            restore_llm.last_request = None  # greeting spy baseline
            result = api2.restore_session(conv_id)

            assert result is not None
            assert start_calls == []  # H9: no START_CONVERSATION handler fired
            assert restore_llm.last_request is None  # H9: no Pass-2 greeting call

    def test_restore_legacy_file(self):
        """An old-shape session dict (no working_memory key) still loads and
        restores (backward compatibility)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            api = API(
                fsm_definition=_minimal_fsm_dict(),
                llm_interface=MockLLM(),
                session_store=store,
            )
            legacy = {
                "conversation_id": "legacy-1",
                "fsm_id": api.fsm_id,
                "current_state": "end",
                "context_data": {"name": "Alice"},
                "conversation_history": [],
                "stack_depth": 1,
            }
            (Path(tmpdir) / "legacy-1.json").write_text(
                json.dumps(legacy), encoding="utf-8"
            )

            result = api.restore_session("legacy-1")
            assert result is not None
            rid, _ = result
            assert api.get_current_state(rid) == "end"
            # Nothing to restore: WM stays at its default None.
            assert api.fsm_manager.instances[rid].context.working_memory is None

    def test_restore_hidden_buffer_stays_hidden(self):
        """A custom hidden buffer survives save/restore AND stays hidden from
        aggregate views (D-032 downgrade guard)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            api, conv_id = self._advance_off_start(store)

            wm = WorkingMemory(
                buffers=("core", "secret"),
                hidden_buffers=frozenset({"secret"}),
            )
            wm.set("core", "name", "Alice")
            wm.set("secret", "token", "sk-xyz")
            api.fsm_manager.instances[conv_id].context.working_memory = wm
            api.save_session(conv_id)

            api2 = API(
                fsm_definition=_minimal_fsm_dict(),
                llm_interface=MockLLM(),
                session_store=store,
            )
            rid, _ = api2.restore_session(conv_id)
            restored_wm = api2.fsm_manager.instances[rid].context.working_memory

            assert restored_wm.get("secret", "token") == "sk-xyz"
            all_data = restored_wm.get_all_data()
            assert "token" not in all_data
            assert "name" in all_data


class TestRestoreSessionFsmIdMismatch:
    """restore_session must WARNING-log (not hard-fail) when a restored
    session's ``fsm_id`` does not match the restoring API instance's own
    ``fsm_id`` (item 3 / D-011).

    Two distinct FSM definitions can legitimately share a state name (both
    of ``_minimal_fsm_dict``'s two variants below use "start"/"end") while
    still being different FSMs -- ``process_fsm_definition`` hashes the
    whole definition dict, including ``name``, so a differing ``name`` alone
    is enough to produce a different ``fsm_id`` without any state-shape
    difference. That is exactly the collision `restore_session` cannot see
    from ``current_state`` validation alone.
    """

    @staticmethod
    def _advance_and_save(store, fsm_name):
        api = API(
            fsm_definition=_minimal_fsm_dict(fsm_name),
            llm_interface=MockLLM(),
            session_store=store,
        )
        conv_id, _ = api.start_conversation()
        api.converse("go", conv_id)
        assert api.get_current_state(conv_id) == "end"
        api.save_session(conv_id)
        return api, conv_id

    def test_mismatched_fsm_id_warns_but_still_restores(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            api_a, conv_id = self._advance_and_save(store, "fsm-a")

            api_b = API(
                fsm_definition=_minimal_fsm_dict("fsm-b"),
                llm_interface=MockLLM(),
                session_store=store,
            )
            # Distinct FSMs (different fsm_id) that happen to share the
            # "start"/"end" state names -- the exact collision this test
            # targets.
            assert api_a.fsm_id != api_b.fsm_id

            # The library disables its own logger namespace at import time
            # (`logging.py`'s `logger.disable("fsm_llm")`); without
            # re-enabling it here the sink below would collect nothing and
            # the assertion below would pass for the wrong reason.
            _fsm_logger.enable("fsm_llm")
            records: list[dict] = []
            sink_id = _fsm_logger.add(
                lambda message: records.append(message.record), level="WARNING"
            )
            try:
                result = api_b.restore_session(conv_id)
            finally:
                _fsm_logger.remove(sink_id)
                _fsm_logger.disable("fsm_llm")

            # Restore must still succeed -- fsm_id drift is not a hard-fail.
            assert result is not None
            rid, _restored_state = result
            assert api_b.get_current_state(rid) == "end"

            warnings = [r for r in records if r["level"].name == "WARNING"]
            assert len(warnings) == 1, (
                f"expected exactly 1 fsm_id-mismatch WARNING, got "
                f"{len(warnings)}: {[str(r['message']) for r in records]}"
            )
            msg = str(warnings[0]["message"])
            assert "fsm_id" in msg
            assert api_a.fsm_id in msg
            assert api_b.fsm_id in msg

    def test_file_overwritten_in_place_warns_on_restore(self):
        """D-016 / review-iter-2.md CRITICAL 1 regression (reviewer's own
        live probe, reproduced as a unit test): a session saved under an
        `API` built from an FSM FILE PATH (``API.from_file``, the
        documented primary/CLI construction path) must still trigger the
        fsm_id mismatch WARNING when that same path is later overwritten
        in place with a semantically different FSM and restored via a
        second `API` built from the same path. Pre-D-016, `fsm_id` was
        `fsm_file_{path}` -- content-independent -- so this scenario fired
        ZERO warnings; the raw-dict-path test above never exercised it.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            fsm_path = Path(tmpdir) / "fsm.json"
            fsm_path.write_text(
                json.dumps(_minimal_fsm_dict("Alpha")), encoding="utf-8"
            )

            store = FileSessionStore(tmpdir)
            api_alpha = API.from_file(
                str(fsm_path), llm_interface=MockLLM(), session_store=store
            )
            conv_id, _ = api_alpha.start_conversation()
            api_alpha.converse("go", conv_id)
            assert api_alpha.get_current_state(conv_id) == "end"
            api_alpha.save_session(conv_id)

            # Overwrite the SAME path in place with a semantically
            # different FSM -- same "start"/"end" state names, different
            # content -- exactly the reviewer's live-probe scenario.
            fsm_path.write_text(
                json.dumps(_minimal_fsm_dict("Omega")), encoding="utf-8"
            )
            api_omega = API.from_file(
                str(fsm_path), llm_interface=MockLLM(), session_store=store
            )

            assert api_alpha.fsm_id != api_omega.fsm_id

            _fsm_logger.enable("fsm_llm")
            records: list[dict] = []
            sink_id = _fsm_logger.add(
                lambda message: records.append(message.record), level="WARNING"
            )
            try:
                result = api_omega.restore_session(conv_id)
            finally:
                _fsm_logger.remove(sink_id)
                _fsm_logger.disable("fsm_llm")

            # Restore still succeeds -- WARNING, not hard-fail (D-011).
            assert result is not None
            warnings = [r for r in records if r["level"].name == "WARNING"]
            assert len(warnings) == 1, (
                f"expected exactly 1 fsm_id-mismatch WARNING, got "
                f"{len(warnings)}: {[str(r['message']) for r in records]}"
            )
            assert "fsm_id" in str(warnings[0]["message"])
