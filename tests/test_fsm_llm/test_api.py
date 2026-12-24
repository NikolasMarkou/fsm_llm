"""
Robust test suite for the FSM-LLM API class with enhanced 2-pass architecture.

This test file uses proper FSMDefinition objects and handles Pydantic default values
to ensure tests match real-world usage scenarios with the new architecture.
"""

from __future__ import annotations

import inspect
import json
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from fsm_llm.core.definitions import (
    FSMDefinition,
    FSMError,
    ResponseGenerationResponse,
    State,
    StateNotFoundError,
    Transition,
    TransitionCondition,
)
from fsm_llm.core.transition_evaluator import TransitionEvaluatorConfig
from fsm_llm.engine.api.conversation import API
from fsm_llm.engine.kinds import ConversationExecutor
from fsm_llm.engine.roles import RoleCatalog
from fsm_llm.llm import LiteLLMInterface, LLMInterface
from fsm_llm.logging import logger
from fsm_llm.testing import MockLLM2Interface
from tests.conftest import EveryReadLater, bind_api_clock, current_timing_factor
from tests.test_fsm_llm.support import (
    _JOIN_TIMEOUT_S,
    _TWO_STATE,
    _a2026_09_22_api,
    _blocked_fsm,
    _c3_fsm,
    _join_all,
    _mock_llm,
    _reentry_fsm,
    _Session,
)
from tests.test_fsm_llm.test_llm_complete import _Provider, _reply
from tests.test_fsm_llm.test_llm_state import _tool_fsm

# ======================================================================
# ROBUST FIXTURES WITH COMPLETE FSM DEFINITIONS
# ======================================================================


@pytest.fixture
def complete_simple_fsm():
    """Fixture for a complete simple FSM with all Pydantic defaults."""
    greeting_state = State(
        id="greeting",
        description="Greeting state",
        conversation={
            "purpose": "Greet the user and ask for their name",
            "required_context_keys": ["name"],
            "extraction_instructions": "Extract the user's name from their input",
            "response_instructions": "Greet the user warmly and ask for their name if not provided",
        },
        transitions=[
            Transition(
                target_state="farewell",
                description="Move to farewell when name is collected",
                conditions=[
                    TransitionCondition(
                        description="Name has been provided",
                        requires_context_keys=["name"],
                    )
                ],
                priority=1,
                llm_description="User has provided their name",
            )
        ],
    )

    farewell_state = State(
        id="farewell",
        description="Farewell state",
        conversation={
            "purpose": "Say goodbye to the user",
            "response_instructions": "Say a personalized goodbye using the user's name",
        },
        transitions=[],  # Terminal state
    )

    return FSMDefinition(
        name="Simple Greeting FSM",
        description="A simple greeting FSM for testing",
        version="4.0",
        initial_state="greeting",
        persona="A friendly assistant who loves meeting new people",
        states={"greeting": greeting_state, "farewell": farewell_state},
    )


@pytest.fixture
def complete_simple_fsm_dict():
    """Fixture for simple FSM as a complete dictionary with all required fields."""
    return {
        "name": "Simple Greeting FSM",
        "description": "A simple greeting FSM for testing",
        "version": "4.0",
        "initial_state": "greeting",
        "persona": "A friendly assistant who loves meeting new people",
        "states": {
            "greeting": {
                "id": "greeting",
                "description": "Greeting state",
                "conversation": {
                    "purpose": "Greet the user and ask for their name",
                    "required_context_keys": ["name"],
                    "extraction_instructions": "Extract the user's name from their input",
                    "response_instructions": "Greet the user warmly and ask for their name if not provided",
                },
                "transitions": [
                    {
                        "target_state": "farewell",
                        "description": "Move to farewell when name is collected",
                        "conditions": [
                            {
                                "description": "Name has been provided",
                                "requires_context_keys": ["name"],
                                "logic": None,
                                "evaluation_priority": 100,
                            }
                        ],
                        "priority": 1,
                        "llm_description": "User has provided their name",
                    }
                ],
            },
            "farewell": {
                "id": "farewell",
                "description": "Farewell state",
                "conversation": {
                    "purpose": "Say goodbye to the user",
                    "required_context_keys": None,
                    "extraction_instructions": None,
                    "response_instructions": "Say a personalized goodbye using the user's name",
                },
                "transitions": [],  # Terminal state
            },
        },
    }


@pytest.fixture
def complex_fsm():
    """Fixture for a more complex FSM definition."""
    start_state = State(
        id="start",
        description="Starting state",
        conversation={
            "purpose": "Initialize the conversation",
            "response_instructions": "Welcome the user and explain the process",
        },
        transitions=[
            Transition(
                target_state="collect_info",
                description="Move to information collection",
                priority=1,
            )
        ],
    )

    collect_info_state = State(
        id="collect_info",
        description="Information collection state",
        conversation={
            "purpose": "Collect user information",
            "required_context_keys": ["user_name", "email"],
            "extraction_instructions": "Extract the user's name and email address",
            "response_instructions": "Ask for missing information politely",
        },
        transitions=[
            Transition(
                target_state="process",
                description="Process the collected information",
                conditions=[
                    TransitionCondition(
                        description="All required info collected",
                        requires_context_keys=["user_name", "email"],
                    )
                ],
                priority=1,
            ),
            Transition(
                target_state="error_handling", description="Handle errors", priority=2
            ),
        ],
    )

    process_state = State(
        id="process",
        description="Processing state",
        conversation={
            "purpose": "Process the user information",
            "response_instructions": "Confirm processing and provide status updates",
        },
        transitions=[
            Transition(
                target_state="complete", description="Complete the process", priority=1
            )
        ],
    )

    error_state = State(
        id="error_handling",
        description="Error handling state",
        conversation={
            "purpose": "Handle any errors that occurred",
            "response_instructions": "Apologize for the error and offer help",
        },
        transitions=[
            Transition(
                target_state="collect_info",
                description="Return to information collection",
                priority=1,
            )
        ],
    )

    complete_state = State(
        id="complete",
        description="Completion state",
        conversation={
            "purpose": "Process is complete",
            "response_instructions": "Thank the user and summarize what was accomplished",
        },
        transitions=[],  # Terminal state
    )

    return FSMDefinition(
        name="Complex FSM",
        description="A complex FSM for advanced testing",
        version="4.0",
        initial_state="start",
        persona="A professional consultant who guides users through complex processes",
        states={
            "start": start_state,
            "collect_info": collect_info_state,
            "process": process_state,
            "error_handling": error_state,
            "complete": complete_state,
        },
    )


@pytest.fixture
def mock_llm_interface():
    """Fixture for a mocked LLM interface using the new 2-pass architecture."""
    from fsm_llm.core.definitions import FieldExtractionResponse

    mock_interface = Mock(spec=LLMInterface)

    # Mock response generation response
    mock_response_generation = ResponseGenerationResponse(
        message="Hello TestUser! Nice to meet you. What can I help you with today?",
        reasoning="Generated greeting using extracted name",
    )

    # Mock field extraction (new primary path)
    mock_data = {"name": "TestUser"}

    def _mock_extract_field(request):
        value = mock_data.get(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=0.95 if value is not None else 0.0,
            reasoning="Mock field extraction",
            is_valid=value is not None,
        )

    mock_interface.extract_field.side_effect = _mock_extract_field

    # Set up method returns
    mock_interface.generate_response.return_value = mock_response_generation

    return mock_interface


@pytest.fixture
def temp_fsm_file(complete_simple_fsm_dict):
    """Fixture for a temporary FSM file with complete definition."""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".json", delete=False
    ) as f:
        json.dump(complete_simple_fsm_dict, f, indent=2)
        temp_path = f.name

    yield temp_path

    # Cleanup
    Path(temp_path).unlink(missing_ok=True)


# ======================================================================
# ROBUST FSM DEFINITION PROCESSING TESTS
# ======================================================================


class TestRobustFSMDefinitionProcessing:
    """Test FSM definition processing with proper handling of Pydantic defaults."""

    def test_invalid_fsm_dict_validation(self):
        """Test that invalid FSM dictionaries are properly rejected."""
        # Missing required fields
        invalid_fsm1 = {
            "name": "Invalid FSM"
            # Missing description, initial_state, states
        }

        with pytest.raises(ValueError, match="Invalid FSM definition dictionary"):
            API.process_fsm_definition(invalid_fsm1)

        # Invalid state structure
        invalid_fsm2 = {
            "name": "Invalid FSM",
            "description": "Invalid state structure",
            "initial_state": "bad_state",
            "states": {
                "bad_state": {
                    "id": "bad_state",
                    "description": "Bad state",
                    "conversation": {},  # Missing required purpose field
                }
            },
        }

        with pytest.raises(ValueError, match="Invalid FSM definition dictionary"):
            API.process_fsm_definition(invalid_fsm2)


# ======================================================================
# ROBUST INITIALIZATION TESTS
# ======================================================================


class TestRobustInitialization:
    """Test API initialization with proper FSM definition handling."""


# ======================================================================
# ROBUST CONVERSATION TESTS
# ======================================================================


class TestRobustConversations:
    """Test conversations with properly validated FSM definitions."""


# ======================================================================
# FSM STACKING TESTS
# ======================================================================


class TestFSMStacking:
    """Test FSM stacking functionality with new architecture."""


# ======================================================================
# COMPARISON TESTS
# ======================================================================


class TestFSMDefinitionEquivalence:
    """Test that different input formats produce equivalent results."""


# ======================================================================
# EDGE CASE TESTS
# ======================================================================


class TestRobustEdgeCases:
    """Test edge cases with proper FSM validation."""

    # Verify transition evaluation mode


# ======================================================================
# PERFORMANCE AND INTEGRATION TESTS
# ======================================================================


class TestPerformanceAndIntegration:
    """Test performance characteristics and integration points."""


class TestSameConversationReentrancyIsBounded:
    def test_code_inside_a_turn_that_calls_converse_raises_and_does_not_nest(self):
        from fsm_llm.core.definitions import FSMError

        seen: list[BaseException] = []
        with _Session(_reentry_fsm()) as s:
            armed = {"on": True}

            def completion(**kwargs):
                # the provider call of the turn: host code that runs inside it
                if armed["on"]:
                    armed["on"] = False
                    try:
                        s.api.converse("nested", s.cid)
                    except FSMError as e:
                        seen.append(e)
                return s.provider.completion(**kwargs)

            with patch(
                "fsm_llm.llm.providers.litellm.completion", side_effect=completion
            ):
                s.api.converse("hello", s.cid)
            assert len(seen) == 1
            assert "already being processed" in str(seen[0])
            # the nested call never ran: its message is nowhere in the history
            users = [
                m["user"] for m in s.api.get_conversation_history(s.cid) if "user" in m
            ]
            assert users == ["hello"]

    def test_update_context_and_a_turn_work_after_a_failed_turn(self):
        from fsm_llm.core.definitions import FSMError

        with _Session(_reentry_fsm()) as s:
            s.provider.down = True
            with pytest.raises(FSMError):
                s.api.converse("hello", s.cid)
            s.api.update_context(s.cid, {"error_seen": True})
            assert s.api.get_data(s.cid).get("error_seen") is True

    def test_guard_is_released_after_a_failed_turn(self):
        from fsm_llm.core.definitions import FSMError

        with _Session(_reentry_fsm()) as s:
            s.provider.down = True
            with pytest.raises(FSMError):
                s.api.converse("hello", s.cid)
            s.provider.down = False
            assert s.api.converse("again", s.cid)

    def test_abandoned_stream_releases_the_guard(self):
        with _Session(_reentry_fsm()) as s:
            gen = s.api.converse_stream("hello", s.cid)
            next(gen)
            gen.close()
            assert s.api.converse("after close", s.cid)
            gen2 = s.api.converse_stream("hello", s.cid)
            next(gen2)
            del gen2  # CPython closes an unreferenced generator
            assert s.api.converse("after del", s.cid)

    def test_never_iterated_stream_does_not_hold_the_guard(self):
        with _Session(_reentry_fsm()) as s:
            _unused = s.api.converse_stream("hello", s.cid)
            assert s.api.converse("meanwhile", s.cid)
            del _unused

    def test_converse_between_stream_iterations_raises(self):
        """Documented D-018 cost: an open stream owns its conversation."""
        from fsm_llm.core.definitions import FSMError

        with _Session(_reentry_fsm()) as s:
            gen = s.api.converse_stream("hello", s.cid)
            next(gen)
            with pytest.raises(FSMError, match="already being processed"):
                s.api.converse("interleaved", s.cid)
            gen.close()


@contextmanager
def _c12_turn_holding(api: API, frame_id: str, max_hold: float | None = None):
    """Hold ``frame_id``'s conversation lock on another thread, as a running
    turn does. Released on exit, or after ``max_hold`` seconds (default 3 s
    times ``current_timing_factor()``) so a regression that waits for the lock
    cannot hang the test."""
    if max_hold is None:
        max_hold = 3.0 * current_timing_factor()
    lock = api.fsm_manager._conversation_locks[frame_id]
    held, done = threading.Event(), threading.Event()

    def _hold() -> None:
        with lock:
            held.set()
            done.wait(max_hold)

    worker = threading.Thread(target=_hold, daemon=True)
    worker.start()
    assert held.wait(5.0)
    try:
        yield
    finally:
        done.set()
        worker.join(5.0)


def _c12_api() -> tuple[API, list[str]]:
    """An API whose manager records the id of every frame it ended."""
    ends: list[str] = []
    api = API.from_definition(_c3_fsm(), llm_interface=_mock_llm())
    end = api.fsm_manager.end_conversation

    def recording(conversation_id, *args, **kwargs):
        end(
            conversation_id, *args, **kwargs
        )  # a refused end raises and records nothing
        ends.append(conversation_id)

    api.fsm_manager.end_conversation = recording
    return api, ends


@pytest.fixture
def _c12_short_lock_timeout():
    with patch(
        "fsm_llm.engine.fsm.snapshots.END_CONVERSATION_LOCK_TIMEOUT_SECONDS", 0.2
    ):
        yield


@pytest.fixture
def _later_every_read(monkeypatch: pytest.MonkeyPatch) -> EveryReadLater:
    """The idle sweep ends a conversation when ``now - last_access >
    max_idle_seconds``, so a sweep with ``max_idle_seconds=0`` needs a clock that has
    moved since each conversation started: ``time.monotonic()`` ticks every 15.6 ms on
    Windows before Python 3.13 and a run of fast calls reads the same value (CI run
    44028115098)."""
    clock = EveryReadLater()
    bind_api_clock(monkeypatch, clock)
    return clock


@pytest.mark.usefixtures("_c12_short_lock_timeout")
class TestStep14_1:
    """Review-iter-1 W2: the C12 refusal on the API path."""

    def test_c12_api_end_conversation_propagates_lock_timeout(self, timing_factor):
        import time

        api, ends = _c12_api()
        conv_id, _ = api.start_conversation(initial_context={"note": "n"})
        frame_id = api._get_current_fsm_conversation_id(conv_id)
        with _c12_turn_holding(api, frame_id):
            started = time.monotonic()
            with pytest.raises(FSMError, match="still"):
                api.end_conversation(conv_id)
            # Bounded by the (patched) lock timeout at every step, never by
            # the holder releasing after 3 s (both scaled by the same factor).
            assert time.monotonic() - started < 2.0 * timing_factor
        assert ends == []
        assert frame_id in api.fsm_manager.instances
        assert conv_id in api.list_active_conversations()

    def test_c12_api_bookkeeping_intact_after_refusal_and_retry_succeeds(self):
        api, ends = _c12_api()
        conv_id, _ = api.start_conversation(initial_context={"note": "n"})
        child_def = _c3_fsm().model_copy(update={"name": "child"})
        api.push_fsm(conv_id, child_def, inputs=["note"])
        child_id = api._get_current_fsm_conversation_id(conv_id)
        assert child_id != conv_id
        for held in (child_id, conv_id):
            with _c12_turn_holding(api, held):
                with pytest.raises(FSMError, match="still"):
                    api.end_conversation(conv_id)
            # Nothing the API tracks was dropped by the refusal.
            assert conv_id in api.list_active_conversations()
            assert api.get_stack_depth(conv_id) == (2 if held == child_id else 1)
            assert api._get_current_fsm_conversation_id(conv_id) == (
                child_id if held == child_id else conv_id
            )
            assert conv_id in api._last_accessed
            assert conv_id not in api._ended_conversations
            assert api.get_data(conv_id)["note"] == "n"
            assert api.has_conversation_ended(conv_id) is False
        # The child frame ended before the root refused; the root is intact.
        assert child_id not in api.fsm_manager.instances
        assert ends == [child_id]
        # Retry after the turn: ends normally and the ended cache answers.
        api.end_conversation(conv_id)
        assert api.list_active_conversations() == []
        assert conv_id not in api.fsm_manager.instances
        assert ends == [child_id, conv_id]
        assert api.get_data(conv_id)["note"] == "n"
        assert api.has_conversation_ended(conv_id) is True

    def test_c12_cleanup_sweep_continues_past_a_refusal(self, _later_every_read):
        api, ends = _c12_api()
        busy_id, _ = api.start_conversation()
        idle_ids = [api.start_conversation()[0] for _ in range(2)]
        with _c12_turn_holding(api, busy_id):
            cleaned = api.cleanup_stale_conversations(max_idle_seconds=0)
        assert sorted(cleaned) == sorted(idle_ids)
        assert api.list_active_conversations() == [busy_id]
        assert busy_id in api.fsm_manager.instances
        # close() also logs and continues per conversation, then ends the rest.
        other_id, _ = api.start_conversation()
        with _c12_turn_holding(api, busy_id):
            api.close()
        assert api.list_active_conversations() == [busy_id]
        assert other_id not in api.fsm_manager.instances
        assert api.cleanup_stale_conversations(max_idle_seconds=0) == [busy_id]
        assert sorted(ends) == sorted([*idle_ids, other_id, busy_id])


def _c12_pathological_graph() -> list[Any]:
    """Review pass 2 p2_cyc.py: a 3-way aliased 14-level list chain with a
    back-edge (a cycle that is itself heavily aliased)."""
    nodes: list[list[Any]] = [[] for _ in range(14)]
    for i in range(13):
        nodes[i].extend([nodes[i + 1]] * 3)
    nodes[13].append(nodes[0])
    return nodes[0]


class TestStep14_2:
    """Review pass 2 concern 1 (API half): only the lock-timeout refusal
    (``ConversationBusyError``) blocks ``API.end_conversation``; any other
    failure of the ended-cache snapshot is logged and the end proceeds."""

    @pytest.mark.usefixtures("_c12_short_lock_timeout")
    def test_c12_refusal_is_conversation_busy_error(self):
        import fsm_llm
        from fsm_llm import ConversationBusyError

        assert issubclass(ConversationBusyError, FSMError)
        assert "ConversationBusyError" in fsm_llm.__all__
        api, _ = _c12_api()
        conv_id, _ = api.start_conversation()
        with _c12_turn_holding(api, conv_id):
            with pytest.raises(ConversationBusyError):
                api.fsm_manager.end_conversation(conv_id)
            with pytest.raises(ConversationBusyError):
                api.end_conversation(conv_id)
        assert conv_id in api.list_active_conversations()

    def test_c12_end_proceeds_when_snapshot_fails(self):
        api, ends = _c12_api()
        conv_id, _ = api.start_conversation()
        with patch.object(
            api.fsm_manager, "get_end_snapshot", side_effect=RuntimeError("boom")
        ):
            api.end_conversation(conv_id)
        assert api.list_active_conversations() == []
        assert conv_id not in api.fsm_manager.instances
        assert ends == [conv_id]
        assert conv_id not in api._ended_conversations


class _ParkOnWrite(dict):
    """Parks the cache write for ``key`` until ``release`` is set."""

    def __init__(self, key: str) -> None:
        super().__init__()
        self.key = key
        self.entered = threading.Event()
        self.release = threading.Event()

    def __setitem__(self, k, v) -> None:
        if k == self.key:
            self.entered.set()
            self.release.wait(timeout=_JOIN_TIMEOUT_S)
        super().__setitem__(k, v)


class _MeetOnEvict(dict):
    """The first two evictions meet on a barrier before popping, so two
    unsynchronised ends pick the same oldest key."""

    def __init__(self) -> None:
        super().__init__()
        self.barrier = threading.Barrier(2, timeout=0.5)

    def pop(self, *args):
        try:
            self.barrier.wait()
        except threading.BrokenBarrierError:
            pass
        return super().pop(*args)


class TestStep2EndedCacheRace:
    """P0-1: ``_ended_conversations`` is written, evicted and read only under
    ``API._stack_lock``."""


class TestStep2GetterFallbacks:
    """P1-4 / P1-5: all four conversation getters share one fallback rule."""

    def test_p1_4_has_conversation_ended_unknown_id_is_false(self):
        assert _a2026_09_22_api().has_conversation_ended("never-started") is False

    def test_step_2_1_has_conversation_ended_state_resolution_failure_raises(
        self,
    ):
        """Review concern 2: a live conversation whose state resolution fails
        must raise, not report "not ended"."""
        api = _a2026_09_22_api()
        conv_id, _ = api.start_conversation()

        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise StateNotFoundError("gone")

        with patch.object(
            api.fsm_manager, "resolve_state_definition", side_effect=_boom
        ):
            with pytest.raises(StateNotFoundError):
                api.has_conversation_ended(conv_id)

    def test_p1_5_not_found_fsm_error_without_cache_reraises_original(self):
        api = _a2026_09_22_api()
        conv_id, _ = api.start_conversation()
        err = FSMError(f"Conversation {conv_id} not found")
        with patch.object(api.fsm_manager, "get_conversation_data", side_effect=err):
            with pytest.raises(FSMError) as info:
                api.get_data(conv_id)
        assert info.value is err


class _LockOrderTracker:
    """Records, per thread, which tracked locks are held, and every time the
    manager ``_lock`` is acquired while a ``conv_lock`` is held."""

    def __init__(self) -> None:
        self._local = threading.local()
        self.violations: list[str] = []

    def held(self) -> list[str]:
        if not hasattr(self._local, "held"):
            self._local.held = []
        return self._local.held


class _RecordingLock:
    """Wraps a Lock/RLock; blocking acquires are bounded so a real deadlock
    fails the test instead of hanging the suite."""

    def __init__(self, inner: Any, name: str, tracker: _LockOrderTracker) -> None:
        self._inner = inner
        self._name = name
        self._tracker = tracker

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        held = self._tracker.held()
        if self._name == "manager" and any(h.startswith("conv:") for h in held):
            self._tracker.violations.append(f"_lock under {held}")
        if blocking and timeout == -1:
            timeout = _JOIN_TIMEOUT_S
        got = self._inner.acquire(blocking, timeout)
        if blocking and not got:
            raise AssertionError(f"{self._name} not acquired: possible deadlock")
        if got:
            held.append(self._name)
        return got

    def release(self, *ticket: Any) -> None:
        self._tracker.held().remove(self._name)
        self._inner.release(*ticket)

    def current_ticket(self) -> Any:
        return self._inner.current_ticket()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc: Any) -> None:
        self.release()


class _WrapNewLocks(dict):
    """``_conversation_locks`` replacement that wraps each new conv_lock."""

    def __init__(self, tracker: _LockOrderTracker) -> None:
        super().__init__()
        self._tracker = tracker

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, _RecordingLock(value, f"conv:{key}", self._tracker))


def _restore(api: API, **overrides: Any) -> str:
    """Start a conversation through the one restore body from a prepared projection."""
    from fsm_llm.runtime.stores import SessionProjection

    fields: dict[str, Any] = {
        "conversation_id": "saved",
        "fsm_id": api.fsm_id,
        "current_state": "start",
        "context_data": {"name": "Ada"},
        "conversation_history": [{"user": "hi"}, {"system": "hello"}],
        "conversation_summary": "earlier: talked about tea",
        "provenance": {"name": {"turn": 1}},
        "working_memory": {"buffers": {"core": {"k": "v"}}},
    }
    fields.update(overrides)
    return api._restore_conversation(SessionProjection(**fields), lambda new_id: None)


def _restored_instance(api: API, conv_id: str) -> Any:
    fsm_id = api._get_current_fsm_conversation_id(conv_id)
    return api.fsm_manager.instances[fsm_id]


class TestStep3RestoreLockOrder:
    def test_p0_3_restore_never_takes_manager_lock_under_conv_lock(self):
        api = _a2026_09_22_api()
        tracker = _LockOrderTracker()
        manager = api.fsm_manager
        manager._lock = _RecordingLock(manager._lock, "manager", tracker)
        manager._conversation_locks = _WrapNewLocks(tracker)

        outcome: dict[str, Any] = {}

        def _run() -> None:
            try:
                outcome["result"] = _restore(api)
            except BaseException as exc:  # surfaced below
                outcome["error"] = exc

        worker = threading.Thread(target=_run, daemon=True)
        worker.start()
        _join_all([worker])
        assert "error" not in outcome, outcome.get("error")
        assert tracker.violations == []

        conv_id = outcome["result"]
        inst = _restored_instance(api, conv_id)
        assert inst.context.conversation.summary == "earlier: talked about tea"
        assert api.get_conversation_history(conv_id) == [
            {"user": "hi"},
            {"system": "hello"},
        ]
        from fsm_llm.constants import PROVENANCE_METADATA_KEY

        assert inst.context.metadata[PROVENANCE_METADATA_KEY] == {"name": {"turn": 1}}
        assert inst.context.working_memory.get("core", "k") == "v"

    def test_p0_3_api_has_no_manager_lock_reach_in(self):
        import ast
        import importlib
        import inspect
        import pkgutil

        import fsm_llm.engine.api as api_package

        # The API is a package since step 81: read every module, the facade included.
        modules = [
            api_package,
            *(
                importlib.import_module(f"{api_package.__name__}.{info.name}")
                for info in pkgutil.iter_modules(api_package.__path__)
            ),
        ]
        assert len(modules) >= 8
        reach_ins = [
            f"{module.__name__}:{node.lineno}: fsm_manager.{node.attr}"
            for module in modules
            for node in ast.walk(ast.parse(inspect.getsource(module)))
            if isinstance(node, ast.Attribute)
            and node.attr in {"_lock", "_conversation_locks", "instances"}
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "fsm_manager"
        ]
        assert reach_ins == []

    def test_p0_3_seed_on_unknown_conversation_raises_fsm_error(self):
        api = _a2026_09_22_api()
        with pytest.raises(FSMError, match="not found"):
            api.fsm_manager.seed_restored_conversation(
                "no-such-id",
                summary=None,
                history=[{"user": "hi"}],
                provenance=None,
                working_memory=None,
            )

    def test_p0_3_missing_summary_leaves_fresh_summary(self):
        api = _a2026_09_22_api()
        conv_id = _restore(api, conversation_summary=None)
        assert _restored_instance(api, conv_id).context.conversation.summary is None

    def test_p0_3_null_buffers_mean_default_buffers(self):
        from fsm_llm.memory import DEFAULT_BUFFERS

        api = _a2026_09_22_api()
        conv_id = _restore(api, working_memory={"buffers": None})
        wm = _restored_instance(api, conv_id).context.working_memory
        assert set(wm.list_buffers()) == set(DEFAULT_BUFFERS)

    def test_p0_3_explicit_empty_buffers_are_honoured(self):
        api = _a2026_09_22_api()
        conv_id = _restore(api, working_memory={"buffers": {}, "hidden_buffers": []})
        wm = _restored_instance(api, conv_id).context.working_memory
        assert wm.list_buffers() == []
        assert wm.hidden_buffers == frozenset()

    def test_p0_3_seed_failure_tears_down_the_new_conversation(self):
        api = _a2026_09_22_api()
        before = set(api.conversation_stacks)
        with patch.object(
            api.fsm_manager,
            "seed_restored_conversation",
            side_effect=FSMError("seed failed"),
            create=True,
        ):
            with pytest.raises(FSMError, match="seed failed"):
                _restore(api)
        assert set(api.conversation_stacks) == before


class TestApiTakesNoHandlerKeyword:
    @pytest.mark.parametrize(
        "keyword", ["handlers", "handler_error_mode", "handler_timeout"]
    )
    def test_a_handler_keyword_is_refused_by_name_with_what_replaces_it(self, keyword):
        with pytest.raises(TypeError) as refused:
            API.from_definition(
                _blocked_fsm(), llm_interface=_mock_llm(), **{keyword: None}
            )

        message = str(refused.value)
        assert f"API() takes no '{keyword}' argument" in message
        assert "event log" in message and "`call`" in message

    def test_the_api_has_no_handler_registration(self):
        api = API.from_definition(_blocked_fsm(), llm_interface=_mock_llm())

        for name in (
            "register_handler",
            "register_handlers",
            "create_handler",
            "handler_system",
        ):
            assert not hasattr(api, name), name

    def test_a_run_context_takes_no_handler_timeout_setting(self):
        from fsm_llm.engine.context import RunContext

        with pytest.raises(ValueError, match="handler_timeout"):
            RunContext(api_settings={"handler_timeout": 1.0})


# (class, kwarg) -> (API kwarg, non-default value factory, read-back from API)
class _NoTargets:
    """A resolver that resolves nothing (a second implementer of the ``TargetResolver`` Protocol)."""

    def resolve_target(self, target_id, *, conversation_id=None):
        return None


_REACHABLE = {
    ("FSMManager", "llm_interface"): (
        "llm_interface",
        None,  # identity: the mock passed to every API below
        lambda api: api.fsm_manager.llm_interface,
    ),
    ("FSMManager", "max_history_size"): (
        "max_history_size",
        lambda: 7,
        lambda api: api.fsm_manager.max_history_size,
    ),
    ("FSMManager", "max_message_length"): (
        "max_message_length",
        lambda: 1234,
        lambda api: api.fsm_manager.max_message_length,
    ),
    ("FSMManager", "max_fsm_cache_size"): (
        "max_fsm_cache_size",
        lambda: 3,
        lambda api: api.fsm_manager._max_fsm_cache_size,
    ),
    ("FSMManager", "transition_evaluator"): (
        "transition_config",
        TransitionEvaluatorConfig,
        lambda api: api.fsm_manager.transition_evaluator.config,
    ),
    # a mapping is checked, then copied read-only: the read-back is equal, not
    # the same object (see the Mapping branch of the round-trip test)
    ("FSMManager", "executors"): (
        "executors",
        lambda: {"conversation": ConversationExecutor()},
        lambda api: api.fsm_manager._pipeline._executors,
    ),
    # the resolver of the call kind (plan baa37f40 step 10): kept by identity
    ("FSMManager", "targets"): (
        "targets",
        lambda: _NoTargets(),
        lambda api: api.fsm_manager._pipeline.target_resolver,
    ),
    # the role catalog (plan 32019baf step 9): kept by identity
    ("FSMManager", "roles"): (
        "roles",
        lambda: RoleCatalog(),
        lambda api: api.fsm_manager._pipeline.role_catalog,
    ),
    # the tool source of the one namespace (plan 31d45e86 step 6): kept by identity
    ("FSMManager", "tools"): (
        "tools",
        lambda: __import__("fsm_llm.tools", fromlist=["ToolRegistry"]).ToolRegistry(),
        lambda api: api.fsm_manager._pipeline.tools,
    ),
}


_EXEMPT = {
    ("FSMManager", "fsm_loader"): "API builds its own loader over fsm_definition "
    "and the push_fsm temp definitions; a caller loader would bypass both",
    ("FSMManager", "data_extraction_prompt_builder"): "API constructs "
    "default-config prompt builders; custom builders need FSMManager directly",
    ("FSMManager", "response_generation_prompt_builder"): "API constructs "
    "default-config prompt builders; custom builders need FSMManager directly",
    ("FSMManager", "field_extraction_prompt_builder"): "API constructs "
    "default-config prompt builders; custom builders need FSMManager directly",
}


def _init_kwargs(cls: type) -> set[str]:
    return {
        n
        for n, p in inspect.signature(cls.__init__).parameters.items()
        if n != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    }


def _sweep_fsm() -> dict[str, Any]:
    return {
        "name": "sweep",
        "description": "d",
        "initial_state": "a",
        "states": {
            "a": {
                "id": "a",
                "description": "a",
                "conversation": {
                    "purpose": "a",
                    "response_instructions": "hi",
                },
            }
        },
    }


class TestHistoryAndLengthLimitsAreValidatedAtConstruction:
    """F-AF-04: a bad limit used to fail every start_conversation instead."""


class TestStartConversationErrorContract:
    """F-AF-05 (type) and F-AF-12 (falsy ``initial_context``)."""

    def test_a_value_error_passes_through_like_push_and_pop(self, monkeypatch):
        api = API.from_definition(_TWO_STATE, llm_interface=MockLLM2Interface())

        def boom(*args, **kwargs):
            raise ValueError("bad value")

        monkeypatch.setattr(api.fsm_manager, "start_conversation", boom)
        with pytest.raises(ValueError, match="bad value") as caught:
            api.start_conversation()
        assert not isinstance(caught.value, FSMError)

    def test_an_unexpected_error_is_still_wrapped(self, monkeypatch):
        api = API.from_definition(_TWO_STATE, llm_interface=MockLLM2Interface())

        def boom(*args, **kwargs):
            raise RuntimeError("kaput")

        monkeypatch.setattr(api.fsm_manager, "start_conversation", boom)
        with pytest.raises(FSMError, match="Failed to start conversation: kaput"):
            api.start_conversation()


class TestStreamFailureIsLoggedLikeTheSyncTurn:
    """F-AF-09: a failing stream turn left no ERROR line, the sync turn did."""

    def _failing_api(self, monkeypatch):
        api = API.from_definition(
            _TWO_STATE, llm_interface=MockLLM2Interface(response_text="x")
        )
        cid, _ = api.start_conversation()

        def boom(*args, **kwargs):
            raise RuntimeError("pipeline exploded")

        monkeypatch.setattr(api.fsm_manager._pipeline, "aprocess", boom)
        monkeypatch.setattr(api.fsm_manager._pipeline, "aprocess_stream", boom)
        return api, cid

    def _error_records(self, run):
        records: list[str] = []
        logger.enable("fsm_llm")
        sink_id = logger.add(lambda msg: records.append(str(msg)), level="ERROR")
        try:
            with pytest.raises(FSMError, match="Failed to process message"):
                run()
        finally:
            logger.remove(sink_id)
            logger.disable("fsm_llm")
        return records

    def test_sync_turn_logs_the_failure(self, monkeypatch):
        api, cid = self._failing_api(monkeypatch)
        records = self._error_records(lambda: api.converse("hi", cid))
        assert any("pipeline exploded" in r for r in records)

    def test_stream_turn_logs_the_failure(self, monkeypatch):
        api, cid = self._failing_api(monkeypatch)
        records = self._error_records(lambda: list(api.converse_stream("hi", cid)))
        assert any("pipeline exploded" in r for r in records)


class TestPathDefinitionIsAcceptedEverywhere:
    """F-AF-19: ``API(Path)`` was refused while ``API.from_file(Path)`` worked."""

    @pytest.fixture
    def fsm_path(self, tmp_path):
        path = tmp_path / "fsm.json"
        path.write_text(json.dumps(_TWO_STATE), encoding="utf-8")
        return path


class TestApiRefusesSettingsBesideAnInjectedInterface:
    """Review area 7, concern 1: ``API(llm_interface=..., seed=7)`` dropped
    the seed silently (native_fc's ``agent.seed`` still reported it)."""

    @pytest.mark.parametrize(
        "settings", [{"seed": 7}, {"api_key": "k"}, {"timeout": 5, "caching": True}]
    )
    def test_refused(self, settings: dict[str, Any]):
        with pytest.raises(ValueError, match="takes no LLM settings"):
            API.from_definition(
                _tool_fsm(), llm_interface=MockLLM2Interface(), **settings
            )

    def test_native_fc_seed_with_an_injected_interface_is_refused(self):
        from fsm_llm.agents import ToolRegistry, create_agent

        def echo(x: str) -> str:
            """Echo."""
            return x

        registry = ToolRegistry()
        registry.register_function(echo, name="echo")
        # `Agent` refuses it at construction (the `Agent` path refused it at the first run): the
        # setting is the interface's, so it cannot be given beside one. The provider binding is patched
        # so a regression never sends.
        from fsm_llm.core.definitions import AgentError

        with (
            _Provider(_reply("done")) as provider,
            pytest.raises(AgentError, match="seed"),
        ):
            create_agent(
                "native_fc",
                registry,
                seed=7,
                llm_interface=LiteLLMInterface(model="gpt-4o-mini"),
                model="gpt-4o-mini",
            )
        assert provider.calls == []


class TestApiRefusesEverySettingBesideAnInterface:
    """Pass 8 warning 4: temperature, max_tokens and model beside an injected
    interface were accepted and silently ignored."""

    def test_a_model_on_an_interface_without_one_is_refused(self):
        with pytest.raises(ValueError, match="model"):
            API.from_definition(
                _tool_fsm(), llm_interface=MockLLM2Interface(), model="gpt-4o"
            )


class TestApiSurfaceIsBacked:
    """``_ApiSurface`` (``engine/api/surface.py``, step 81) declares for mypy only what the
    mixins and helpers of ``API`` share. mypy cannot tell that a declaration is backed by
    nothing (a step-81 mutant that declared a member no class defines passed ``make
    type-check``), so this reads it: every declared attribute or method is defined by a class
    of the ``API`` MRO (class level) or assigned as ``self.<name>`` in one of them."""
