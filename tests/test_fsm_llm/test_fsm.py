from __future__ import annotations

import threading
from typing import Any
from unittest.mock import MagicMock

import pytest

from fsm_llm.core.definitions import (
    FSMContext,
    FSMDefinition,
    FSMError,
    FSMInstance,
    ResponseGenerationResponse,
)
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.core.verify import FSMValidator
from fsm_llm.engine.api.conversation import API
from fsm_llm.engine.fsm.manager import FSMManager
from fsm_llm.llm import LLMInterface
from tests.test_fsm_llm.support import (
    _JOIN_TIMEOUT_S,
    _a2026_09_22_api,
    _blocked_fsm,
    _join_all,
    _mock_llm,
    configure_mock_extract_field,
)

# Test fixtures


@pytest.fixture
def valid_fsm_data():
    """Fixture for a valid FSM definition."""
    return {
        "name": "Test FSM",
        "description": "A test FSM for unit testing",
        "version": "4.0",
        "initial_state": "welcome",
        "persona": "A friendly AI assistant",
        "states": {
            "welcome": {
                "id": "welcome",
                "description": "Welcome state",
                "conversation": {
                    "purpose": "Welcome the user",
                    "response_instructions": "Greet the user warmly",
                },
                "transitions": [
                    {
                        "target_state": "collect_name",
                        "description": "Transition to name collection",
                        "priority": 1,
                    }
                ],
            },
            "collect_name": {
                "id": "collect_name",
                "description": "Name collection state",
                "conversation": {
                    "purpose": "Collect user's name",
                    "extraction_instructions": "Extract the user's name from their input",
                    "required_context_keys": ["name"],
                },
                "transitions": [
                    {
                        "target_state": "farewell",
                        "description": "Transition to farewell",
                        "conditions": [
                            {
                                "description": "Name has been provided",
                                "requires_context_keys": ["name"],
                            }
                        ],
                        "priority": 1,
                    }
                ],
            },
            "farewell": {
                "id": "farewell",
                "description": "Farewell state",
                "conversation": {
                    "purpose": "Say goodbye to the user",
                    "response_instructions": "Say goodbye using the user's name",
                },
                "transitions": [],  # Terminal state
            },
        },
    }


@pytest.fixture
def invalid_fsm_data_missing_initial():
    """Fixture for an invalid FSM definition with missing initial state."""
    return {
        "name": "Invalid FSM",
        "description": "An invalid FSM for unit testing",
        "version": "4.0",
        "initial_state": "non_existent_state",  # This state doesn't exist
        "states": {
            "welcome": {
                "id": "welcome",
                "description": "Welcome state",
                "conversation": {
                    "purpose": "Welcome the user",
                },
                "transitions": [],
            }
        },
    }


@pytest.fixture
def invalid_fsm_data_orphaned_state():
    """Fixture for an invalid FSM definition with an orphaned state."""
    return {
        "name": "Invalid FSM",
        "description": "An invalid FSM for unit testing",
        "version": "4.0",
        "initial_state": "welcome",
        "states": {
            "welcome": {
                "id": "welcome",
                "description": "Welcome state",
                "conversation": {
                    "purpose": "Welcome the user",
                },
                "transitions": [],  # No transitions to other states
            },
            "orphaned": {
                "id": "orphaned",
                "description": "Orphaned state",
                "conversation": {
                    "purpose": "This state is orphaned",
                },
                "transitions": [],
            },
        },
    }


@pytest.fixture
def mock_llm_interface():
    """Fixture for a mocked LLM interface for the 2-pass architecture."""
    mock_interface = MagicMock(spec=LLMInterface)

    # Mock response generation response
    mock_response_generation = ResponseGenerationResponse(
        message="Hello John! Nice to meet you.",
        reasoning="Generated greeting using extracted name",
    )

    # Set up the mock methods
    mock_interface.generate_response.return_value = mock_response_generation

    configure_mock_extract_field(mock_interface, {"name": "John"})

    return mock_interface


# Actual tests


def test_fsm_definition_validation_invalid_initial(invalid_fsm_data_missing_initial):
    """Test validation of an invalid FSM definition with missing initial state."""
    # Create a validator for the invalid FSM data
    validator = FSMValidator(invalid_fsm_data_missing_initial)

    # Run validation
    result = validator.validate()

    # Verify validation results
    assert not result.is_valid
    assert len(result.errors) > 0
    assert any("Initial state" in error for error in result.errors)


def test_conversation_context_missing_keys():
    """Test context missing keys functionality."""
    context = FSMContext()
    context.update({"name": "John", "email": "john@example.com"})

    # Test key presence via data dict
    assert "name" in context.data
    assert "email" in context.data
    assert "age" not in context.data

    # Test missing keys detection via set difference
    required = {"name", "age", "phone"}
    missing = required - set(context.data.keys())
    assert "age" in missing
    assert "phone" in missing
    assert "name" not in missing


class TestGetConversationDataFiltering:
    """Tests for internal key filtering in get_conversation_data()."""


class TestGetConversationDataNestedFiltering:
    """The internal-prefix filter applies at EVERY nesting level (D-010).

    Both clauses matter together: a fix that recursed but dropped the whole
    nested dict would pass the "secret is gone" clause while destroying the
    caller's data, and a fix that kept everything would pass the "sibling
    survives" clause while leaking. Neither clause alone pins the behaviour.
    """

    @staticmethod
    def _manager_with(data):
        import threading
        from unittest.mock import Mock

        from fsm_llm.core.definitions import FSMContext

        manager = FSMManager(llm_interface=Mock(spec=LLMInterface))
        context = FSMContext()
        context.data.update(data)
        manager.instances["conv-1"] = FSMInstance(
            fsm_id="f", current_state="start", context=context
        )
        # get_conversation_data now snapshots under the per-conversation lock,
        # which production always creates alongside the instance. Register it so
        # this fixture reflects the create-together / remove-together invariant
        # the read path (and L11) now enforce.
        manager._conversation_locks["conv-1"] = threading.RLock()
        return manager

    def test_depth_bound_is_fail_closed_and_shared_with_the_sibling_filters(self):
        """A container past the bound is DROPPED, never returned unfiltered.

        The bound is pinned against ``clean_context_keys`` rather than against a
        hardcoded number, so re-declaring a local depth limit in ``engine/fsm/helpers.py``
        fails this test (D-011: one bound for every context filter).
        """
        from fsm_llm.constants import MAX_CONTEXT_FILTER_DEPTH
        from fsm_llm.context import clean_context_keys

        # Build {"n": {"n": ... {"payload": {"_secret": "x"}}}} with the payload
        # dict sitting exactly one level past the bound.
        payload = {"_secret": "x", "kept": "y"}
        too_deep = payload
        for _ in range(MAX_CONTEXT_FILTER_DEPTH + 1):
            too_deep = {"n": too_deep}

        manager = self._manager_with(dict(too_deep))
        data = manager.get_conversation_data("conv-1")

        # Walk to the deepest surviving level: the payload must be gone whole,
        # not present-and-unfiltered.
        cursor = data
        for _ in range(MAX_CONTEXT_FILTER_DEPTH):
            cursor = cursor["n"]
        assert cursor == {}, f"container past the bound survived: {cursor!r}"

        # Same input, same disposition as the two sibling filters.
        assert data == clean_context_keys(dict(too_deep), "conv-1")

    def test_matched_keys_are_dropped_not_redacted(self):
        """This site DROPS; ``context.filtering.redact_context`` is the redactor (D-010)."""
        manager = self._manager_with({"user": {"_internal_note": "secret"}})

        data = manager.get_conversation_data("conv-1")

        assert "_internal_note" not in data["user"]
        assert "<redacted>" not in repr(data)


class TestAFailedTurnAndAHostWrite:
    """A failed turn is re-raised with its cause, and ``update_conversation_context``
    writes the keys itself."""

    def _manager(self, fsm_definition, llm_interface):
        return FSMManager(
            fsm_loader=lambda fid: fsm_definition,
            llm_interface=llm_interface,
            transition_evaluator=TransitionEvaluator(fsm_definition),
        )

    def test_an_unexpected_turn_failure_is_an_fsm_error_chained_from_it(
        self, sample_fsm_definition_v2, mock_llm2_interface
    ):
        manager = self._manager(sample_fsm_definition_v2, mock_llm2_interface)
        conv_id, _ = manager.start_conversation("test-fsm")
        original = RuntimeError("pipeline exploded")

        def _explode(*args, **kwargs):
            raise original

        manager._pipeline.process = _explode
        with pytest.raises(FSMError) as exc_info:
            manager.process_message(conv_id, "hello")

        assert exc_info.value.__cause__ is original
        # the user message of the failed turn is not left in the history
        history = manager.instances[conv_id].context.conversation.exchanges
        assert not any("hello" in str(exchange) for exchange in history)

    def test_update_context_writes_the_keys_and_keeps_the_others(
        self, sample_fsm_definition_v2, mock_llm2_interface
    ):
        manager = self._manager(sample_fsm_definition_v2, mock_llm2_interface)
        conv_id, _ = manager.start_conversation("test-fsm")
        manager.instances[conv_id].context.data["existing_key"] = "pre_call_value"
        manager.instances[conv_id].context.data["untouched"] = 1

        manager.update_conversation_context(
            conv_id, {"existing_key": "post_call_value", "brand_new_key": "added"}
        )

        data = manager.get_conversation_data(conv_id)
        assert data["existing_key"] == "post_call_value"
        assert data["brand_new_key"] == "added"
        assert data["untouched"] == 1


class TestAMismatchedGateReleaseSurfaces:
    def test_a_mismatched_release_in_update_context_surfaces(self, monkeypatch):
        """The gate is ticket-owned, so a release that raises is a defect: it is no longer
        swallowed (``except RuntimeError: pass``)."""
        from fsm_llm.testing import MockLLM2Interface
        from tests.test_fsm_llm.support import _TWO_STATE

        api = API.from_definition(_TWO_STATE, llm_interface=MockLLM2Interface())
        cid, _ = api.start_conversation()
        gate = api.fsm_manager._conversation_locks[cid]
        real_release = gate.release

        def mismatched(*args, **kwargs):
            real_release(*args, **kwargs)
            raise RuntimeError("mismatched release")

        monkeypatch.setattr(gate, "release", mismatched)
        with pytest.raises(RuntimeError, match="mismatched release"):
            api.fsm_manager.update_conversation_context(cid, {"k": 1})


class TestTheManagerTakesNoHandlerKeyword:
    @pytest.mark.parametrize("keyword", ["handler_system", "handler_error_mode"])
    def test_a_handler_keyword_is_refused_by_name_with_what_replaces_it(
        self, keyword, mock_llm2_interface
    ):
        with pytest.raises(TypeError) as refused:
            FSMManager(llm_interface=mock_llm2_interface, **{keyword: None})

        message = str(refused.value)
        assert f"FSMManager() takes no '{keyword}' argument" in message
        assert "event log" in message and "`call`" in message

    def test_any_other_unknown_keyword_is_a_plain_type_error(self, mock_llm2_interface):
        with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
            FSMManager(llm_interface=mock_llm2_interface, bogus=1)

    def test_the_manager_has_no_handler_registration(self, mock_llm2_interface):
        manager = FSMManager(llm_interface=mock_llm2_interface)

        assert not hasattr(manager, "register_handler")
        assert not hasattr(manager, "handler_system")


class TestManagerNeedsAnInterface:
    def test_no_llm_interface_is_refused_at_construction(self):
        from fsm_llm.engine.fsm.manager import FSMManager

        with pytest.raises(ValueError, match="llm_interface is required"):
            FSMManager(llm_interface=None)


class TestStep4CacheSizeValidation:
    """Review concern 4: a cache bound below 1 made every start fail with a
    cryptic popitem error; it is now rejected at construction."""

    def test_step_4_1_api_rejects_cache_size_zero_at_construction(self):
        with pytest.raises(ValueError, match="max_fsm_cache_size"):
            API.from_definition(
                _blocked_fsm(), llm_interface=_mock_llm(), max_fsm_cache_size=0
            )


class _Step14Tracker:
    """Per-thread held-lock stacks plus a shared log of every acquire."""

    def __init__(self) -> None:
        self._local = threading.local()
        self._guard = threading.Lock()
        self.acquires: list[tuple[str, tuple[str, ...]]] = []

    def held(self) -> list[str]:
        if not hasattr(self._local, "held"):
            self._local.held = []
        return self._local.held

    def record(self, name: str) -> None:
        with self._guard:
            self.acquires.append((name, tuple(self.held())))

    def under_cache_lock(self) -> list[tuple[str, tuple[str, ...]]]:
        with self._guard:
            return [(n, h) for n, h in self.acquires if "cache" in h]


class _Step14Lock:
    """Recording wrapper; a blocking acquire is bounded so a deadlock fails."""

    def __init__(self, inner: Any, name: str, tracker: _Step14Tracker) -> None:
        self._inner = inner
        self._name = name
        self._tracker = tracker

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        self._tracker.record(self._name)
        if blocking and timeout == -1:
            timeout = _JOIN_TIMEOUT_S
        got = self._inner.acquire(blocking, timeout)
        if blocking and not got:
            raise AssertionError(f"{self._name} not acquired: possible deadlock")
        if got:
            self._tracker.held().append(self._name)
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


class _Step14ConvLocks(dict):
    def __init__(self, tracker: _Step14Tracker, existing: dict) -> None:
        super().__init__()
        self._tracker = tracker
        for key, value in existing.items():
            self[key] = value

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, _Step14Lock(value, f"conv:{key}", self._tracker))


class TestStep14CacheLock:
    def test_cache_hit_does_not_take_manager_lock(self):
        api = _a2026_09_22_api()
        conv_id, _ = api.start_conversation()
        manager = api.fsm_manager
        manager.get_fsm_definition(api.fsm_id)
        tracker = _Step14Tracker()
        manager._lock = _Step14Lock(manager._lock, "manager", tracker)

        fsm_def = manager.get_fsm_definition(api.fsm_id)
        state = manager.resolve_state_definition(manager.instances[conv_id], conv_id)

        assert fsm_def is api.fsm_definition
        assert state.id == "start"
        assert [n for n, _ in tracker.acquires if n == "manager"] == []

    def test_lock_order_under_concurrent_start_and_converse(self):
        api = _a2026_09_22_api()
        manager = api.fsm_manager
        convs = [api.start_conversation()[0] for _ in range(3)]
        tracker = _Step14Tracker()
        manager._lock = _Step14Lock(manager._lock, "manager", tracker)
        manager._fsm_cache_lock = _Step14Lock(manager._fsm_cache_lock, "cache", tracker)
        manager._conversation_locks = _Step14ConvLocks(
            tracker, manager._conversation_locks
        )
        inner_loader = manager.fsm_loader
        loader_held: list[tuple[str, ...]] = []

        def _loader(fsm_id: str) -> FSMDefinition:
            loader_held.append(tuple(tracker.held()))
            return inner_loader(fsm_id)

        manager.fsm_loader = _loader
        stop = threading.Event()
        errors: list[BaseException] = []

        def _guarded(fn) -> Any:
            def _run() -> None:
                try:
                    fn()
                except BaseException as exc:  # surfaced below
                    errors.append(exc)

            return threading.Thread(target=_run, daemon=True)

        def _evict() -> None:
            while not stop.is_set():
                with manager._fsm_cache_lock:
                    manager.fsm_cache.clear()

        def _start() -> None:
            for _ in range(10):
                api.start_conversation()

        def _converse(conv_id: str) -> Any:
            def _run() -> None:
                for i in range(10):
                    api.converse(f"turn {i}", conv_id)

            return _run

        evictor = _guarded(_evict)
        workers = [_guarded(_start) for _ in range(2)]
        workers += [_guarded(_converse(c)) for c in convs]
        evictor.start()
        for t in workers:
            t.start()
        _join_all(workers)
        stop.set()
        _join_all([evictor])

        assert errors == []
        assert loader_held, "the evictor never forced a cache miss"
        assert all("cache" not in held for held in loader_held)
        assert tracker.under_cache_lock() == []


class TestFailedStartArms:
    """Both calls between the registration and the greeting of a start, and the three ways
    each can fail: nothing stays registered, and only an unexpected error is wrapped."""
