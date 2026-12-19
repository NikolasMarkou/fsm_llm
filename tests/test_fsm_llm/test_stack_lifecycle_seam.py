"""Integration-seam regression tests for the FSM stack lifecycle (`API.push_fsm`/`API.pop_fsm`).

T1 (DECISION plan-2026-07-18-80b0bd4d/D-013): `pop_fsm` calls the blocking
`fsm_manager.end_conversation` with `_stack_lock` DELIBERATELY released (see the D-001 narrow-lock
comment in `engine/api/stack.py`), then re-acquires the lock to remove the frame. The old removal predicate was
positional (`inner_stack[-1].conversation_id == current_frame.conversation_id`), so a concurrent
`push_fsm` on the same root id during that window appended a new top frame, the predicate went
False, and the already-ended frame was stranded in the stack forever — permanently bricking the
conversation (`converse` and every later `pop_fsm` fail, since
`_get_current_fsm_conversation_id` keeps returning a torn-down FSMManager conversation).

Determinism contract for the threaded tests in this file:
- NO `time.sleep()` anywhere. Ordering is forced purely with `threading.Barrier` /
  `threading.Event`, both of which the monkeypatched `end_conversation` participates in.
- EVERY `wait()` and `join()` carries an explicit timeout, and the test asserts the wait actually
  returned rather than timing out — so a regression fails loudly instead of hanging CI.
"""

from __future__ import annotations

import threading
import time as _real_time

import pytest

from fsm_llm import FileSessionStore
from fsm_llm.core.definitions import ConversationBusyError, FSMDefinition, FSMError
from fsm_llm.engine.api import stack as stack_module
from fsm_llm.engine.api.conversation import API
from fsm_llm.testing import MockLLM2Interface
from tests.conftest import bind_api_clock
from tests.test_fsm_llm.support import _correction_fsm, _Prov

# Generous relative to the work being done (all in-process, mocked LLM); small enough that a
# genuine regression surfaces as a fast failure rather than a CI hang.
WAIT_TIMEOUT = 10.0


def _make_fsm(name: str) -> FSMDefinition:
    """Two-state FSM: `greeting` -> `farewell` once `user_name` is in context."""
    return FSMDefinition.model_validate(
        {
            "name": name,
            "description": "stack lifecycle seam test FSM",
            "version": "4.1",
            "initial_state": "greeting",
            "states": {
                "greeting": {
                    "id": "greeting",
                    "description": "greeting state",
                    "purpose": "greet the user",
                    "transitions": [
                        {
                            "target_state": "farewell",
                            "description": "user identified",
                            "priority": 100,
                            "conditions": [
                                {
                                    "description": "user_name known",
                                    "requires_context_keys": ["user_name"],
                                }
                            ],
                        }
                    ],
                },
                "farewell": {
                    "id": "farewell",
                    "description": "farewell state",
                    "purpose": "say goodbye",
                    "transitions": [],
                },
            },
        }
    )


@pytest.fixture
def api():
    """API on a mocked 2-pass LLM, closed deterministically after the test."""
    instance = API(fsm_definition=_make_fsm("main"), llm_interface=MockLLM2Interface())
    try:
        yield instance
    finally:
        instance.close()


def _frame_ids(api_instance: API, conversation_id: str) -> list[str]:
    with api_instance._stack_lock:
        return [
            f.conversation_id for f in api_instance.conversation_stacks[conversation_id]
        ]


class TestPopPushRace:
    """SC-1: a forced pop/push interleaving must not strand the ended frame."""


class TestPopKeepsTheFrameWhenTheEndIsRefused:
    """A3 (engine audit 2.1, D-050 and D-053 of plan 8a03483a): ``FSMManager.end_conversation``
    refuses with ``ConversationBusyError`` while a turn holds the child's lock, and tears nothing
    down. ``pop_fsm`` used to drop the frame anyway, so the child was orphaned: no stack entry
    reached it, and ending the root left it alive for good."""

    def test_a_refused_child_end_keeps_the_frame_and_the_root_can_still_end_it(
        self, api, monkeypatch
    ):
        monkeypatch.setattr(
            "fsm_llm.engine.fsm.snapshots.END_CONVERSATION_LOCK_TIMEOUT_SECONDS", 0.2
        )
        conv_id, _ = api.start_conversation()
        api.push_fsm(conv_id, _make_fsm("sub1"))
        child_id = api.get_sub_conversation_id(conv_id)
        child_lock = api.fsm_manager._conversation_locks[child_id]
        turn_started, turn_may_end = threading.Event(), threading.Event()

        def a_turn_on_the_child():
            with child_lock:
                turn_started.set()
                turn_may_end.wait(WAIT_TIMEOUT)

        turn = threading.Thread(target=a_turn_on_the_child, name="child-turn")
        real_read = api._get_frame_context

        def read_then_start_the_turn(frame):
            context = real_read(
                frame
            )  # the pop's context read is done: the turn starts now
            turn.start()
            assert turn_started.wait(WAIT_TIMEOUT)
            return context

        monkeypatch.setattr(api, "_get_frame_context", read_then_start_the_turn)
        try:
            with pytest.raises(ConversationBusyError):
                api.pop_fsm(conv_id)
        finally:
            turn_may_end.set()
            turn.join(WAIT_TIMEOUT)
        assert not turn.is_alive()

        assert (
            api.get_stack_depth(conv_id) == 2
        )  # nothing was torn down: the frame stays
        assert _frame_ids(api, conv_id)[-1] == child_id
        with api._stack_lock:
            assert api._temp_fsm_definitions  # still referenced by that frame
        api.end_conversation(conv_id)  # and the root still reaches and ends the child
        assert api.fsm_manager.instances == {}
        assert api.fsm_manager._conversation_locks == {}

    def test_an_end_that_fails_after_tearing_the_child_down_still_drops_the_frame(
        self, api
    ):
        """The negative control: only a REFUSED end (the instance still registered) keeps the
        frame. An end that tore the child down and then failed drops it, as before, so the stack
        cannot keep a ghost frame."""
        conv_id, _ = api.start_conversation()
        api.push_fsm(conv_id, _make_fsm("sub1"))
        real_end = api.fsm_manager.end_conversation

        def end_then_fail(child_id, *args, **kwargs):
            real_end(child_id, *args, **kwargs)
            raise FSMError("failed after the teardown")

        api.fsm_manager.end_conversation = end_then_fail
        with pytest.raises(FSMError, match="after the teardown"):
            api.pop_fsm(conv_id)
        assert api.get_stack_depth(conv_id) == 1
        assert api.fsm_manager.instances.keys() == {conv_id}


def _seed_call_marks(api, child_id):
    """Fill every per-frame call mark of *child_id* (what settle keeps for a pushed child)."""
    marks = api._call_marks
    marks.ending.add(child_id)
    marks.pushed[child_id] = object()


def _marks_of(api, child_id):
    marks = api._call_marks
    return {
        "ending": child_id in marks.ending,
        "pushed": child_id in marks.pushed,
    }


class TestPopFinishesTheBookkeepingWhenTheEndFailsAfterTheTeardown:
    """E1 and M1 (D-006 of plan 8525c797): an END handler that raises (``handler_error_mode=
    "raise"``) fails ``FSMManager.end_conversation`` AFTER its ``finally`` tore the child down.
    ``pop_fsm`` used to skip the temp-definition release, the ``stack/pop`` event and the
    run and call marks of that frame (and the log then folded to a depth the live stack no
    longer had), and a CLEAN hand pop never forgot the call marks of a frame settle had pushed."""

    @staticmethod
    def _logged_api(tmp_path, raising):
        from fsm_llm import HandlerTiming, create_handler
        from fsm_llm.runtime import EventLog

        log = EventLog(tmp_path / "logs")

        def boom(context):
            if raising[0]:
                raise RuntimeError("end handler boom")

        instance = API(
            fsm_definition=_make_fsm("main"),
            llm_interface=MockLLM2Interface(),
            event_log=log,
            handler_error_mode="raise",
        )
        instance.register_handler(
            create_handler("end_boom").at(HandlerTiming.END_CONVERSATION).do(boom)
        )
        return instance, log

    def test_a_failing_end_handler_after_the_teardown_leaves_a_consistent_ledger(
        self, tmp_path
    ):
        from fsm_llm.runtime.stores import fold_stack

        raising = [False]
        instance, log = self._logged_api(tmp_path, raising)
        try:
            conv_id, _ = instance.start_conversation()
            instance.push_fsm(conv_id, _make_fsm("sub1"))
            child_id = instance.get_sub_conversation_id(conv_id)
            _seed_call_marks(instance, child_id)
            raising[0] = True
            with pytest.raises(FSMError):
                instance.pop_fsm(conv_id)
            raising[0] = False

            assert instance.get_stack_depth(conv_id) == 1
            assert instance.fsm_manager.instances.keys() == {conv_id}
            assert instance._temp_fsm_definitions == {}
            assert not any(_marks_of(instance, child_id).values())
            events = [e["type"] for e in log.read(conv_id)]
            assert events.count("stack/push") == 1
            assert events.count("stack/pop") == 1
            assert fold_stack(log.read(conv_id), log.get_json).depth == 1
        finally:
            raising[0] = False
            instance.close()
            log.close()

    def test_a_refused_end_keeps_the_marks_and_the_temp_definition(
        self, api, monkeypatch
    ):
        """The refused end tore nothing down: the frame, its marks and its definition stay."""
        conv_id, _ = api.start_conversation()
        api.push_fsm(conv_id, _make_fsm("sub1"))
        child_id = api.get_sub_conversation_id(conv_id)
        _seed_call_marks(api, child_id)

        def refuse(frame_id, *args, **kwargs):
            raise ConversationBusyError("a turn holds the child")

        monkeypatch.setattr(api.fsm_manager, "end_conversation", refuse)
        with pytest.raises(ConversationBusyError):
            api.pop_fsm(conv_id)
        monkeypatch.undo()
        assert api.get_stack_depth(conv_id) == 2
        assert all(_marks_of(api, child_id).values())
        assert api._temp_fsm_definitions
        api.end_conversation(conv_id)
        assert api.fsm_manager.instances == {}


class _EndBoom:
    """Counts END handler runs and raises on each (a handler list entry of ``API``)."""

    @staticmethod
    def handler(calls, *, critical):
        from fsm_llm import HandlerTiming, create_handler

        def boom(context):
            calls.append(1)
            raise RuntimeError("end handler boom")

        builder = create_handler("end_boom").at(HandlerTiming.END_CONVERSATION)
        return (builder.critical() if critical else builder).do(boom)


class TestEndConversationRaisesTheEndHandlerErrorAfterTheTeardown:
    """A2 (plan d8354ea3): ``API.end_conversation`` logged an END handler error for every live
    conversation (the stack is never empty) and returned. A critical handler (or
    ``handler_error_mode="raise"``) now fails it AFTER the whole teardown, as
    ``FSMManager.end_conversation`` and ``pop_fsm`` already do; a frame whose instance was already
    gone stays a WARNING."""

    @staticmethod
    def _api(tmp_path, calls, *, critical, mode):
        from fsm_llm.runtime import EventLog

        log = EventLog(tmp_path / "logs")
        instance = API(
            fsm_definition=_make_fsm("main"),
            llm_interface=MockLLM2Interface(),
            event_log=log,
            handler_error_mode=mode,
            handlers=[_EndBoom.handler(calls, critical=critical)],
        )
        return instance, log

    def test_an_unknown_conversation_still_raises_not_found(self, api):
        with pytest.raises(FSMError):
            api.end_conversation("no-such-conversation")


class TestAnInterruptedEndIsJudgedByTheInstance:
    """M2 (D-006 of plan 8525c797): a ``BaseException`` from the end of the child (``Ctrl-C``)
    is not caught by ``except Exception``, so the old pop took it for "not refused" and removed
    the frame of a child that was still alive: a live conversation no stack entry reached."""

    def test_an_interrupt_after_the_teardown_still_drops_the_frame_and_raises(
        self, api
    ):
        conv_id, _ = api.start_conversation()
        api.push_fsm(conv_id, _make_fsm("sub1"))
        child_id = api.get_sub_conversation_id(conv_id)
        _seed_call_marks(api, child_id)
        real_end = api.fsm_manager.end_conversation

        def end_then_interrupt(frame_id, *args, **kwargs):
            real_end(frame_id, *args, **kwargs)
            raise KeyboardInterrupt

        api.fsm_manager.end_conversation = end_then_interrupt
        with pytest.raises(KeyboardInterrupt):
            api.pop_fsm(conv_id)
        api.fsm_manager.end_conversation = real_end

        assert api.get_stack_depth(conv_id) == 1
        assert api.fsm_manager.instances.keys() == {conv_id}
        assert api._temp_fsm_definitions == {}
        assert not any(_marks_of(api, child_id).values())


class _AfterReleaseLock:
    """The ``_stack_lock`` of an ``API``, calling *hook* right after every release: a test forces
    another push or pop into the exact gap between two holds of one operation."""

    def __init__(self, inner, hook):
        self._inner, self._hook = inner, hook

    def __enter__(self):
        self._inner.acquire()
        return self

    def __exit__(self, *exc):
        self._inner.release()
        self._hook()

    def acquire(self, *args, **kwargs):
        return self._inner.acquire(*args, **kwargs)

    def release(self):
        self._inner.release()


class TestPushAndPopRecordTheDepthOfTheirOwnHold:
    """A3 (engine audit 2.6): the depth an event carries is read in the SAME hold that changes the
    stack. A second push or pop landing between two holds made the first one log the other's."""

    @staticmethod
    def _depths(api, monkeypatch, name, at):
        """Record ``(child id, depth)`` of every ``name`` event."""
        events = []
        monkeypatch.setattr(
            f"fsm_llm.engine.api.stack.{name}",
            lambda *args, **kwargs: events.append((args[2], args[at])),
        )
        return events


class TestPushFsmAcceptsAPath:
    """A6 (engine audit 4.3): ``push_fsm`` hands its definition to ``process_fsm_definition``,
    which takes a path; the annotation must say so, as ``API.__init__`` and the builders do."""


class TestSingleThreadedStackNonRegression:
    """Ordinary, uncontended push/pop behaviour must be completely unchanged."""

    def test_push_then_pop_resumes_previous_conversation(self, api):
        conv_id, _ = api.start_conversation()
        assert api.get_stack_depth(conv_id) == 1

        api.push_fsm(conv_id, _make_fsm("sub1"))
        assert api.get_stack_depth(conv_id) == 2

        response = api.pop_fsm(conv_id)
        assert response == "Resumed previous conversation."
        assert api.get_stack_depth(conv_id) == 1
        assert _frame_ids(api, conv_id) == [conv_id]

    def test_pop_with_only_root_frame_still_raises(self, api):
        from fsm_llm.core.definitions import FSMError

        conv_id, _ = api.start_conversation()
        with pytest.raises(FSMError, match="only one FSM remaining"):
            api.pop_fsm(conv_id)
        assert api.get_stack_depth(conv_id) == 1


# ==========================================================================================
# H1 — a pushed sub-FSM definition must survive LRU eviction of the FSM cache
#
# `push_fsm` used to pop `_temp_fsm_definitions[processed_fsm_id]` right after
# starting the sub-conversation, so the sub-FSM survived ONLY in the 64-entry LRU
# `fsm_cache`. Once ~65 distinct FSM ids were loaded, the pushed def was evicted
# and `custom_fsm_loader` fell through to `load_fsm_definition`, which raises
# `ValueError: Unknown FSM ID` for a non-path content-hash id — permanently
# bricking every stacked sub-conversation. See decisions.md D-011.
# ==========================================================================================


class TestPushedFsmSurvivesLruEviction:
    def test_temp_definitions_empty_after_full_teardown(self, api):
        """No leak: every pushed def is released once its frames are gone."""
        conv_id, _ = api.start_conversation()
        api.push_fsm(conv_id, _make_fsm("sub1"))
        api.push_fsm(conv_id, _make_fsm("sub2"))
        with api._stack_lock:
            assert api._temp_fsm_definitions, "pushed defs should be registered"

        # Pop one frame: its def is released, the other pushed def stays.
        api.pop_fsm(conv_id)
        with api._stack_lock:
            assert len(api._temp_fsm_definitions) == 1

        # Ending the conversation releases everything.
        api.end_conversation(conv_id)
        with api._stack_lock:
            assert api._temp_fsm_definitions == {}


# ==========================================================================================
# H1 (race) — a concurrent cleanup during a push's register->append window must NOT
# evict the in-flight pushed def.
#
# `push_fsm` registers the temp def under `_stack_lock`, RELEASES the lock to run
# `start_conversation` (which may do a greeting LLM call), then re-acquires the lock
# to append the referencing frame. In that window the def is registered but NO frame
# references it, so a concurrent `pop_fsm`/`end_conversation` on ANOTHER conversation
# runs `_release_unreferenced_temp_definitions`, sees the id as unreferenced, and
# evicts it -> the in-flight sub-conversation bricks with `ValueError: Unknown FSM ID`.
# The `_pending_push_ids` guard treats in-flight pushes as referenced. See D-011 / D-013.
# ==========================================================================================


class TestPushRegisterAppendRace:
    # plan 8525c797 step 6 (D-006): `_pending_push_ids` is a count per id. Two pushes of ONE
    # content-hash definition share an id; the first to finish used to discard the guard of the
    # second, a cleanup then evicted the definition and the second child failed mid-greeting.
    @staticmethod
    def _interleave(squeeze: str, *, break_a_before_it_counts: bool = False) -> dict:
        """Push B is held inside `start_conversation` (counted, frame not appended) by Events, no
        sleeps; push A of the SAME definition finishes, A pops (a cleanup runs), the cache is
        squeezed, then B is released. Every step records the pending ids and the temp defs."""
        cache = {"max_fsm_cache_size": 1} if squeeze == "cache of one" else {}
        instance = API(
            fsm_definition=_make_fsm("main"),
            llm_interface=MockLLM2Interface(),
            **cache,
        )
        rec: dict = {}
        try:
            root_a, _ = instance.start_conversation()
            root_b, _ = instance.start_conversation()
            sub = _make_fsm("sub")
            real_start = instance.fsm_manager.start_conversation
            b_in_start, release_b = threading.Event(), threading.Event()

            def hold_push_b(*args, **kwargs):
                if threading.current_thread().name == "push-B":
                    b_in_start.set()
                    rec["b_released"] = release_b.wait(WAIT_TIMEOUT)
                return real_start(*args, **kwargs)

            instance.fsm_manager.start_conversation = hold_push_b

            def push_b():
                try:
                    instance.push_fsm(root_b, sub)
                    rec["B"] = "ok"
                except Exception as e:  # recorded, asserted by the caller
                    rec["B"] = f"{type(e).__name__}: {e}"

            def look(name: str) -> None:
                with instance._stack_lock:
                    rec[name] = {
                        "pending": list(instance._pending_push_ids),
                        "temp": set(instance._temp_fsm_definitions),
                    }

            thread_b = threading.Thread(target=push_b, name="push-B")
            thread_b.start()
            assert b_in_start.wait(WAIT_TIMEOUT), "push B never reached its greeting"
            look("b_in_flight")
            (rec["sub_id"],) = rec["b_in_flight"]["pending"]
            if break_a_before_it_counts:
                real_require = stack_module._require_target_resolver

                def refuse(*args, **kwargs):
                    raise FSMError("refused before the push counted itself")

                stack_module._require_target_resolver = refuse
                try:
                    with pytest.raises(FSMError, match="refused before"):
                        instance.push_fsm(root_a, sub)
                finally:
                    stack_module._require_target_resolver = real_require
                look("after_a_failed")
            else:
                instance.push_fsm(root_a, sub)  # A: the same content-hash id
                look("after_a_push")
                instance.pop_fsm(root_a)  # A pops: a cleanup runs
                look("after_a_pop")
                if squeeze == "cache of one":
                    instance.start_conversation()  # a load that evicts the sub definition
            release_b.set()
            thread_b.join(WAIT_TIMEOUT)
            assert not thread_b.is_alive()
            look("after_b")
            if squeeze == "70 other ids":
                for i in range(70):
                    other, _ = instance.start_conversation()
                    instance.push_fsm(other, _make_fsm(f"other{i}"))
            rec["converse"] = instance.converse("hello there", root_b)
            return rec
        finally:
            instance.close()

    def test_a_push_refused_before_it_counted_does_not_uncount_another_push(self):
        """The rollback uncounts only what THIS call counted: push A fails before its register, and
        push B (same id, in flight) keeps its guard."""
        rec = self._interleave("cache of one", break_a_before_it_counts=True)
        sub_id = rec["sub_id"]
        assert sub_id in rec["b_in_flight"]["pending"]
        assert sub_id in rec["after_a_failed"]["pending"], rec
        assert rec["B"] == "ok", rec
        assert rec["after_b"]["pending"] == [], rec

    def test_pending_guard_is_cleared_after_push_completes(self, api):
        """No leak: a completed push must leave `_pending_push_ids` empty so the
        def stays releasable by ordinary reference counting afterwards."""
        conv_id, _ = api.start_conversation()
        api.push_fsm(conv_id, _make_fsm("sub1"))
        with api._stack_lock:
            assert api._pending_push_ids == {}, "push left a leaked pending-id entry"
        api.end_conversation(conv_id)
        with api._stack_lock:
            assert api._temp_fsm_definitions == {}
            assert api._pending_push_ids == {}


# ==========================================================================================
# T2 — cleanup_stale_conversations must not evict actively-driven conversations
# ==========================================================================================

MAX_IDLE = 0.05


class _FakeClock:
    """Stand-in for the `time` module inside `fsm_llm.engine.api` only.

    `cleanup_stale_conversations` decides eviction by pure arithmetic on `time.monotonic()`
    reads (`engine/api/lifecycle.py`: `now - last_access > max_idle_seconds`), so a controllable
    clock makes the decision FULLY deterministic: no `time.sleep()`, no wall-clock race, no
    flake surface. Every other attribute delegates to the real module, so nothing else in the
    package changes behaviour, and only the `time` binding of each module of `fsm_llm.engine.api`
    that reads the clock is replaced (`tests.conftest.bind_api_clock`; never the global `time`
    module, which would leak into unrelated tests).
    """

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def __getattr__(self, name):
        return getattr(_real_time, name)


@pytest.fixture
def clock(monkeypatch):
    fake = _FakeClock()
    bind_api_clock(monkeypatch, fake)
    return fake


class TestStaleCleanupRespectsNonConverseActivity:
    """SC-3: a conversation driven ONLY through push_fsm/get_data/update_context is active.

    `_last_accessed` used to be written exclusively by start_conversation/converse/
    converse_stream, so a caller using the documented stacking + polling APIs was force-ended
    by the documented periodic-maintenance API, after which `converse` raised
    `ValueError: Unknown conversation ID` forever.
    """


class TestStaleCleanupStillEvicts:
    """SC-4: the inverse. Without these, a fix of `return []` would pass every test above."""


class TestStaleCleanupBookkeeping:
    """Edge cases the refresh must not break."""

    def test_unknown_conversation_id_creates_no_entry(self, api, clock):
        """Refreshing must not resurrect eviction bookkeeping for a nonexistent id."""
        conv_id, _ = api.start_conversation()

        with pytest.raises(ValueError, match="Unknown conversation ID"):
            api.get_stack_depth("no-such-conversation")
        with pytest.raises(ValueError, match="Unknown conversation ID"):
            api.get_data("no-such-conversation")

        with api._stack_lock:
            assert set(api._last_accessed) == {conv_id}

    def test_cleanup_uses_the_same_clock_as_the_refresh(self, api, clock):
        """Mixing `time.time()` into either side would silently corrupt the arithmetic: the
        two clocks differ by many orders of magnitude, so eviction would become all-or-nothing.
        Pin that a refresh writes the monotonic clock the cleanup sweep reads."""
        conv_id, _ = api.start_conversation()
        clock.advance(1.0)
        api.get_data(conv_id)

        with api._stack_lock:
            assert api._last_accessed[conv_id] == clock.now


def _child_fsm() -> dict:
    """A one-state sub-FSM whose only state id does not exist in the root."""
    return {
        "name": "ChildBot",
        "description": "sub-FSM for the stacked-save seam",
        "version": "4.1",
        "initial_state": "child_only",
        "persona": "x",
        "states": {
            "child_only": {
                "id": "child_only",
                "description": "child state",
                "purpose": "child work",
                "response_instructions": "Reply briefly.",
                "transitions": [
                    {
                        "target_state": "child_done",
                        "description": "sentinel, never true",
                        "priority": 10,
                        "conditions": [
                            {
                                "description": "sentinel",
                                "requires_context_keys": ["__never__"],
                                "logic": {"==": [{"var": "__never__"}, 1]},
                            }
                        ],
                    },
                    {
                        "target_state": "child_only",
                        "description": "stay",
                        "priority": 100,
                    },
                ],
            },
            "child_done": {
                "id": "child_done",
                "description": "end",
                "purpose": "end",
                "response_instructions": "Bye.",
                "transitions": [],
            },
        },
    }


class TestStackedSaveSessionStoresTheRoot:
    def _stacked(self, p):
        p.api.update_context(p.cid, {"root_marker": "R"})
        p.api.push_fsm(p.cid, _child_fsm(), inherit_context=False)
        p.api.update_context(p.cid, {"child_marker": "C"})
        p.api.converse("hello", p.cid)  # auto-save fires while stacked

    def test_stacked_session_restores_on_a_fresh_api(self, tmp_path):
        store = FileSessionStore(str(tmp_path))
        with _Prov(_correction_fsm(), store=store) as p:
            self._stacked(p)
            saved_cid = p.cid
            p.api = p.make_api()
            restored = p.api.restore_session(saved_cid)
            assert restored is not None
            new_cid = restored[0]
            assert p.api.get_current_state(new_cid) == "profile"
            assert p.api.get_data(new_cid)["root_marker"] == "R"


class TestStep7StackFrameNarrowing:
    """``FSMStackFrame.fsm_definition`` accepts only an ``FSMDefinition``."""

    def test_raw_string_definition_is_rejected(self):
        from pydantic import ValidationError

        from fsm_llm.engine.api.stack import FSMStackFrame

        with pytest.raises(ValidationError):
            FSMStackFrame(fsm_definition="some-id", conversation_id="c1")
