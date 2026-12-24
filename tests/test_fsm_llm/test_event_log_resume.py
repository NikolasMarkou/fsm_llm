"""The seams of fork and resume (part 1): the id-preserving
``FSMManager.start_conversation(conversation_id=)`` and the ONE restore body
(``SessionsMixin._restore_conversation``) that ``fork`` and ``resume`` share.
"""

from __future__ import annotations

import copy
import json
from typing import Any
from unittest.mock import patch

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition, FSMError
from fsm_llm.engine.api import forks
from fsm_llm.engine.fsm.manager import FSMManager
from fsm_llm.runtime import EventLog, EventType, LogCorruptError, LogLockedError
from fsm_llm.runtime.stores import fold_stack, jsonl
from fsm_llm.runtime.usage import usage_from_events
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import event_log_child as child
from tests.test_fsm_llm.event_log_child import logged_tool
from tests.test_fsm_llm.event_log_support import _Dead, has_writer
from tests.test_fsm_llm.test_event_log_forks import (
    _GRANT,
    _KIDS,
    _chain,
    _forge,
    _kid_id,
    _nothing_left,
    _raw,
    _shown,
    _stacked,
)
from tests.test_fsm_llm.test_event_log_forks import (
    _api as _logged_api,
)
from tests.test_fsm_llm.test_event_log_stack import _blob_path, _folded_view, _of, _view
from tests.test_fsm_llm.test_fsm_lock_order import (
    _FSM,
    _RecLock,
    order_problems,
)
from tests.test_fsm_llm.test_llm_state import (
    _MESSAGES,
    _structured_fsm,
    _tool_fsm,
)


def _llm() -> ScriptedLLM:
    return ScriptedLLM(responses={"chat": "ok", "done": "bye"})


def _manager() -> FSMManager:
    return FSMManager(
        fsm_loader=lambda fsm_id: FSMDefinition(**_FSM), llm_interface=_llm()
    )


def _api(**kw) -> API:
    return API(fsm_definition=FSMDefinition(**_FSM), llm_interface=_llm(), **kw)


class TestManagerKeepsAnId:
    def test_a_live_id_is_refused_and_the_first_conversation_is_untouched(self):
        manager = _manager()
        manager.start_conversation("fsm", suppress_start=True, conversation_id="a-1")
        instance, lock = manager.instances["a-1"], manager._conversation_locks["a-1"]
        with pytest.raises(FSMError, match="already live"):
            manager.start_conversation(
                "fsm", suppress_start=True, conversation_id="a-1"
            )
        assert manager.instances["a-1"] is instance
        assert manager._conversation_locks["a-1"] is lock
        manager.end_conversation("a-1")  # an ended id is free again
        manager.start_conversation("fsm", suppress_start=True, conversation_id="a-1")


class TestApiPassThrough:
    def test_a_refused_id_leaves_no_conversation_behind(self):
        api = _api()
        with pytest.raises(FSMError):
            api.start_conversation(_suppress_start=True, _conversation_id="BAD id")
        assert api.list_active_conversations() == []
        assert not api.conversation_stacks and not api.fsm_manager.instances


def _saved(api: API) -> tuple[str, object]:
    """A conversation after one turn, and the projection its log folds to."""
    conversation_id, _ = api.start_conversation()
    api.converse("hello", conversation_id)
    log = api.event_log
    folded = fold_stack(log.read(conversation_id), log.get_json)
    assert folded is not None
    return conversation_id, folded.root


class TestOneRestoreBody:
    def test_a_failing_teardown_never_masks_the_original_error(self):
        api = _api()
        _, state = _saved(api)

        def refuse_teardown(conversation_id: str, *, ended: bool = True) -> None:
            raise FSMError("teardown refused")

        with patch.object(api, "_abandon_half_restored", refuse_teardown):
            with pytest.raises(RuntimeError, match="record boom"):
                api._restore_conversation(
                    state,
                    lambda cid: (_ for _ in ()).throw(RuntimeError("record boom")),
                )

    def test_a_refused_start_raises_before_any_teardown(self):
        api = _api()
        source, state = _saved(api)
        with pytest.raises(FSMError):
            api._restore_conversation(state, lambda cid: None, conversation_id="BAD id")
        assert api.list_active_conversations() == [source]


# ==============================================================
# Part 2: API.resume
# ==============================================================

_PUSH = EventType.STACK_PUSH


def _lock_is_free(root: Any, cid: str) -> bool:
    """True when a brand new ``EventLog`` takes the writer of *cid* at once (and gives it back)."""
    with EventLog(root) as fresh:
        try:
            fresh.open_existing(cid)
        except LogLockedError:
            return False
        return True


def _tool_api(log: EventLog, llm: ScriptedLLM | None = None) -> API:
    llm = llm or child.ChildLLM(child.scripted_replies())
    return API.from_definition(child.tool_fsm(), llm_interface=llm, event_log=log)


class _DieAfterTurnStart:
    """``jsonl._write`` stand-in: the ``turn/start`` line lands, the next write dies."""

    def __init__(self) -> None:
        self.seen = self.dead = False
        self._real = jsonl._write

    def __call__(self, fd: int, data: Any) -> int:
        if self.dead:
            return len(data)
        if self.seen:
            self.dead = True
            raise _Dead
        self.seen = b'"turn/start"' in bytes(data)
        return self._real(fd, data)


class TestResumeContinuesTheSameLog:
    def test_the_same_id_the_next_seq_and_one_resume_record(
        self, log: EventLog, after_crash: Any
    ) -> None:
        api = _logged_api(log, _chain())
        cid, _ = api.start_conversation()
        for text in ("Ann", "b"):
            api.converse(text, cid)
        shown, path = _shown(api, cid), log.root / "logs" / f"{cid}.jsonl"
        raw, count = path.read_bytes(), len(list(log.read(cid)))
        again = after_crash()
        api2 = _logged_api(again, _chain())
        new_id, state = api2.resume(cid)
        assert new_id == cid == state.conversation_id
        assert _shown(api2, cid) == shown and again.conversation_ids() == [cid]
        assert path.read_bytes().startswith(raw)  # the same file, appended to
        (record,) = [e for e in again.read(cid) if e["seq"] > count]
        assert (record["seq"], record["type"], record["frame"]) == (
            count + 1,
            "context/record",
            0,
        )
        assert record["source"] == "resume" and record["resumed_from"] == {"seq": count}
        api2.converse("c", cid)
        seqs = [e["seq"] for e in again.read(cid)]  # a restart or a gap would raise
        assert seqs == list(range(1, len(seqs) + 1))
        assert api2.get_current_state(cid) == "w3"

    def test_a_fork_resumes_on_its_own_log(
        self, log: EventLog, after_crash: Any
    ) -> None:
        api = _logged_api(log)
        cid = _stacked(api)
        forked, _ = api.fork(cid, at_turn=2)
        observed = _view(api, forked)
        again = after_crash()
        api2 = _logged_api(again)
        api2.resume(forked)
        assert _view(api2, forked) == observed
        assert _kid_id(api2, forked) == _kid_id(api, forked)

    def test_a_terminal_conversation_resumes_as_ended(
        self, log: EventLog, after_crash: Any
    ) -> None:
        api = _logged_api(log, _chain())
        cid, _ = api.start_conversation()
        for text in ("Ann", "b", "c", "d", "e"):
            api.converse(text, cid)
        assert api.has_conversation_ended(cid)
        api2 = _logged_api(after_crash(), _chain())
        api2.resume(cid)
        assert api2.get_current_state(cid) == "w5" and api2.has_conversation_ended(cid)

    def test_an_ended_conversation_resumes_and_its_cache_entry_goes(
        self, log: EventLog
    ) -> None:
        api = _logged_api(log, _chain())
        cid, _ = api.start_conversation()
        for text in ("Ann", "b"):
            api.converse(text, cid)
        api.end_conversation(cid)
        assert cid in api._ended_conversations and not has_writer(log, cid)
        api.resume(cid)
        assert cid not in api._ended_conversations
        assert api.get_current_state(cid) == "w2" and not api.has_conversation_ended(
            cid
        )
        api.converse("c", cid)
        assert api.get_current_state(cid) == "w3"


class TestALogOfAnOlderVersion:
    def test_the_lines_of_a_streamed_turn_fold_and_resume(
        self, log: EventLog, after_crash: Any
    ) -> None:
        """An older version streamed replies: their lines carry ``stream`` and ``abandoned``, the
        call type ``response_stream``, a joined-text blob, and a cut turn ends ``abandoned``."""
        api = _logged_api(log, _chain())
        cid, _ = api.start_conversation()
        for text in ("Ann", "b"):
            api.converse(text, cid)
        shown, path = _shown(api, cid), log.root / "logs" / f"{cid}.jsonl"
        before = usage_from_events(log.read(cid))
        joined = log.put_json(
            {"source": "engine", "response_type": "stream", "text": "par"}
        )
        again, aged = after_crash(), []
        for line in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("call_type") == "response_generation":
                event.update(call_type="response_stream", stream=True)
                if event["type"] == "llm/response":
                    event.update(abandoned=True, response_ref=joined)
            elif event["type"] == "turn/end":
                event["outcome"] = "abandoned"
            aged.append(json.dumps(event, separators=(",", ":")))
        assert sum("response_stream" in line for line in aged) >= 2
        path.write_text("\n".join(aged) + "\n", encoding="utf-8", newline="\n")

        after = usage_from_events(again.read(cid))
        assert (after.calls, after.errors) == (before.calls, before.errors)
        api2 = _logged_api(again, _chain())
        api2.resume(cid)
        assert _shown(api2, cid) == shown
        api2.converse("c", cid)
        assert api2.get_current_state(cid) == "w3"


class TestTheLockDecidesOwnership:
    def test_the_lock_is_taken_before_anything_is_read(
        self, log: EventLog, after_crash: Any
    ) -> None:
        api = _logged_api(log)
        cid = _stacked(api)
        again = after_crash()
        api2, probed = _logged_api(again), []
        real_fold = forks.fold_stack

        def mid_fold(events: Any, load_blob: Any) -> Any:
            with EventLog(
                again.root
            ) as other:  # a second resumer, mid fold of the first
                with pytest.raises(LogLockedError):
                    other.open_existing(cid)
                with pytest.raises(LogLockedError):
                    _logged_api(other).resume(cid)
            probed.append(1)
            return real_fold(events, load_blob)

        order: list[str] = []
        real_open, real_read = EventLog.open_existing, EventLog.read

        def spy_open(self: EventLog, *a: Any, **k: Any) -> int:
            order.append("lock")
            return real_open(self, *a, **k)

        def spy_read(self: EventLog, *a: Any, **k: Any) -> Any:
            order.append("read")
            return real_read(self, *a, **k)

        with (
            patch.object(forks, "fold_stack", mid_fold),
            patch.object(EventLog, "open_existing", spy_open),
            patch.object(EventLog, "read", spy_read),
        ):
            api2.resume(cid)
        assert probed == [1] and order[0] == "lock" and "read" in order

    def test_a_refused_resumer_never_frees_the_writer_of_the_one_that_won(
        self, log: EventLog
    ) -> None:
        api = _logged_api(log, _chain())
        cid, _ = api.start_conversation()
        api.converse("Ann", cid)
        api.end_conversation(cid)
        winner, loser = _logged_api(log, _chain()), _logged_api(log, _chain())
        winner.resume(cid)
        with pytest.raises(LogLockedError):  # two APIs, one EventLog, one writer
            loser.resume(cid)
        with pytest.raises(FSMError, match="live"):
            winner.resume(cid)
        assert loser.list_active_conversations() == [] and has_writer(log, cid)
        winner.converse("b", cid)  # the winner still appends
        winner.end_conversation(cid)
        assert not has_writer(log, cid)
        loser.resume(cid)
        assert loser.get_current_state(cid) == "w2"

    def test_resume_takes_the_manager_locks_in_the_canonical_order(
        self, log: EventLog, after_crash: Any
    ) -> None:
        api = _logged_api(log)
        cid = _stacked(api)
        api2 = _logged_api(after_crash())
        manager, events = api2.fsm_manager, []
        manager._lock = _RecLock("lock", manager._lock, events)  # type: ignore[assignment]
        manager._fsm_cache_lock = _RecLock("cache", manager._fsm_cache_lock, events)  # type: ignore[assignment]

        class _Wrapped(dict):  # type: ignore[type-arg]
            def __setitem__(self, key: Any, value: Any) -> None:
                super().__setitem__(key, _RecLock("conv", value, events))

        manager._conversation_locks = _Wrapped()  # type: ignore[assignment]
        api2.resume(cid)
        assert order_problems(events) == []
        assert {name for name, _, _ in events} >= {"lock", "conv"}


class TestRefusals:
    def test_an_api_with_its_own_log_in_memory_refuses_an_id_it_never_held(
        self,
    ) -> None:
        api = API(copy.deepcopy(_KIDS), llm_interface=ScriptedLLM([]))
        with pytest.raises(FSMError, match="event_log=<directory>"):
            api.resume("any-id")
        assert api.event_log.conversation_ids() == []

    def test_an_unknown_id_creates_no_file_no_lock_and_no_directory(
        self, tmp_path: Any
    ) -> None:
        root = tmp_path / "events"
        with EventLog(root) as log:
            api = _logged_api(log)
            with pytest.raises(FSMError, match="no event log"):
                api.resume("nope")
            with pytest.raises(FileNotFoundError):
                log.open_existing("nope")
            assert not root.exists() and not log._writers
            other, _ = api.start_conversation()  # now the log directory exists
            before = sorted(p.name for p in root.rglob("*"))
            for bad in ("nope", "../x", "UPPER"):
                with pytest.raises(FSMError):
                    api.resume(bad)
            assert sorted(p.name for p in root.rglob("*")) == before
            assert api.list_active_conversations() == [other]
            assert set(log._writers) <= {other}

    def test_an_empty_log_has_no_state_and_the_lock_is_given_back(
        self, log: EventLog
    ) -> None:
        log.append("ghost", EventType.TURN_START, frame=0)
        log.release("ghost")
        api = _logged_api(log)
        with pytest.raises(FSMError, match="no recorded state"):
            api.resume("ghost")
        assert not has_writer(log, "ghost") and api.list_active_conversations() == []

    def test_a_damaged_log_is_corrupt_and_not_locked(self, log: EventLog) -> None:
        log.append("bad", EventType.CONTEXT_RECORD, source="x")
        log.release("bad")
        (log.root / "logs" / "bad.jsonl").write_bytes(b'{"not":"an event"}\n')
        for _ in range(
            2
        ):  # the second try would be LogLockedError if the lock had leaked
            with pytest.raises(LogCorruptError):
                log.open_existing("bad")
        assert not has_writer(log, "bad")


class TestAnInFlightToolIsReportedOnce:
    @staticmethod
    def _crashed_in_a_tool(log: EventLog) -> str:
        api = _tool_api(log)
        cid = child.start(api)
        child.drive_exchange(api, log, cid)
        with pytest.raises(_Dead):
            with logged_tool(
                log, cid, name="charge", call_id="c-1", arguments={"n": 5}
            ):
                raise _Dead
        return cid

    def test_unknown_once_resolved_in_the_log_and_never_run(
        self, log: EventLog, after_crash: Any
    ) -> None:
        cid = self._crashed_in_a_tool(log)
        again = after_crash()
        llm = ScriptedLLM([])
        api2 = _tool_api(again, llm)
        calls = [e for e in again.read(cid) if e["type"] == "tool/call"]
        assert [c["call_id"] for c in again.unknown_tool_calls(cid)] == ["c-1"]
        _, state = api2.resume(cid)
        (unknown,) = state.unknown_tool_calls
        assert (unknown["call_id"], unknown["status"]) == ("c-1", "unknown")
        events = list(again.read(cid))
        assert [
            e for e in events if e["type"] == "tool/call"
        ] == calls  # nothing re-run
        assert llm.call_history == [] and again.unknown_tool_calls(cid) == []
        (result,) = [
            e for e in events if e["type"] == "tool/result" and e["call_id"] == "c-1"
        ]
        assert (result["status"], result["frame"], result["call_frame"]) == (
            "unknown",
            0,
            0,
        )
        api2.end_conversation(cid)
        _, second = api2.resume(cid)
        assert second.unknown_tool_calls == []
        results = [e for e in again.read(cid) if e["type"] == "tool/result"]
        assert sum(e["call_id"] == "c-1" for e in results) == 1

    def test_a_resume_that_fails_leaves_the_call_to_be_reported_again(
        self, log: EventLog, after_crash: Any
    ) -> None:
        cid = self._crashed_in_a_tool(log)
        again = after_crash()
        api2 = _tool_api(again, ScriptedLLM([]))
        with (
            patch.object(forks, "record_resumed", side_effect=FSMError("injected")),
            pytest.raises(FSMError, match="injected"),
        ):
            api2.resume(cid)
        assert [c["call_id"] for c in again.unknown_tool_calls(cid)] == ["c-1"]
        _, state = api2.resume(cid)
        assert [c["call_id"] for c in state.unknown_tool_calls] == ["c-1"]


class TestAKilledTurnStaysOpen:
    def test_a_turn_killed_at_frame_one_resumes_at_the_pre_turn_state(
        self, log: EventLog, after_crash: Any
    ) -> None:
        api = _logged_api(log)
        cid = _stacked(api)
        observed = _view(api, cid)
        dying = _DieAfterTurnStart()
        with patch.object(jsonl, "_write", dying), pytest.raises(_Dead):
            api.converse("boom", cid)
        again = after_crash()
        events = list(again.read(cid))
        assert (events[-1]["type"], events[-1]["frame"]) == ("turn/start", 1)
        ends = sum(e["type"] == "turn/end" for e in events)
        api2 = _logged_api(again)
        api2.resume(cid)
        assert _view(api2, cid) == observed  # the state before the killed turn
        written = list(again.read(cid))[len(events) :]
        assert [(e["type"], e["frame"], e["source"]) for e in written] == [
            ("context/record", 1, "resume")
        ]  # at the TOP frame, so the fold does not read it as a pop
        assert sum(e["type"] == "turn/end" for e in again.read(cid)) == ends
        folded = fold_stack(again.read(cid), again.get_json)
        assert folded is not None and folded.depth == 2
        api2.converse("again", cid)  # the next turn supersedes the open one
        folded = fold_stack(again.read(cid), again.get_json)
        assert folded is not None and _folded_view(folded) == _view(api2, cid)
        assert api2.get_stack_depth(cid) == 2


class TestAFailureAfterTheLockFreesIt:
    @staticmethod
    def _nth(real: Any, n: int, error: Exception) -> Any:
        calls: list[int] = []

        def flaky(*args: Any, **kw: Any) -> Any:
            calls.append(1)
            if len(calls) == n:
                raise error
            return real(*args, **kw)

        return flaky

    def test_a_definition_the_log_cannot_give_back_frees_the_lock(
        self, log: EventLog, after_crash: Any
    ) -> None:
        api = _logged_api(log)
        cid = _stacked(api)
        (push,) = _of(log, cid, _PUSH)
        path = _blob_path(log, push["definition_ref"])
        again = after_crash()
        path.write_bytes(path.read_bytes().replace(b"Kid hello", b"KID HELLO"))
        api2 = _logged_api(again)
        with pytest.raises(LogCorruptError):
            api2.resume(cid)
        _nothing_left(api2, again)
        assert not has_writer(again, cid) and _lock_is_free(again.root, cid)


class TestAFailedRestoreLeavesTheEndedCacheAsItWas:
    """A half-built restore is dropped, not ended. A failed ``fork`` or ``resume`` must not
    leave an "ended" entry or an ``end`` record for an id that was never restored, and must
    not overwrite an entry the id legitimately had."""

    @staticmethod
    def _fail(target: str) -> Any:
        return patch(target, side_effect=FSMError("injected"))

    def test_a_failed_resume_does_not_make_the_id_look_ended(
        self, log: EventLog
    ) -> None:
        first = _logged_api(log)
        cid = _stacked(first)
        first.end_conversation(
            cid
        )  # frees the writer; the id is NOT cached in `second`
        second = _logged_api(log)
        with self._fail("fsm_llm.engine.api.forks.record_resumed"):
            with pytest.raises(FSMError, match="injected"):
                second.resume(cid)
        assert not second.has_conversation_ended(cid)
        with pytest.raises(ValueError, match="Unknown conversation ID"):
            second.get_data(cid)
        _nothing_left(second, log, writers=frozenset({cid}))

    @pytest.mark.parametrize("own_log", [False, True])
    def test_a_failed_resume_records_no_end_and_can_be_tried_again(
        self, log: EventLog, own_log: bool
    ) -> None:
        api = _api() if own_log else _logged_api(log)
        cid, _ = api.start_conversation()
        api.detach(cid)
        with self._fail("fsm_llm.engine.api.forks.record_resumed"):
            with pytest.raises(FSMError, match="injected"):
                api.resume(cid)
        assert "end" not in {e.get("source") for e in api.event_log.read(cid)}
        assert api.resume(cid)[0] == cid
        assert not api.has_conversation_ended(cid)

    def test_a_failed_resume_keeps_the_entry_the_id_already_had(
        self, log: EventLog
    ) -> None:
        api = _logged_api(log)
        cid = _stacked(api)
        data = api.get_data(cid)
        api.end_conversation(cid)
        prior = api._ended_conversations[cid]
        with self._fail("fsm_llm.engine.api.forks.record_resumed"):
            with pytest.raises(FSMError, match="injected"):
                api.resume(cid)
        assert api._ended_conversations[cid] is prior
        assert api.has_conversation_ended(cid) and api.get_data(cid) == data


class TestForgedRoutesThroughResume:
    """The routes of ``API.fork``, through ``resume``: ONE trust rule."""

    @staticmethod
    def _resume(log: EventLog, api: API, tid: str) -> str:
        log.release(
            tid
        )  # the hand-written tree's writer, as a dead process would free it
        resumed, _ = api.resume(tid)
        return resumed

    @pytest.mark.parametrize("route", ["blob", "delta", "context_data"])
    def test_a_grant_in_the_root_blob_or_a_delta_is_not_seeded(
        self, log: EventLog, route: str
    ) -> None:
        planted = {"_approval_granted": _GRANT, "_run_output_keys": ["x"]}
        api = _logged_api(log)
        tid = _forge(
            log,
            api,
            child=_KIDS,
            root_internal=planted if route == "blob" else None,
            delta_internal=planted if route == "delta" else None,
            root_context=planted if route == "context_data" else None,
        )
        self._resume(log, api, tid)
        assert _raw(api, tid)["name"] == "Ann"
        assert not _raw(api, tid).keys() & set(planted)

    def test_a_forged_messages_key_or_response_format_key_seeds_no_grant(
        self, log: EventLog
    ) -> None:
        forged = {"_approval_granted": _GRANT}
        as_structured = _structured_fsm()
        as_structured["states"]["call_model"]["llm"]["response_format_key"] = (
            "_approval_granted"
        )
        for child_def in (_tool_fsm(messages_key="_approval_granted"), as_structured):
            api = _logged_api(log)
            tid = _forge(
                log,
                api,
                child=child_def,
                child_state="call_model",
                child_internal=forged,
            )
            self._resume(log, api, tid)
            assert api.get_current_state(tid) == "call_model"
            assert "_approval_granted" not in _raw(api, "kid-1")
            api.end_conversation(tid)
            log.release(tid)
            for suffix in (".jsonl", ".lock"):
                (log.root / "logs" / f"{tid}{suffix}").unlink(missing_ok=True)

    def test_only_the_default_transcript_survives_in_a_child(
        self, log: EventLog
    ) -> None:
        api = _logged_api(log)
        transcript = [{"role": "user", "content": "task"}]
        tid = _forge(
            log,
            api,
            child=_tool_fsm(),
            child_state="call_model",
            child_internal={
                _MESSAGES: transcript,
                "_approval_granted": _GRANT,
                "_run_output_keys": ["x"],
                "_counter": 7,
            },
            child_context={"_approval_granted": _GRANT, "keep": 1},
        )
        self._resume(log, api, tid)
        raw = _raw(api, "kid-1")
        assert raw[_MESSAGES] == transcript and raw["keep"] == 1
        assert not raw.keys() & {"_approval_granted", "_run_output_keys", "_counter"}
