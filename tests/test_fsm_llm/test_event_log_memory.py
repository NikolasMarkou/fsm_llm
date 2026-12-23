"""The event log in memory: the default of every ``API`` and ``EventLog()`` with no root.

Five layers: the store itself (lines, blobs, the count of the lines that name a blob), the
default ``API`` (it has a log, forks and resumes on it, writes no file), the drop rule (the
API's own log forgets an ended conversation, a host's ``EventLog()`` keeps it), the log with
no history (the API's own: the blobs of the latest finished turn only) and the operations
that need a directory (refused by name). Counts and bytes, never timing.
"""

from __future__ import annotations

import asyncio
import copy
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMError
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.events import state_blob
from fsm_llm.engine.executables import ExecutableRegistry, Runner
from fsm_llm.runtime import (
    EventLog,
    EventLogError,
    EventPayloadError,
    EventType,
    LogCorruptError,
    PrivacyLevel,
    canonical_json,
)
from fsm_llm.runtime.stores import fold_stack
from fsm_llm.runtime.stores.memory import MemoryStore
from fsm_llm.testing import MockLLM2Interface
from tests.test_fsm_llm.event_log_support import child_env
from tests.test_fsm_llm.support import _state

_FSM: dict[str, Any] = {
    "name": "Memory",
    "description": "Two states, one gated edge",
    "initial_state": "a",
    "states": {
        "a": _state(
            "a",
            response_instructions="Say hello",
            transitions=[
                {
                    "target_state": "b",
                    "description": "go",
                    "conditions": [
                        {"description": "go", "logic": {"==": [{"var": "go"}, 1]}}
                    ],
                }
            ],
        ),
        "b": _state("b", response_instructions="Say bye"),
    },
}


def _api(**kwargs: Any) -> API:
    return API.from_definition(_FSM, llm_interface=MockLLM2Interface(), **kwargs)


def _store(log: EventLog) -> MemoryStore:
    store = log._lines
    assert isinstance(store, MemoryStore)
    return store


def _types(log: EventLog, conversation_id: str) -> list[str]:
    return [event["type"] for event in log.read(conversation_id)]


class TestStore:
    def test_no_root_means_memory_and_seq_is_contiguous(self) -> None:
        with EventLog() as log:
            assert log.root is None
            first = log.append("c1", EventType.DECISION, kind="one")
            rest = log.append_batch(
                "c1",
                [{"type": EventType.DECISION, "kind": k} for k in ("two", "three")],
            )
            assert (first, rest) == (1, [2, 3])
            events = list(log.read("c1"))
            assert [e["seq"] for e in events] == [1, 2, 3]
            assert [e["kind"] for e in log.read("c1", since_seq=1)] == ["two", "three"]
            assert log.conversation_ids() == ["c1"]
            assert list(log.read("unknown")) == []

    def test_the_lines_are_the_lines_of_a_directory_log(self, tmp_path: Path) -> None:
        def write(log: EventLog) -> list[dict[str, Any]]:
            ref = log.put_json({"b": 2, "a": 1})
            log.append("c1", EventType.TURN_START, frame=0, state_ref=ref, state="a")
            log.append("c1", EventType.TURN_END, frame=0, outcome="completed")
            return [{**e, "ts": None} for e in log.read("c1")]

        with EventLog() as memory, EventLog(tmp_path / "events") as directory:
            assert write(memory) == write(directory)

    def test_a_release_keeps_the_lines_and_a_later_append_continues(self) -> None:
        with EventLog() as log:
            log.append("c1", EventType.DECISION, kind="one")
            log.release("c1")
            assert not log.has_writer("c1")
            assert log.open_existing("c1") == 1
            assert log.append("c1", EventType.DECISION, kind="two") == 2

    def test_open_existing_of_an_unknown_id_creates_nothing(self) -> None:
        with EventLog() as log:
            with pytest.raises(FileNotFoundError):
                log.open_existing("nobody")
            assert log.conversation_ids() == []

    def test_a_refused_event_appends_nothing(self) -> None:
        with EventLog() as log:
            with pytest.raises(EventPayloadError):
                log.append_batch(
                    "c1",
                    [
                        {"type": EventType.DECISION, "kind": "ok"},
                        {"type": EventType.DECISION, "seq": 7},
                    ],
                )
            assert list(log.read("c1")) == []

    def test_the_byte_caps_of_a_file_do_not_apply(self, log: EventLog) -> None:
        wide = "x" * 70_000  # over the cap of one line of a directory log
        with pytest.raises(EventPayloadError):
            log.append("c1", EventType.DECISION, kind=wide)
        with EventLog() as memory:
            memory.append("c1", EventType.DECISION, kind=wide)
            assert next(memory.read("c1"))["kind"] == wide

    def test_an_update_of_many_keys_is_not_refused_by_default(self) -> None:
        api = _api()
        conversation_id, _ = api.start_conversation()
        api.update_context(conversation_id, {f"key_{n:06d}": n for n in range(8_000)})
        assert api.get_data(conversation_id)["key_007999"] == 7999

    def test_a_blob_lives_while_a_line_names_it(self) -> None:
        with EventLog() as log:
            store = _store(log)
            shared = log.put_json({"shared": True})
            log.append("c1", EventType.DECISION, kind="k", memory_ref=shared)
            assert log.put_json({"shared": True}) == shared
            log.append("c2", EventType.DECISION, kind="k", memory_ref=shared)
            own = log.put_json({"own": "c1"})
            log.append("c1", EventType.DECISION, kind="k", memory_ref=own)

            log.drop("c1")
            assert log.get_json(shared) == {"shared": True}
            with pytest.raises(LogCorruptError, match="missing"):
                log.get_json(own)
            log.drop("c2")
            assert (store._trees, store._blobs, store._named) == ({}, {}, {})

    def test_a_put_that_waits_for_its_line_survives_a_drop(self) -> None:
        with EventLog() as log:
            ref = log.put_json({"state": 1})
            log.append("c1", EventType.DECISION, kind="k", memory_ref=ref)
            assert (
                log.put_json({"state": 1}) == ref
            )  # c2 put it, its line is not there yet
            log.drop("c1")
            log.append("c2", EventType.DECISION, kind="k", memory_ref=ref)
            assert log.get_json(ref) == {"state": 1}
            log.drop("c2")
            assert _store(log)._blobs == {}

    def test_shape_level_stores_no_blob_in_memory_either(self) -> None:
        with EventLog(privacy=PrivacyLevel.SHAPE) as log:
            api = _api(event_log=log)
            conversation_id, _ = api.start_conversation()
            api.converse("hi", conversation_id)
            assert _store(log)._blobs == {}
            assert all(e["lvl"] == "shape" for e in log.read(conversation_id))

    def test_an_async_turn_starts_no_lane_thread(self) -> None:
        async def turn() -> list[str]:
            api = _api()
            conversation_id, _ = await api.astart_conversation()
            await api.aconverse("hi", conversation_id)
            return _types(api.event_log, conversation_id)

        before = {t.name for t in threading.enumerate()}
        types = asyncio.run(turn())
        started = {t.name for t in threading.enumerate()} - before
        assert EventType.TURN_END.value in types
        assert not [name for name in started if "log-lane" in name]


class TestDefaultApi:
    def test_an_api_with_no_argument_has_a_log_it_can_read(self) -> None:
        api = _api()
        log = api.event_log
        assert isinstance(log, EventLog) and log.root is None
        conversation_id, _ = api.start_conversation()
        api.converse("hi", conversation_id)
        types = _types(log, conversation_id)
        assert types.count(EventType.TURN_END.value) == 1
        assert EventType.LLM_REQUEST.value in types

    def test_fork_needs_no_directory(self) -> None:
        api = _api()
        conversation_id, _ = api.start_conversation()
        api.converse("one", conversation_id)
        api.update_context(conversation_id, {"note": "after the turn"})

        forked, state = api.fork(conversation_id, at_turn=1)
        assert state.current_state == "a" and "note" not in state.context_data
        assert api.get_current_state(forked) == "a"
        first = next(api.event_log.read(forked))
        assert first["forked_from"]["conversation_id"] == conversation_id

    def test_detach_and_resume_on_the_same_api(self) -> None:
        api = _api()
        conversation_id, _ = api.start_conversation()
        api.converse("one", conversation_id)
        api.detach(conversation_id)
        assert conversation_id not in api.list_active_conversations()
        assert list(api.event_log.read(conversation_id))  # kept: it did not end

        resumed, state = api.resume(conversation_id)
        assert (resumed, state.current_state) == (conversation_id, "a")
        api.converse("two", conversation_id)

    def test_two_apis_never_share_a_default_log(self) -> None:
        one, two = _api(), _api()
        conversation_id, _ = one.start_conversation()
        assert one.event_log is not two.event_log
        assert list(two.event_log.read(conversation_id)) == []

    def test_a_default_api_writes_no_file(self, tmp_path: Path) -> None:
        cwd, temp = tmp_path / "cwd", tmp_path / "temp"
        cwd.mkdir()
        temp.mkdir()
        code = (
            "from fsm_llm import API\n"
            "from fsm_llm.testing import MockLLM2Interface\n"
            f"api = API.from_definition({_FSM!r}, llm_interface=MockLLM2Interface())\n"
            "cid, _ = api.start_conversation()\n"
            "api.converse('hi', cid)\n"
            "print(len(list(api.event_log.read(cid))))\n"
            "api.close()\n"
        )
        env = {**child_env(), "TMPDIR": str(temp), "TEMP": str(temp), "TMP": str(temp)}
        done = subprocess.run(
            [sys.executable, "-c", code],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert int(done.stdout.strip()) > 0
        assert (list(cwd.iterdir()), list(temp.iterdir())) == ([], [])


class TestDrop:
    def test_the_apis_own_log_forgets_an_ended_conversation(self) -> None:
        api = _api()
        store = _store(api.event_log)
        kept, ended = api.start_conversation()[0], api.start_conversation()[0]
        api.converse("hi", kept)
        api.converse("hi", ended)
        api.end_conversation(ended)
        assert list(store._trees) == [kept]
        assert list(api.event_log.read(ended)) == []
        api.end_conversation(kept)
        assert (store._trees, store._blobs, store._loose) == ({}, {}, {})

    def test_a_failed_start_leaves_nothing(self) -> None:
        class _Down(MockLLM2Interface):
            def generate_response(self, request: Any) -> Any:
                raise RuntimeError("down")

        api = API.from_definition(_FSM, llm_interface=_Down())
        with pytest.raises(FSMError):
            api.start_conversation()
        assert _store(api.event_log)._trees == {}

    def test_a_hosts_log_keeps_an_ended_conversation_until_the_host_drops_it(
        self,
    ) -> None:
        with EventLog() as log:
            api = _api(event_log=log)
            conversation_id, _ = api.start_conversation()
            api.converse("hi", conversation_id)
            api.end_conversation(conversation_id)
            api.close()
            assert _types(log, conversation_id).count(EventType.TURN_END.value) == 1

            log.drop(conversation_id)
            store = _store(log)
            assert (log.conversation_ids(), store._blobs) == ([], {})


_WIDE = {f"seed_{n:04d}": f"value {n:04d} " * 8 for n in range(200)}


def _turns(api: API, count: int) -> tuple[str, list[tuple[int, int]]]:
    """Run *count* turns on a wide context; the blobs and their bytes after each turn."""
    conversation_id, _ = api.start_conversation(dict(_WIDE))
    store, sizes = _store(api.event_log), []
    for turn in range(count):
        api.converse(f"message {turn}", conversation_id)
        sizes.append((len(store._blobs), sum(map(len, store._blobs.values()))))
    return conversation_id, sizes


class TestNoHistory:
    def test_the_apis_own_log_keeps_no_history_and_a_hosts_does(
        self, tmp_path: Path
    ) -> None:
        assert _api().event_log.keeps_history is False
        assert EventLog().keeps_history and EventLog(tmp_path).keeps_history
        with pytest.raises(ValueError, match="history=False"):
            EventLog(tmp_path, history=False)

    def test_a_long_chat_holds_the_blobs_of_its_latest_turn_only(self) -> None:
        api = _api(max_history_size=2)
        conversation_id, sizes = _turns(api, 30)
        # the state after the turn is the one blob held, whatever came before it
        assert {count for count, _ in sizes} == {1}
        instance = api.fsm_manager.instances[conversation_id]
        now = canonical_json(state_blob(instance, api.fsm_definition))
        assert sizes[-1][1] == len(now) < 1.5 * sizes[0][1]
        lines = list(api.event_log.read(conversation_id))
        assert [e["type"] for e in lines].count(EventType.TURN_END.value) == 30

    def test_a_hosts_log_in_memory_keeps_every_blob(self) -> None:
        with EventLog() as log:
            _, sizes = _turns(_api(event_log=log, max_history_size=2), 30)
        counts = [count for count, _ in sizes]
        assert counts == sorted(counts) and counts[-1] >= 60  # a state at each boundary

    def test_a_fork_of_an_earlier_turn_is_refused_by_name(self) -> None:
        api = _api()
        conversation_id, _ = api.start_conversation()
        api.converse("one", conversation_id)
        api.converse("two", conversation_id)
        for earlier in (0, 1):
            with pytest.raises(FSMError, match=r"event_log=EventLog\(\)"):
                api.fork(conversation_id, at_turn=earlier)
        assert api.list_active_conversations() == [conversation_id]

    def test_the_same_fork_works_on_a_hosts_log(self) -> None:
        with EventLog() as log:
            api = _api(event_log=log)
            conversation_id, _ = api.start_conversation()
            api.converse("one", conversation_id)
            api.update_context(conversation_id, {"go": 1})
            api.converse("two", conversation_id)
            forked, state = api.fork(conversation_id, at_turn=1)
            assert (state.current_state, api.get_current_state(forked)) == ("a", "a")
            _, start = api.fork(conversation_id, at_turn=0)
            assert (
                start.conversation_history[-1]["system"]
                and "go" not in start.context_data
            )

    def test_fork_of_the_current_turn_detach_and_resume_still_work(self) -> None:
        api = _api()
        conversation_id, _ = _turns(api, 5)
        api.update_context(conversation_id, {"note": "between turns"})
        api.push_fsm(conversation_id, copy.deepcopy(_FSM), context_to_pass={"k": 1})
        api.converse("to the child", conversation_id)
        api.update_context(conversation_id, {"child_note": "kept"})
        live = (api.get_data(conversation_id), api.get_stack_depth(conversation_id))

        forked, _ = api.fork(conversation_id, at_turn=6)
        assert api.get_stack_depth(forked) == 2
        assert "child_note" not in api.get_data(forked)  # written after the cut

        api.detach(conversation_id)
        api.resume(conversation_id)
        assert (
            api.get_data(conversation_id),
            api.get_stack_depth(conversation_id),
        ) == live
        api.converse("after the resume", conversation_id)
        with pytest.raises(FSMError, match="latest finished turn"):
            api.fork(conversation_id, at_turn=6)

    def test_a_turn_that_is_open_keeps_what_the_turn_before_it_left(self) -> None:
        with EventLog(history=False) as log:
            first = log.put_json({"turn": 1})
            log.append("c1", EventType.TURN_START, frame=0, state_ref=first)
            log.append(
                "c1", EventType.TURN_END, frame=0, state_ref=first, outcome="committed"
            )
            second = log.put_json({"turn": 2})
            log.append("c1", EventType.TURN_START, frame=0, state_ref=second)
            assert log.get_json(first) == {"turn": 1}  # a fork of turn 1 still reads it
            log.append(
                "c1", EventType.TURN_END, frame=0, state_ref=second, outcome="committed"
            )
            with pytest.raises(LogCorruptError, match="missing"):
                log.get_json(first)
            assert log.get_json(second) == {"turn": 2}

    def test_what_an_answer_is_still_owed_keeps_its_blob(self) -> None:
        with EventLog(history=False) as log:
            state = log.put_json({"s": 1})
            log.append(
                "c1", EventType.CONTEXT_RECORD, frame=0, source="start", state_ref=state
            )
            payload = log.put_json({"payload": "p"})
            sent = log.append(
                "c1", EventType.NOTICE_SEND, frame=0, notice="paid", payload_ref=payload
            )
            arguments = log.put_json({"a": 1})
            log.append(
                "c1",
                EventType.TOOL_CALL,
                frame=0,
                name="t",
                call_id="x",
                arguments_ref=arguments,
            )
            delta = log.put_json({"context": {"k": 1}})
            log.append(
                "c1",
                EventType.CONTEXT_RECORD,
                frame=0,
                source="update_context",
                delta_ref=delta,
            )

            def turn() -> None:
                log.append("c1", EventType.TURN_START, frame=0, state_ref=state)
                log.append(
                    "c1",
                    EventType.TURN_END,
                    frame=0,
                    state_ref=state,
                    outcome="committed",
                )

            turn()
            assert _store(log)._blobs.keys() == {
                state,
                payload,
                arguments,
            }  # the delta is folded in
            log.append(
                "c1", EventType.NOTICE_DELIVER, frame=0, notice="paid", send_seq=sent
            )
            log.append(
                "c1", EventType.TOOL_RESULT, frame=0, name="t", call_id="x", status="ok"
            )
            turn()
            assert _store(log)._blobs.keys() == {state}

    def test_a_blob_two_conversations_hold_outlives_the_release_of_one(self) -> None:
        with EventLog(history=False) as log:
            shared, own = log.put_json({"definition": 1}), log.put_json({"s": "c1"})
            for cid in ("c1", "c2"):
                log.put_json({"definition": 1})
                log.append(
                    cid,
                    EventType.CONTEXT_RECORD,
                    frame=0,
                    source="start",
                    state_ref=shared,
                )
            log.append("c1", EventType.TURN_START, frame=0, state_ref=shared)
            log.append(
                "c1", EventType.TURN_END, frame=0, state_ref=own, outcome="committed"
            )
            assert _store(log)._blobs.keys() == {shared, own}
            log.drop("c2")
            assert _store(log)._blobs.keys() == {own}
            log.drop("c1")
            store = _store(log)
            assert (store._blobs, store._named, store._loose) == ({}, {}, {})

    def test_a_stack_the_fold_would_refuse_keeps_everything(self) -> None:
        with EventLog(history=False) as log:
            first = log.put_json({"s": 1})
            log.append(
                "c1", EventType.TURN_START, frame=1, state_ref=first
            )  # no push covers it
            second = log.put_json({"s": 2})
            log.append(
                "c1", EventType.TURN_END, frame=1, state_ref=second, outcome="committed"
            )
            assert _store(log)._blobs.keys() == {first, second}

    def test_the_log_holds_exactly_what_a_fold_reads(self) -> None:
        api = _api()
        conversation_id, _ = _turns(api, 3)
        api.push_fsm(conversation_id, copy.deepcopy(_FSM), context_to_pass={"k": 1})
        api.converse("to the child", conversation_id)
        log, read = api.event_log, set()

        def load(ref: str) -> Any:
            read.add(ref)
            return log.get_json(ref)

        assert fold_stack(log.read(conversation_id), load) is not None
        assert read == _store(log)._blobs.keys()


class TestNeedsADirectory:
    def test_prune_refuses_a_log_in_memory(self) -> None:
        with EventLog() as log:
            with pytest.raises(EventLogError, match=r"EventLog\(root\)"):
                log.prune(max_logs=1)

    def test_drop_refuses_a_directory_log(self, log: EventLog) -> None:
        log.append("c1", EventType.DECISION, kind="k")
        with pytest.raises(EventLogError, match="prune"):
            log.drop("c1")
        assert len(list(log.read("c1"))) == 1

    @pytest.mark.parametrize("given", [None, "memory"])
    def test_a_runner_refuses_a_log_in_memory(self, given: str | None) -> None:
        context = RunContext(event_log=EventLog() if given else None)
        with pytest.raises(FSMError, match=r"RunContext\(event_log=<directory>\)"):
            Runner(ExecutableRegistry(), context=context)

    def test_resume_of_an_ended_conversation_names_the_argument(self) -> None:
        api = _api()
        conversation_id, _ = api.start_conversation()
        api.end_conversation(conversation_id)
        with pytest.raises(FSMError, match="event_log=<directory>"):
            api.resume(conversation_id)
        with pytest.raises(FSMError, match="event_log=<directory>"):
            api.fork(conversation_id, at_turn=0)

    def test_a_directory_log_keeps_its_plain_message(self, tmp_path: Path) -> None:
        api = _api(event_log=tmp_path / "events")
        with pytest.raises(FSMError) as refused:
            api.resume("nobody")
        assert "in memory" not in str(refused.value)
        api.close()
