"""The event log in memory: the default of every ``API`` and ``EventLog()`` with no root.

Four layers: the store itself (lines, blobs, the count of the lines that name a blob), the
default ``API`` (it has a log, forks and resumes on it, writes no file), the drop rule (the
API's own log forgets an ended conversation, a host's ``EventLog()`` keeps it) and the
operations that need a directory (refused by name). Counts and bytes, never timing.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMError
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry, Runner
from fsm_llm.runtime import (
    EventLog,
    EventLogError,
    EventPayloadError,
    EventType,
    LogCorruptError,
    PrivacyLevel,
)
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
            assert (store._lines, store._blobs, store._named) == ({}, {}, {})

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
        api.update_context(conversation_id, {"go": 1})
        api.converse("two", conversation_id)
        assert api.get_current_state(conversation_id) == "b"

        forked, state = api.fork(conversation_id, at_turn=1)
        assert state.current_state == "a"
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
        assert list(store._lines) == [kept]
        assert list(api.event_log.read(ended)) == []
        api.end_conversation(kept)
        assert (store._lines, store._blobs, store._loose) == ({}, {}, {})

    def test_a_failed_start_leaves_nothing(self) -> None:
        class _Down(MockLLM2Interface):
            def generate_response(self, request: Any) -> Any:
                raise RuntimeError("down")

        api = API.from_definition(_FSM, llm_interface=_Down())
        with pytest.raises(FSMError):
            api.start_conversation()
        assert _store(api.event_log)._lines == {}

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
