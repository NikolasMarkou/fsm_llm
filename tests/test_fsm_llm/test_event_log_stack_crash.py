"""Crash proofs for the stack in the event log."""

from __future__ import annotations

import ast
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMError
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.stores import fold_stack, jsonl, read_events
from fsm_llm.testing import final_reply
from tests.conftest import current_timing_factor
from tests.test_fsm_llm import event_log_child as child
from tests.test_fsm_llm.event_log_support import (
    CHILD_MODULE,
    _Dead,
    child_process,
    reopen_after_kill,
    wait_ready,
    writer_bound,  # noqa: F401  (autouse: every test runs at bound None and 0)
)
from tests.test_fsm_llm.test_event_log_crash import _Crash
from tests.test_fsm_llm.test_event_log_jsonl import can_lock_in_child
from tests.test_fsm_llm.test_event_log_stack import _FOLD_TYPES, _folded_view, _Watched

_CARRY = {kind.value for kind in _FOLD_TYPES}
_View = tuple[int, list[tuple[str, dict[str, Any]]]]


@dataclass(frozen=True)
class _Golden:
    """The uncrashed run: its directory and root id, its events, and the live view at each
    state-carrying event keyed by ``seq``."""

    root: Path
    cid: str
    events: list[dict[str, Any]]
    views: dict[int, _View]

    def of(self, events: list[dict[str, Any]]) -> _View | None:
        """The golden view of a log holding *events*: the live view at the last state-carrying
        event (a replayed event, one whose ``seq`` came before, changes nothing)."""
        seen: set[int] = set()
        last = None
        for event in events:
            if event["seq"] not in seen and event["type"] in _CARRY:
                last = event["seq"]
            seen.add(event["seq"])
        return None if last is None else self.views[last]

    def at(self, cut: int) -> _View | None:
        return self.of(self.events[:cut])

    def cut(self, turn: int) -> int:
        """The ``seq`` a fork at *turn* stops at, read from the events (not from ``turn_cut``)."""
        if turn == 0:
            return next(e["seq"] for e in self.events if e["type"] == "turn/start") - 1
        return [e["seq"] for e in self.events if e["type"] == "turn/end"][turn - 1]

    def types(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["type"] == kind]


def _stacked_api(log: EventLog, llm: Any = None) -> API:
    llm = llm or child.stack_llm(child.scripted_replies())
    return child.chat_api(llm, log)


def _run_golden(root: Path) -> _Golden:
    with _Watched(root) as log:
        api = _stacked_api(log)
        log.api = api  # the hook reads the live view after each state-carrying append
        cid = child.stacked_start(api, log)
        child.stacked_finish(api, cid)
        log.api = None
        events = list(log.read(cid))
        views = dict(log.seen)
    return _Golden(root, cid, events, views)


@pytest.fixture(scope="module")
def golden(tmp_path_factory: pytest.TempPathFactory) -> _Golden:
    return _run_golden(tmp_path_factory.mktemp("golden"))


def _die_after(root: Path, survive: int) -> str:
    """Run the scenario until the (survive+1)-th write dies; return the root id of the log."""
    crash = _Crash(survive)
    with EventLog(root) as log, mock.patch.object(jsonl, "_write", crash):
        api = _stacked_api(log)
        with pytest.raises(_Dead):
            child.stacked_finish(api, child.stacked_start(api, log))
    assert crash.dead
    with EventLog(
        root
    ) as reopened:  # the dead writer's lock is free once its fd is closed
        (cid,) = reopened.conversation_ids()
    return cid


def _check_fork(
    api: API, golden: _Golden, cid: str, ends: int, want: _View | None
) -> None:
    """The last finished turn of a cut log forks to the live view at the end of that turn."""
    if want is None:
        with pytest.raises(FSMError):
            api.fork(cid, at_turn=0)
        return
    new_id, _ = api.fork(cid, at_turn=ends)
    assert child.stack_view(api, new_id) == golden.at(golden.cut(ends))
    api.end_conversation(new_id)
    with pytest.raises(ValueError):  # past the last finished turn
        api.fork(cid, at_turn=ends + 1)


class TestEveryDeathOffset:
    def test_each_offset_folds_forks_and_resumes_to_the_live_view_before_it(
        self, golden: _Golden, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # the death is a dropped write, so a real disk flush proves nothing and costs seconds
        monkeypatch.setattr(os, "fsync", lambda fd: None)
        monkeypatch.setattr(jsonl, "_fsync", lambda fd: None)
        unknown = 0
        for survive in range(len(golden.events)):  # EVERY k, including 0
            root = tmp_path / f"k{survive}"
            cid = _die_after(root, survive)
            with EventLog(root) as log:
                events = list(log.read(cid))
                # the log is exactly the acknowledged prefix of the golden run
                assert [(e["type"], e["frame"]) for e in events] == [
                    (e["type"], e["frame"]) for e in golden.events[:survive]
                ]
                want = golden.at(survive)
                folded = fold_stack(iter(events), log.get_json)
                assert (None if folded is None else _folded_view(folded)) == want
                llm = child.stack_llm([])
                api = _stacked_api(log, llm)
                ends = sum(e["type"] == "turn/end" for e in events)
                _check_fork(api, golden, cid, ends, want)
                if want is None:
                    with pytest.raises(FSMError):
                        api.resume(cid)
                    continue
                _, state = api.resume(cid)
                assert child.stack_view(api, cid) == want, survive
                assert llm.call_history == []  # nothing is retried, no model is asked
                assert list(log.read(cid))[:survive] == events
                unknown += len(state.unknown_tool_calls)
        assert unknown == 1  # the one offset between the tool/call and its tool/result


def _normal(view: Any) -> Any:
    return json.loads(json.dumps(view))


class TestRealProcesses:
    def test_the_capability_probe_says_run_on_every_ci_platform(self) -> None:
        # Non-vacuity: a probe that always said False would skip both process tests everywhere.
        if not can_lock_in_child():
            pytest.fail("the probe says this platform cannot run the child tests")

    def test_a_process_killed_mid_turn_at_frame_one_is_resumed_and_finishes(
        self, golden: _Golden, tmp_path: Path
    ) -> None:
        if not can_lock_in_child():
            pytest.skip("this platform cannot start a child that locks a file")
        root, ready, err = tmp_path / "log", tmp_path / "ready.json", tmp_path / "err"
        args = [CHILD_MODULE, str(root), str(ready), "stacked", "run"]
        with child_process(args, err) as proc:
            wait_ready(proc, ready, err)
            proc.kill()  # SIGKILL on POSIX, TerminateProcess on Windows
            proc.wait(timeout=60 * current_timing_factor())
        announced = json.loads(ready.read_text(encoding="utf-8"))
        cid, expected = announced["conversation_id"], announced["expected"]
        events = list(
            read_events(root / "logs" / f"{cid}.jsonl")
        )  # a torn tail is ignored
        assert [e["type"] for e in events[-5:]] == [
            "turn/end",
            "tool/call",
            "turn/start",
            "executor/start",
            "llm/request",
        ]
        assert {e["frame"] for e in events[-5:]} == {
            1
        }  # killed inside the child's turn
        with EventLog(root) as log:
            llm = child.stack_llm([final_reply("5")])
            api = _stacked_api(log, llm)
            resumed, state = reopen_after_kill(lambda: api.resume(cid))
            assert resumed == cid
            assert _normal(child.stack_view(api, cid)) == expected  # the pre-turn state
            assert [(c["call_id"], c["status"]) for c in state.unknown_tool_calls] == [
                ("in-flight", "unknown")
            ]
            assert (
                llm.call_history == []
            )  # the in-flight tool and its model call: not re-run
            child.stacked_finish(
                api, cid
            )  # the child answers, it pops, the root goes on
            assert child.stack_view(api, cid) == golden.at(len(golden.events))
            after = list(log.read(cid))
            assert [e["seq"] for e in after] == list(range(1, len(after) + 1))
            assert [
                e["source"]
                for e in after
                if e["type"] == "context/record" and e.get("source") == "resume"
            ] == ["resume"]
            assert [
                e["status"]
                for e in after
                if e["type"] == "tool/result" and e["call_id"] == "in-flight"
            ] == ["unknown"]
            folded = fold_stack(iter(after), log.get_json)
            assert folded is not None and _folded_view(folded) == child.stack_view(
                api, cid
            )
        # Unverified until the Windows run: msvcrt lock release after TerminateProcess.


class TestThisFile:
    def test_no_test_of_this_file_carries_a_marker(self) -> None:
        # CI deselects slow, integration and real_llm: a marked kill test would never run there
        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        marks = {
            n.attr
            for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and ast.unparse(n.value) == "pytest.mark"
        }
        assert not marks & {"slow", "integration", "real_llm", "examples"}
        assert not any(
            isinstance(n, ast.Name) and n.id == "pytestmark" for n in ast.walk(tree)
        )
