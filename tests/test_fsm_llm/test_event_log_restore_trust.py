"""What a rebuilt tree trusts and keeps (the fix round of its whole-diff review): each
finding has a test that fails on the parent commit, and a named mutant that turns it red.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.engine.api import forks
from fsm_llm.llm import LLMInterface
from fsm_llm.runtime import EventLog, EventType, LogCorruptError, retention
from fsm_llm.runtime.privacy import SHAPE_FIELDS
from fsm_llm.runtime.stores import fold_stack
from fsm_llm.testing import ScriptedLLM
from tests.conftest import symlink_or_skip
from tests.test_fsm_llm import test_event_log_forks as _forks
from tests.test_fsm_llm.event_log_support import has_writer
from tests.test_fsm_llm.test_event_log_forks import (
    _GRANT,
    _KIDS,
    _api,
    _forge,
    _kid_id,
    _nothing_left,
    _raw,
    _stacked,
)
from tests.test_fsm_llm.test_event_log_stack import _ROOT, _of

_PUSH = EventType.STACK_PUSH
_ROUTES = ["fork", "resume"]


def _restore(log: EventLog, api: API, tid: str, route: str) -> str:
    """Rebuild the hand-written tree *tid* through *route* and return the new root id."""
    if route == "fork":
        return api.fork(tid, at_turn=2)[0]
    log.release(tid)  # the hand-written tree's writer, as a dead process would free it
    return api.resume(tid)[0]


class TestPruneStatsAgainBeforeTheUnlink:
    """W1: a re-put between the sweep's stat and its unlink must keep the blob."""

    @staticmethod
    def _old_blob_and_candidate(log: EventLog) -> tuple[str, Path]:
        ref = log.put_json({"definition": "shared child FSM"})
        path = log.root / "blobs" / ref[7:9] / ref[9:]
        old = path.stat().st_mtime - 7200
        os.utime(path, (old, old))
        log.append("oldconv", EventType.CONTEXT_RECORD, frame=0, source="x")
        log.release("oldconv")  # a candidate log makes the pass run
        os.utime(log.root / "logs" / "oldconv.jsonl", (old, old))
        return ref, path

    @staticmethod
    def _spy(monkeypatch: pytest.MonkeyPatch, path: Path, between: Any) -> list[int]:
        real, seen = getattr(retention, "_stat", os.stat), [0]

        def stat(p: Any) -> Any:
            if os.fspath(p) == os.fspath(path):
                seen[0] += 1
                if seen[0] == 2:  # right before the unlink
                    between()
            return real(p)

        monkeypatch.setattr(retention, "_stat", stat, raising=False)
        return seen

    def test_a_blob_re_put_between_the_two_stats_stays_and_is_young(
        self, log: EventLog, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ref, path = self._old_blob_and_candidate(log)
        seen = self._spy(
            monkeypatch, path, lambda: log.put_json({"definition": "shared child FSM"})
        )
        report = log.prune(max_age_seconds=3600)
        assert seen[0] == 2 and (report.blobs_removed, report.blobs_young) == (0, 1)
        assert log.get_json(ref) == {"definition": "shared child FSM"}

    def test_a_blob_nobody_touched_still_goes_after_two_stats(
        self, log: EventLog, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, path = self._old_blob_and_candidate(log)
        seen = self._spy(monkeypatch, path, lambda: None)
        report = log.prune(max_age_seconds=3600)
        assert seen[0] == 2 and (report.blobs_removed, report.blobs_young) == (1, 0)
        assert not path.exists()

    def test_a_dry_run_stats_once_and_removes_nothing(
        self, log: EventLog, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, path = self._old_blob_and_candidate(log)
        seen = self._spy(monkeypatch, path, lambda: None)
        report = log.prune(max_age_seconds=3600, dry_run=True)
        assert seen[0] == 1 and report.blobs_removed == 1 and path.exists()


class TestAFrameKeepsItsOwnLifetimeLimits:
    """W2: the explicit limits of a pushed frame ride the push, with a FRESH count."""

    def test_a_fork_of_a_fork_keeps_the_limits_through_its_own_log(
        self, log: EventLog
    ) -> None:
        api = _api(log)
        cid = _stacked(api, 2, max_steps=2, max_seconds=30)
        first = api.fork(cid, at_turn=2)[0]
        (restored,) = _of(log, first, _PUSH)
        assert (restored["max_steps"], restored["max_seconds"]) == (2, 30)
        second = api.fork(first, at_turn=0)[
            0
        ]  # genesis: the fork's whole log, frame included
        budget = api.fsm_manager._turn_budgets[_kid_id(api, second)]
        assert (budget.max_steps, budget.max_seconds, budget.steps_taken) == (2, 30, 0)

    def test_the_push_logs_what_the_frame_has_and_nothing_else(
        self, log: EventLog
    ) -> None:
        api = _api(log)
        plain = _stacked(api, 2)
        (push,) = _of(log, plain, _PUSH)
        assert "max_steps" not in push and "max_seconds" not in push
        limited = _stacked(api, 2, max_steps=3, max_seconds=12.5)
        (push,) = _of(log, limited, _PUSH)
        assert (push["max_steps"], push["max_seconds"]) == (3, 12.5)

    def test_the_api_default_fills_only_a_limit_the_frame_never_had(
        self, log: EventLog, after_crash: Any
    ) -> None:
        plain = _stacked(_api(log), 2)
        limited = _stacked(_api(log), 2, max_steps=2)
        api = _api(after_crash(), max_steps=9)
        for cid, expected in ((plain, 9), (limited, 2)):
            root = api.resume(cid)[0]
            assert api.fsm_manager._turn_budgets[_kid_id(api, root)].max_steps == (
                expected
            )

    def test_a_limit_at_the_shape_level_is_a_number_and_no_reference(
        self, tmp_path: Path
    ) -> None:
        assert {"max_steps", "max_seconds"} <= SHAPE_FIELDS[_PUSH]
        with EventLog(tmp_path / "shape", privacy="shape") as shaped:
            cid = _stacked(_api(shaped), 2, max_steps=3)
            (push,) = _of(shaped, cid, _PUSH)
        assert push["max_steps"] == 3
        assert not [k for k in push if k.endswith("_ref")]

    def test_forged_but_valid_limits_come_back(self, log: EventLog) -> None:
        api = _api(log)
        tid = _forge(log, api, child=_KIDS, push={"max_steps": 2, "max_seconds": 30})
        root = api.fork(tid, at_turn=2)[0]
        budget = api.fsm_manager._turn_budgets[_kid_id(api, root)]
        assert (budget.max_steps, budget.max_seconds) == (2, 30.0)


class _GenerateOnly(LLMInterface):
    """An interface without ``complete``: it cannot classify."""

    def generate_response(self, request: Any) -> Any:
        raise NotImplementedError


class TestAClassifierTheApiCannotRunIsALogFact:
    """A definition out of the log that needs an interface this API lacks is corrupt."""

    @pytest.mark.parametrize("route", _ROUTES)
    def test_it_is_a_corrupt_log_and_leaves_nothing(
        self, log: EventLog, route: str
    ) -> None:
        child = copy.deepcopy(_KIDS)
        child["states"]["talk"]["conversation"]["classification_extractions"] = [
            {
                "field_name": "i",
                "intents": [{"name": n, "description": n} for n in ("a", "b")],
                "fallback_intent": "a",
            }
        ]
        tid = _forge(log, _api(log), child=child)
        api = API(copy.deepcopy(_ROOT), llm_interface=_GenerateOnly(), event_log=log)
        with pytest.raises(LogCorruptError):
            _restore(log, api, tid, route)
        _nothing_left(api, log)


class TestASymlinkedLogIsRefusedBeforeTheLock:
    """N2: the appends of a resume must not land outside the log root."""

    def test_resume_refuses_a_link_and_the_target_never_grows(
        self, log: EventLog, after_crash: Any, tmp_path: Path
    ) -> None:
        api = _api(log)
        cid, _ = api.start_conversation()
        api.converse("Ann", cid)
        fresh = after_crash()
        path = fresh.root / "logs" / f"{cid}.jsonl"
        target = tmp_path / "elsewhere.txt"
        path.replace(target)
        symlink_or_skip(path, target)
        size = target.stat().st_size
        with pytest.raises(LogCorruptError, match="not a regular file"):
            _api(fresh).resume(cid)
        assert target.stat().st_size == size and path.is_symlink()
        assert not has_writer(fresh, cid)


_FORGED: dict[str, Any] = {"_approval_granted": _GRANT, "_run_output_keys": ["x"]}


class TestARestoreSeedsOnlyPublicKeys:
    @pytest.mark.parametrize("route", _ROUTES)
    def test_a_grant_that_got_past_the_fold_seeds_neither_the_root_nor_a_frame(
        self, log: EventLog, monkeypatch: pytest.MonkeyPatch, route: str
    ) -> None:
        """The restore seams themselves, behind a fold that stopped filtering."""
        api = _api(log)
        tid = _forge(log, api, child=_KIDS, child_context={"topic": "x"})
        real = forks.fold_stack

        def lying(events: Any, get_json: Any) -> Any:
            projection = real(events, get_json)
            for state in (projection.root, *(f.state for f in projection.frames)):
                state.context_data.update(_FORGED)
            return projection

        monkeypatch.setattr(forks, "fold_stack", lying)
        root = _restore(log, api, tid, route)
        for conversation, public in ((root, "name"), (_kid_id(api, root), "topic")):
            raw = _raw(api, conversation)
            assert raw[public]
            assert not raw.keys() & _FORGED.keys()


class TestAStartIsNeverFiltered:
    """The ONE restore body drops a forged internal key of a log (``TestForgedRoutesThroughResume``
    in ``test_event_log_resume.py``); a conversation start (agents seed ``_max_iterations``
    there) is never filtered."""

    def test_a_conversation_start_still_seeds_an_internal_key(self) -> None:
        """The negative control: the filter sits at the restore, never at the start."""
        api = API(
            copy.deepcopy(_ROOT), llm_interface=ScriptedLLM([], default_response="ok")
        )
        cid, _ = api.start_conversation(initial_context={"_max_iterations": 3})
        assert _raw(api, cid)["_max_iterations"] == 3


@pytest.fixture
def forge_blob(monkeypatch: pytest.MonkeyPatch) -> Any:
    """``forge_blob(state, **fields)``: every state blob ``_forge`` writes for *state* carries
    *fields* as given (a forged blob, written by hand into the log's blob store)."""
    extra: dict[str, dict[str, Any]] = {}
    real = _forks._sblob

    def sblob(fsm_id: str, state: str, internal: Any = None, **context: Any) -> Any:
        blob = real(fsm_id, state, internal, **context)
        blob.update(extra.get(state, {}))
        return blob

    monkeypatch.setattr(_forks, "_sblob", sblob)
    return lambda state, **fields: extra.setdefault(state, {}).update(fields)


class TestAForgedBlobIsCorruptAtTheFold:
    """D2 (runtime audit 1.4): the fold checks the type of a state blob's parts and of a whole
    delta, so a forged log says ``LogCorruptError`` and never a raw ``ValueError`` or a
    ``frozenset("abc")``. A delta PART that is not an object is skipped (R-A1)."""

    # a fork at turn 1 cuts before a delta appended after that turn, so it is not a route here

    # a fork at turn 2 cuts before a delta appended after the child's turn, so it is not a route

    def test_the_fold_stack_refuses_a_forged_root_and_a_forged_frame(
        self, log: EventLog, forge_blob: Any
    ) -> None:
        forge_blob("chat", working_memory="bad")
        tid = _forge(log, _api(log), child=_KIDS)
        with pytest.raises(LogCorruptError):
            fold_stack(log.read(tid), log.get_json)
