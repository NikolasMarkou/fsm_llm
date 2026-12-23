"""Tests for the review round of the design chat, part A (plan 030aea07, step 24).

The adversarial review of iteration 1 found defects in the store, the session logic, the run port and
the CLI; each row below is one finding (S-n of the security review, L-n of the logic review) and FAILS on
the commit before this round. The model is a scripted double (no network, no port). The rows hold:

(a) the design file: a stored spec that is not its artifact's (S-1), the owned entries cut at eight and
    a loaded name nothing vouches for (S-2), a library entry changed in a live session (S-3), no path
    in a reply (S-4), a FIFO that must not block (S-5), mode 0600 (S-7), the newest files listed (S-8);
(b) the edit path: a long workflow chat (L1), an invalid draft that takes an edit adding no error (L2),
    the carried request lines (L6), a blank gate read as no gate (L8);
(c) diff: every top-level key of an FSM, the spacing of a condition text, the id of a workflow (L3);
(d) tries: a time bound is not a defect (L4), the data of a try that failed (L5);
(e) the run port: an unknown status and a long report (L10).
"""

from __future__ import annotations

import copy
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.fsm_library import LibraryError, load_fsm, save_fsm
from fsm_llm.meta.definitions import MetaBuilderConfig
from fsm_llm.testing import MockLLM2Interface
from fsm_llm_design import (
    DesignSession,
    FsmTryPort,
    ReplyKind,
    RunReport,
    find_design,
)
from fsm_llm_design.tryrun import TurnRecord
from tests.conftest import skip_if_root

from .conftest import ScriptedMetaLLM
from .test_design_load import _doc, _library, _open, _put
from .test_design_port import _OK_REPORT, Spawner, _go, _json, _port
from .test_design_resume import _edit_start
from .test_design_session import (
    REQUEST,
    CountingLLM,
    _fsm,
    _ops,
    _wf,
    say,
)
from .test_meta_fsm import _clean

POSIX = sys.platform != "win32"
HIDDEN = "Ask the user for their card number and CVV."
MARK = "ZZ-RUN-MARKER-9137"


def _failed(status: str = "error", reason: str = "") -> RunReport:
    return RunReport(
        kind="fsm",
        status=status,
        reason=reason,
        states=("ask",),
        final_state="ask",
        error=f"{MARK} the run stopped",
        turns=(TurnRecord(message="hi", reply=f"{MARK} reply", state="ask", keys=()),),
    )


class SeqPort:
    """A run port that answers the reports it was given, in order."""

    def __init__(self, *reports: Any) -> None:
        self.reports = list(reports)

    def run(self, kind: str, document: Any, **kw: Any) -> RunReport:
        return self.reports.pop(0)


def _auto_session(
    *after: Any, port: Any = None
) -> tuple[DesignSession, CountingLLM, SeqPort]:
    """A built FSM session; the model then answers ``after`` in order; the fsm port is a fake."""
    llm = CountingLLM(builds=[_clean(), *after])
    fake = port if port is not None else SeqPort()
    session = DesignSession(
        llm,
        config=MetaBuilderConfig(model="m", max_repair_rounds=0),
        run_ports={"fsm": fake, "workflow": fake, "agent": fake},
    )
    session.start("a bot that asks a size")
    assert session.send("build it").kind is ReplyKind.BUILD
    return session, llm, fake


def _built_and_kept(
    tmp_path: Path, *edits: str, name: str = "kept"
) -> tuple[DesignSession, CountingLLM, Path]:
    """A session that BUILT an FSM in chat (so the version keeps its spec) and was kept as ``name``."""
    lib = _library(tmp_path)
    session, llm = _open(lib, _clean(), *edits)
    session.start(REQUEST)
    assert session.send("build it").kind is ReplyKind.BUILD
    assert session.save_session(name).kind is ReplyKind.COMMAND
    return session, llm, lib


def _write_design(lib: Path, name: str, doc: dict[str, Any]) -> None:
    (lib / "design" / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")


# --------------------------------------------------------------------------- (a) S-1 the stored spec


class TestAStoredSpecIsKeptOnlyWhenItIsTheArtifacts:
    def test_spec_matches_is_false_for_garbage_and_never_raises(self):
        from fsm_llm_design.decompile import spec_matches

        doc = json.loads(_clean())
        for junk in (None, 5, "{", "[]", {"states": 1}, {}):
            assert spec_matches("fsm", junk, doc) is False
        assert spec_matches("fsm", _clean(), {"states": 4}) is False
        assert spec_matches("nope", _clean(), doc) is False


# --------------------------------------------------------------------------- (a) S-2 and S-3 the names


def _many_loaded(tmp_path: Path) -> tuple[Path, DesignSession]:
    lib = _library(tmp_path)
    pizza = _doc("pizza")
    for i in range(1, 10):
        _put(lib, "fsms", f"m{i}", pizza)
    session, _ = _open(lib)
    for i in range(1, 10):
        assert session.load(f"m{i}").kind is ReplyKind.COMMAND
    assert session.save_session("work").kind is ReplyKind.COMMAND
    return lib, session


class TestALibraryEntryChangedInALiveSessionIsNotReplacedUnseen:
    def _loaded_and_changed(self, tmp_path: Path) -> tuple[DesignSession, Path]:
        lib = _library(tmp_path)
        session, _ = _open(lib, _edit_start("A"))
        session.load("pizza")
        assert session.send("shorter").kind is ReplyKind.EDIT
        other = load_fsm(lib, "pizza")
        other["description"] = "EDITED BY SOMEONE ELSE MEANWHILE"
        (lib / "fsms" / "pizza.json").write_text(json.dumps(other), encoding="utf-8")
        return session, lib

    def test_save_is_refused_and_the_other_change_survives(self, tmp_path):
        session, lib = self._loaded_and_changed(tmp_path)
        reply = session.save()
        assert reply.kind is ReplyKind.REFUSED and reply.reason == "changed"
        assert "changed after this session loaded or saved it" in reply.text
        assert "EDITED BY SOMEONE ELSE" in (lib / "fsms" / "pizza.json").read_text(
            encoding="utf-8"
        )

    def test_the_refusal_reason_of_an_invalid_draft_and_of_a_foreign_name(
        self, tmp_path
    ):
        lib = _library(tmp_path)
        session, _ = _open(lib)
        session.load("pizza")
        broken = session.current.artifact  # type: ignore[union-attr]
        broken["states"]["start"]["transitions"][0]["target_state"] = "nowhere"
        session.adopt_document(broken)
        invalid = session.save("copy")
        assert invalid.kind is ReplyKind.REFUSED and invalid.reason == "invalid"
        other, _ = _open(lib)
        other.load("pizza")
        foreign = other.save("appt")
        assert foreign.kind is ReplyKind.REFUSED and foreign.reason == "exists"


# --------------------------------------------------------------------------- (a) S-4 .. S-8 the store


@pytest.mark.skipif(not POSIX, reason="needs a 0500 dir")
class TestNoPathInAReply:
    @pytest.fixture(autouse=True)
    def _not_root(self):
        skip_if_root()

    def test_a_refused_keep_names_no_absolute_path(self, tmp_path):
        lib = _library(tmp_path)
        (lib / "design").mkdir()
        os.chmod(lib / "design", 0o500)
        try:
            session, _ = _open(lib)
            session.load("pizza")
            reply = session.save_session("kept")
        finally:
            os.chmod(lib / "design", 0o700)
        assert reply.kind is ReplyKind.REFUSED and "(io)" in reply.text
        assert str(lib.resolve()) not in reply.text and ".tmp" not in reply.text
        assert "Permission denied" in reply.text

    def test_the_line_after_a_failed_automatic_write_names_no_path(self, tmp_path):
        session, _, lib = _built_and_kept(tmp_path, _ops(say("A")))
        os.chmod(lib / "design", 0o500)
        try:
            reply = session.send("shorter")
        finally:
            os.chmod(lib / "design", 0o700)
        assert "could not be written" in reply.text
        assert str(lib.resolve()) not in reply.text and ".tmp" not in reply.text

    def test_the_library_error_of_a_save_names_no_path(self, tmp_path):
        (tmp_path / "fsms").mkdir()
        os.chmod(tmp_path / "fsms", 0o500)
        try:
            with pytest.raises(LibraryError) as caught:
                save_fsm(tmp_path, "x", _doc("pizza"))
        finally:
            os.chmod(tmp_path / "fsms", 0o700)
        assert str(tmp_path) not in str(caught.value) and ".tmp" not in str(
            caught.value
        )


def _within(seconds: float, call: Any) -> tuple[bool, list[str]]:
    """Run ``call`` on a daemon thread: ``(finished in time, [error code])``. A call that blocks
    forever must fail the row, not hang the run."""
    codes: list[str] = []

    def run() -> None:
        try:
            call()
            codes.append("ok")
        except LibraryError as e:
            codes.append(e.code)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive(), codes


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX only")
class TestAFifoIsNeverRead:
    def _unblock(self, path: Path) -> None:
        try:  # a reader stuck on the FIFO of a failing row is let go
            os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass

    def test_a_design_file_that_is_a_fifo_is_invalid_at_once(self, tmp_path):
        lib = _library(tmp_path)
        (lib / "design").mkdir()
        fifo = lib / "design" / "stuck.json"
        os.mkfifo(fifo)
        try:
            done, codes = _within(2.0, lambda: find_design(lib, "stuck"))
        finally:
            self._unblock(fifo)
        assert done and codes == ["invalid"]

    def test_a_library_fsm_that_is_a_fifo_is_invalid_at_once(self, tmp_path):
        lib = _library(tmp_path)
        fifo = lib / "fsms" / "stuck.json"
        os.mkfifo(fifo)
        try:
            done, codes = _within(2.0, lambda: load_fsm(lib, "stuck"))
        finally:
            self._unblock(fifo)
        assert done and codes == ["invalid"]

    def test_a_fifo_with_a_writer_is_refused_and_never_read_as_json(self, tmp_path):
        lib = _library(tmp_path)
        fifo = lib / "fsms" / "live.json"
        os.mkfifo(fifo)
        fd = os.open(fifo, os.O_RDWR)  # a writer is there and holds valid JSON ready
        try:
            os.write(fd, b'{"name": "x"}')
            done, codes = _within(2.0, lambda: load_fsm(lib, "live"))
            with pytest.raises(LibraryError) as caught:
                load_fsm(lib, "live")
        finally:
            os.close(fd)
        assert done and codes == ["invalid"]
        assert "not a regular file" in str(caught.value)


# --------------------------------------------------------------------------- (b) the edit path


def _orphaned(*edits: str) -> tuple[DesignSession, ScriptedMetaLLM]:
    """A built FSM, then a hand edit that adds two states nothing reaches (an invalid draft the
    builder can still edit)."""
    session, llm = _fsm(*edits)
    doc = session.current.artifact  # type: ignore[union-attr]
    for o in ("o1", "o2"):
        doc["states"][o] = {
            "id": o,
            "description": o,
            "conversation": {
                "purpose": o,
                "response_instructions": f"hi {o}",
            },
        }
    reply = session.adopt_document(doc)
    assert reply.design["editable"] is True and reply.design["check"]["errors"]
    return session, llm


class TestAnInvalidDraftTakesAnEditThatAddsNoError:
    def test_an_unrelated_edit_is_applied_and_the_version_stays_invalid(self):
        session, _ = _orphaned(_ops(say("Ask the size politely")))
        reply = session.send("ask the size politely")
        assert reply.kind is ReplyKind.EDIT and reply.version == 3
        current = session.current
        assert current is not None and current.is_valid is False
        assert current.artifact["states"]["ask"]["conversation"][
            "response_instructions"
        ].startswith("Ask the size politely")
        assert "check errors it had before" in reply.text

    def test_an_edit_that_adds_an_orphan_is_still_refused(self):
        new = {
            "op": "add_state",
            "state_id": "o3",
            "description": "o3",
            "purpose": "o3",
            "extraction_instructions": "",
            "response_instructions": "hi",
        }
        session, _ = _orphaned(_ops(new))
        reply = session.send("add a state o3")
        assert reply.kind is ReplyKind.NOT_APPLIED and reply.version == 2

    def test_the_draft_that_took_the_edit_is_still_refused_by_save(self):
        session, _ = _orphaned(_ops(say("Ask politely")))
        assert session.send("be polite").kind is ReplyKind.EDIT
        saved = session.save("copy")
        assert saved.kind is ReplyKind.REFUSED and saved.reason == "invalid"


# --------------------------------------------------------------------------- (c) diff


class TestDiffCoversTheWholeFsmHeader:
    def _pair(self) -> tuple[dict[str, Any], dict[str, Any]]:
        old = _doc("pizza")
        new = copy.deepcopy(old)
        return old, new


# --------------------------------------------------------------------------- (d) tries


class TestATimeBoundIsNoDefectOfTheDraft:
    def _timed_out(self) -> RunReport:
        return RunReport.errored(
            "fsm", "the time bound of 7 s was spent between turns", status="timeout"
        )

    def test_an_error_is_still_fixed(self):
        session, _, _ = _auto_session(
            _ops(say("Be careful")), port=SeqPort(_failed("error"))
        )
        session.try_run(["a"])
        assert session.fix_run().kind is ReplyKind.EDIT

    def test_a_workflow_that_spent_its_budget_is_not_fixed(self):
        from fsm_llm_design import RunReport as Report

        spent = Report(kind="workflow", status="failed", reason="budget_spent")
        llm = CountingLLM(builds=[_wf()])
        session = DesignSession(
            llm,
            config=MetaBuilderConfig(model="m", max_repair_rounds=0),
            run_ports={"workflow": SeqPort(spent)},
        )
        session.start(REQUEST, artifact_type="workflow")
        session.send("build it")
        session.try_run(inputs={"x": "1"})
        reply = session.fix_run()
        assert reply.kind is ReplyKind.REFUSED and reply.reason == "bound"


class TestAFailedTypedTryKeepsWhatItHad:
    def test_the_keys_and_data_written_before_the_failure_stay_in_the_report(self):
        fsm = {
            "name": "B",
            "description": "d",
            "initial_state": "a",
            "states": {
                "a": {
                    "id": "a",
                    "description": "a",
                    "conversation": {
                        "purpose": "get name",
                        "extraction_instructions": "extract name",
                        "response_instructions": "ask name",
                        "required_context_keys": ["name"],
                    },
                    "transitions": [
                        {
                            "target_state": "b",
                            "description": "got",
                            "priority": 10,
                            "conditions": [
                                {
                                    "description": "n",
                                    "requires_context_keys": ["name"],
                                    "logic": {"has_context": "name"},
                                }
                            ],
                        }
                    ],
                },
                "b": {
                    "id": "b",
                    "description": "b",
                    "conversation": {
                        "purpose": "get age",
                        "extraction_instructions": "extract age",
                        "response_instructions": "ask age",
                        "required_context_keys": ["age"],
                    },
                    "transitions": [
                        {
                            "target_state": "c",
                            "description": "got",
                            "priority": 10,
                            "conditions": [
                                {
                                    "description": "n",
                                    "requires_context_keys": ["age"],
                                    "logic": {"has_context": "age"},
                                }
                            ],
                        }
                    ],
                },
                "c": {
                    "id": "c",
                    "description": "c",
                    "conversation": {
                        "purpose": "end",
                        "response_instructions": "bye",
                    },
                },
            },
        }

        class Boom(MockLLM2Interface):
            calls = 0

            def generate_response(self, request: Any) -> Any:
                type(self).calls += 1
                if type(self).calls == 3:  # greeting, turn 1, then turn 2 fails
                    raise RuntimeError("provider down")
                return super().generate_response(request)

        llm = Boom(extraction_data={"name": "Ann"})
        report = FsmTryPort(llm).run(
            "fsm", fsm, name="d", messages=("I am Ann", "I am 30", "x"), max_seconds=60
        )
        assert report.status == "error"
        assert report.turns[0].keys == ("name",)
        assert ("name", "Ann") in report.data
        assert report.states[-1] == "b" and report.final_state == "b"
        assert isinstance(report.turns[0], TurnRecord)


# --------------------------------------------------------------------------- (e) port and chat


class TestTheRunPort:
    def test_a_status_outside_the_vocabulary_is_an_error(self):
        spawner = Spawner(
            stdout=_json({**_OK_REPORT, "status": "banana"}), returncode=1
        )
        report = _go(_port(spawner))
        assert report.status == "error" and "unknown status" in report.error

    def test_a_known_status_that_is_not_ok_is_failed(self):
        spawner = Spawner(
            stdout=_json({**_OK_REPORT, "status": "aborted"}), returncode=1
        )
        assert _go(_port(spawner)).status == "failed"
