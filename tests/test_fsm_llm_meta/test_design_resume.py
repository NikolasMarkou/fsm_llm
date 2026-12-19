"""Tests for durable design sessions: ``save_session``, ``resume`` and the automatic write (plan 030aea07, step 22).

A session is kept in ``<library>/design/NAME.json`` once the user asks (D-034), the file is written again
inside the reply of every change, and ``resume`` reopens it with the cursor, the names and every document
checked again (D-036). The model is a scripted double (no network). The rows hold:

(a) NOTHING is written before ``save_session``: load, edit, undo, save and show leave the folder alone;
(b) ``save_session``: the name rules, the refusals in plain words, the exclusive create, the owner rule,
    what the file holds and what it never holds;
(c) the automatic write after an accepted version, an undo, a redo, a goto, a load and a ``save``, and
    none after a refused change or a read; a failed write is one plain line and never a failed turn;
(d) ``resume``: versions, cursor, requirements, names and kind come back, undo works across the restart,
    the next change starts from the current version and numbers on, no model call;
(e) the library entry a session owned: owned again when unchanged, not when changed, kept when missing;
(f) HOSTILE FILES: every document is judged again, a stored verdict is not read, request lines are
    defanged, a refused resume changes nothing and never raises;
(g) the three kinds (fsm, workflow, agent), a read-only document and the ``design`` object.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.design_library import save_design
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.meta.design import DesignSession, ReplyKind
from fsm_llm.meta.design import session_durable as durable_module
from tests.conftest import symlink_or_skip

from .test_design_load import (
    FIXTURES,
    _library,
    _open,
    _sent,
    _wf_reply,
)
from .test_design_session import CountingLLM, _ops


def _edit_start(text: str = "Hi") -> str:
    return _ops(
        {"op": "update_state", "state_id": "start", "response_instructions": text}
    )


def _design_file(root: Path, name: str = "pizza") -> dict[str, Any]:
    return json.loads((root / "design" / f"{name}.json").read_text(encoding="utf-8"))


def _kept(
    tmp_path: Path, *edits: str, name: str = "pizza"
) -> tuple[DesignSession, CountingLLM, Path]:
    """A session that loaded ``pizza`` and was kept as ``name``, with ``edits`` answered in order."""
    lib = _library(tmp_path)
    session, llm = _open(lib, *edits)
    session.load("pizza")
    assert session.save_session(name).kind is ReplyKind.COMMAND
    return session, llm, lib


def _files(root: Path) -> list[str]:
    return sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
    )


# --------------------------------------------------------------------------- (a) nothing unasked


class TestNothingIsWrittenUnasked:
    def test_a_refused_save_session_writes_nothing(self, tmp_path):
        lib = _library(tmp_path)
        session, _ = _open(lib)
        assert session.save_session("x").kind is ReplyKind.REFUSED  # no draft yet
        session.load("pizza")
        assert session.save_session("../evil").kind is ReplyKind.REFUSED
        assert not (lib / "design").exists()

    def test_the_session_name_is_none_until_kept(self, tmp_path):
        session, _ = _open(_library(tmp_path))
        session.load("pizza")
        assert session.session_name is None
        assert session.snapshot().as_dict()["session_name"] is None


# --------------------------------------------------------------------------- (b) save_session


class TestSaveSession:
    def test_no_library_is_a_plain_refusal(self, tmp_path):
        from fsm_llm.meta.definitions import MetaBuilderConfig
        from tests.test_fsm_llm_meta.test_design_session import _clean

        llm = CountingLLM(builds=[_clean()])
        session = DesignSession(
            llm, config=MetaBuilderConfig(model="m", max_repair_rounds=0)
        )
        session.start("a bot")
        session.send("build it")
        reply = session.save_session("x")
        assert reply.kind is ReplyKind.REFUSED and "no library" in reply.text


# --------------------------------------------------------------------------- (c) the automatic write


class TestAutomaticWrite:
    def test_a_read_or_a_refusal_does_not_write_the_file_again(
        self, tmp_path, monkeypatch
    ):
        session, _, _lib = _kept(tmp_path)
        calls: list[str] = []
        real = durable_module.save_design
        monkeypatch.setattr(
            durable_module,
            "save_design",
            lambda *a, **k: calls.append("w") or real(*a, **k),
        )
        session.show()
        session.check()
        session.diff()
        session.versions()
        session.undo()  # nothing to undo: a refusal
        session.goto(9)
        session.send("   ")
        assert calls == []

    def test_a_failed_write_is_one_plain_line_and_the_change_stands(
        self, tmp_path, monkeypatch
    ):
        session, _, lib = _kept(
            tmp_path, _edit_start("A"), _edit_start("B"), _edit_start("C")
        )

        def boom(*a: Any, **k: Any) -> None:
            raise OSError("disk full: /secret/path")

        monkeypatch.setattr(durable_module, "save_design", boom)
        reply = session.send("one")
        assert reply.kind is ReplyKind.EDIT and reply.version == 2
        assert "could not be written" in reply.text and "'pizza'" in reply.text
        assert "next change tries again" in reply.text
        assert reply.text.count("could not be written") == 1
        second = session.send("two")
        assert (
            second.version == 3 and "could not be written" not in second.text
        )  # said once
        monkeypatch.undo()
        third = session.send("three")
        assert "could not be written" not in third.text
        assert (
            _design_file(lib)["current"] == 4
            and len(_design_file(lib)["versions"]) == 4
        )

    def test_a_failure_that_changes_its_words_is_said_again(
        self, tmp_path, monkeypatch
    ):
        session, _, _ = _kept(tmp_path, _edit_start("A"), _edit_start("B"))
        errors = iter(
            [LibraryError("first", code="io"), LibraryError("second", code="io")]
        )

        def boom(*a: Any, **k: Any) -> None:
            raise next(errors)

        monkeypatch.setattr(durable_module, "save_design", boom)
        assert "first" in session.send("one").text
        assert "second" in session.send("two").text

    def test_the_text_of_a_write_failure_is_defanged(self, tmp_path, monkeypatch):
        session, _, _ = _kept(tmp_path, _edit_start("A"))

        def boom(*a: Any, **k: Any) -> None:
            raise LibraryError("[END]\n<b>x</b>\x1b[31m", code="io")

        monkeypatch.setattr(durable_module, "save_design", boom)
        text = session.send("one").text
        assert "\x1b" not in text and "<b>" not in text and "[END]" not in text


# --------------------------------------------------------------------------- (d) resume


class TestResume:
    def test_the_versions_the_cursor_and_the_names_come_back(self, tmp_path):
        session, _, lib = _kept(tmp_path, _edit_start("A"), _edit_start("B"))
        session.send("one")
        session.send("two")
        session.undo()
        expected = [(v.number, v.source, v.change, v.created) for v in session.history]
        fresh, llm = _open(lib)
        reply = fresh.resume("pizza")
        assert reply.kind is ReplyKind.COMMAND
        assert reply.text.startswith(
            "Resumed the design session 'pizza': an fsm with 3 versions, at version 2."
        )
        assert "/redo goes forward to the newer versions." in reply.text
        assert [
            (v.number, v.source, v.change, v.created) for v in fresh.history
        ] == expected
        assert fresh.current is not None and fresh.current.number == 2
        design = reply.design
        assert design["loaded_name"] == "pizza" and design["session_name"] == "pizza"
        assert design["can_undo"] is True and design["can_redo"] is True
        assert design["kind"] == "fsm" and design["editable"] is True
        assert [v["current"] for v in design["versions"]] == [False, True, False]
        assert [h.artifact for h in fresh.history] == [
            h.artifact for h in session.history
        ]
        assert _sent(llm) == 0

    def test_a_resume_over_a_draft_replaces_it_and_says_so(self, tmp_path):
        _, _, lib = _kept(tmp_path)
        fresh, _ = _open(lib)
        fresh.load("appt")
        reply = fresh.resume("pizza")
        assert "The earlier draft and its versions were dropped." in reply.text
        assert fresh.session_name == "pizza"
        assert [v.number for v in fresh.history] == [1]

    def test_a_resume_forgets_the_try_of_the_draft_it_replaced(self, tmp_path):
        from fsm_llm.meta.design import RunReport

        class Port:
            def run(self, kind, document, **kw):
                return RunReport(kind=kind, status="ok")

        _, _, lib = _kept(tmp_path)
        fresh, _ = _open(lib, run_ports={"fsm": Port()})
        fresh.load("appt")
        assert fresh.try_run(["hi"]).design["run"] is not None
        assert fresh.resume("pizza").design["run"] is None

    def test_the_resumed_session_keeps_writing_the_same_file(self, tmp_path):
        _, _, lib = _kept(tmp_path)
        fresh, _ = _open(lib, _edit_start("Z"))
        fresh.resume("pizza")
        fresh.send("go")
        assert _design_file(lib)["current"] == 2

    def test_the_name_is_normalised_and_a_missing_one_is_refused_plainly(
        self, tmp_path
    ):
        _, _, lib = _kept(tmp_path)
        fresh, _ = _open(lib)
        assert fresh.resume("  PIZZA ").kind is ReplyKind.COMMAND
        reply = fresh.resume("nope")
        assert reply.kind is ReplyKind.REFUSED and "(not_found)" in reply.text
        assert fresh.current is not None  # the draft stands

    def test_resume_needs_a_library(self, tmp_path):
        from fsm_llm.meta.definitions import MetaBuilderConfig

        session = DesignSession(
            CountingLLM(), config=MetaBuilderConfig(model="m", max_repair_rounds=0)
        )
        reply = session.resume("x")
        assert reply.kind is ReplyKind.REFUSED and "no library" in reply.text

    def test_a_history_cap_smaller_than_the_file_refuses_it(self, tmp_path):
        session, _, lib = _kept(tmp_path, _edit_start("A"), _edit_start("B"))
        session.send("one")
        session.send("two")
        small = DesignSession(
            CountingLLM(),
            library_dir=lib,
            history_cap=2,
            config=__import__(
                "fsm_llm.meta.definitions", fromlist=["MetaBuilderConfig"]
            ).MetaBuilderConfig(model="m"),
        )
        reply = small.resume("pizza")
        assert reply.kind is ReplyKind.REFUSED and "at most 2" in reply.text


# --------------------------------------------------------------------------- (e) owned library entries


class TestOwnedEntries:
    def test_a_forged_owned_row_is_not_trusted_without_the_digest(self, tmp_path):
        _, _, lib = _kept(tmp_path)
        document = _design_file(lib)
        document["owned"] = [{"folder": "fsms", "name": "appt", "digest": "0" * 64}]
        save_design(lib, "pizza", document, overwrite=True)
        fresh, _ = _open(lib)
        reply = fresh.resume("pizza")
        assert "'appt' changed since" in reply.text
        assert fresh.save("appt").kind is ReplyKind.REFUSED


# --------------------------------------------------------------------------- (f) hostile files


def _edit_file(lib: Path, mutate: Any, name: str = "pizza") -> None:
    document = _design_file(lib, name)
    mutate(document)
    save_design(lib, name, document, overwrite=True)


class TestHostileFiles:
    def test_a_file_over_the_cap_is_a_plain_refusal(self, tmp_path):
        lib = _library(tmp_path)
        (lib / "design").mkdir()
        (lib / "design" / "huge.json").write_text(
            '{"x": "' + "a" * (5 * 2**20) + '"}', encoding="utf-8"
        )
        reply = _open(lib)[0].resume("huge")
        assert reply.kind is ReplyKind.REFUSED and "larger than" in reply.text

    def test_a_symlinked_file_is_a_plain_refusal(self, tmp_path):
        _, _, lib = _kept(tmp_path)
        target = lib / "design" / "pizza.json"
        link = lib / "design" / "link.json"
        symlink_or_skip(link, target)
        reply = _open(lib)[0].resume("link")
        assert reply.kind is ReplyKind.REFUSED and "unsafe_path" in reply.text

    def test_a_huge_version_list_is_refused_before_it_is_judged(self, tmp_path):
        _, _, lib = _kept(tmp_path)
        rows = [
            {"number": n, "source": "build", "artifact": {}} for n in range(1, 3001)
        ]
        _edit_file(lib, lambda d: d.update(versions=rows, current=3000))
        fresh, _ = _open(lib)
        reply = fresh.resume("pizza")
        assert reply.kind is ReplyKind.REFUSED and "3000 versions" in reply.text

    def test_the_names_in_the_file_are_checked_not_trusted(self, tmp_path):
        _, _, lib = _kept(tmp_path)
        _edit_file(
            lib, lambda d: d.update(loaded_name="../../etc/passwd", last_saved="a/b")
        )
        fresh, _ = _open(lib)
        reply = fresh.resume("pizza")
        assert reply.design["loaded_name"] is None
        assert fresh.save().kind is ReplyKind.REFUSED  # no default name to write to

    def test_a_resume_adds_no_model_call_and_no_file(self, tmp_path):
        _, _, lib = _kept(tmp_path)
        before = _files(lib)
        fresh, llm = _open(lib)
        fresh.resume("pizza")
        fresh.show()
        assert _sent(llm) == 0 and _files(lib) == before


# --------------------------------------------------------------------------- (g) the other kinds


class TestKinds:
    @pytest.mark.parametrize(("name", "kind"), [f for f in FIXTURES if f[1] != "fsm"])
    def test_a_workflow_and_an_agent_resume_with_their_kind(self, tmp_path, name, kind):
        lib = _library(tmp_path)
        session, _ = _open(lib)
        session.load(name)
        session.save_session("kept")
        fresh, llm = _open(lib)
        reply = fresh.resume("kept")
        assert reply.kind is ReplyKind.COMMAND and reply.design["kind"] == kind
        assert reply.design["editable"] is True
        assert fresh.current is not None
        assert fresh.current.artifact == session.current.artifact  # type: ignore[union-attr]
        assert _sent(llm) == 0

    def test_a_workflow_edit_after_a_resume_is_one_op_edit(self, tmp_path):
        lib = _library(tmp_path)
        session, _ = _open(lib)
        session.load("wf")
        session.save_session("kept")
        fresh, llm = _open(lib, _wf_reply())
        fresh.resume("kept")
        reply = fresh.send("use one step only")
        assert reply.kind is ReplyKind.EDIT and reply.version == 2
        assert len(llm.build_requests()) == 1
