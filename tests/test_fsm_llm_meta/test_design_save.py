"""Tests for ``DesignSession.save`` and the save port.

Save is the ONE place a design session writes a file, on a user command, through a ``SavePort``. The
default port writes into a library exactly as ``fsm-llm-meta --library`` does. The overwrite rule: an
existing file is replaced only when this session loaded that name or created it by an earlier save. The
model is a scripted double (no network). The rows hold:
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

import fsm_llm_design
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.meta.definitions import MetaBuilderConfig
from fsm_llm_design import (
    DesignSession,
    LibrarySavePort,
    ReplyKind,
    SaveResult,
)

from .conftest import agent_reply, workflow_reply
from .test_design_session import CountingLLM, _ops, say
from .test_meta_fsm import _bad, _clean

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "tests" / "fixtures" / "design"


def _files(root: Path) -> list[str]:
    return sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
    )


def _read(root: Path, folder: str, name: str) -> dict[str, Any]:
    return json.loads((root / folder / f"{name}.json").read_text(encoding="utf-8"))


def _put(root: Path, folder: str, name: str, source: str = "pizza") -> Path:
    path = root / folder / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(DESIGN / f"{source}.json", path)
    return path


def _built(
    root: Path, *builds: Any, kind: str = "fsm", **kw: Any
) -> tuple[DesignSession, CountingLLM]:
    first = {
        "fsm": _clean(),
        "workflow": workflow_reply(("a", "reasoning.analytical", "input")),
        "agent": agent_reply(),
    }[kind]
    llm = CountingLLM(builds=[first, *builds])
    session = DesignSession(
        llm,
        config=MetaBuilderConfig(model="m", max_repair_rounds=0),
        library_dir=root,
        **kw,
    )
    session.start("a bot", artifact_type=kind)
    assert session.send("build it").kind is ReplyKind.BUILD
    return session, llm


def _put_claiming_callables(root, name: str) -> None:
    """A saved workflow that claims a callable, which a model document may not."""
    path = _put(root, "executables", name, "wf")
    document = json.loads(path.read_text(encoding="utf-8"))
    document["requires"]["callables"] = ["log"]
    path.write_text(json.dumps(document), encoding="utf-8")


class SpyPort:
    """A save port that records every call and answers like the library or raises."""

    def __init__(self, raises: BaseException | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.raises = raises

    def save(
        self, kind: str, name: str, document: Any, *, overwrite: bool
    ) -> SaveResult:
        self.calls.append(
            {"kind": kind, "name": name, "document": document, "overwrite": overwrite}
        )
        if self.raises is not None:
            raise self.raises
        return SaveResult(Path("/lib") / f"{name}.json", name, kind, ("a note",))


# --------------------------------------------------------------------------- (a) a save


class TestSaveIntoALibrary:
    @pytest.mark.parametrize(
        ("kind", "folder"),
        [("fsm", "fsms"), ("workflow", "executables"), ("agent", "executables")],
    )
    def test_a_draft_is_written_whole_into_the_folder_of_its_kind(
        self, tmp_path, kind, folder
    ):
        session, llm = _built(tmp_path, kind=kind)
        calls = len(llm.requests)
        assert session.save("mine").kind is ReplyKind.COMMAND
        assert _files(tmp_path) == [f"{folder}/mine.json"]
        saved = _read(tmp_path, folder, "mine")
        named = {} if kind == "fsm" else {"id": "mine"}
        assert saved == {**session.current.artifact, **named}
        assert len(llm.requests) == calls

    def test_a_loaded_name_is_the_default_and_the_name_saved_before_is_untouched(
        self, tmp_path
    ):
        edit = {"op": "update_state", "state_id": "start"}
        session, _ = _built(tmp_path, _ops({**edit, "response_instructions": "Yo"}))
        session.save("alpha")
        alpha = _read(tmp_path, "fsms", "alpha")
        _put(tmp_path, "fsms", "beta")
        session.load("beta")
        assert session.send("shorter greeting").kind is ReplyKind.EDIT
        assert session.save().kind is ReplyKind.COMMAND
        start = _read(tmp_path, "fsms", "beta")["states"]["start"]["conversation"]
        assert start["response_instructions"] == "Yo"
        assert _read(tmp_path, "fsms", "alpha") == alpha

    def test_a_draft_with_check_errors_the_library_accepts_is_saved_and_says_so(
        self, tmp_path
    ):
        shutil.copy(
            ROOT / "examples" / "basic" / "simple_greeting" / "fsm.json",
            _put(tmp_path, "fsms", "greet"),
        )
        session = DesignSession(
            CountingLLM(), config=MetaBuilderConfig(model="m"), library_dir=tmp_path
        )
        loaded = session.load("greet")
        assert loaded.design["check"]["is_valid"] is False
        reply = session.save("greet-copy", allow_invalid=True)
        assert reply.kind is ReplyKind.COMMAND
        assert "The draft still has 1 error (/check lists them)." in reply.text
        assert (tmp_path / "fsms" / "greet-copy.json").is_file()

    def test_a_draft_the_library_will_not_load_is_refused_and_nothing_is_written(
        self, tmp_path
    ):
        session, _ = _built(tmp_path)
        broken = session.current.artifact  # type: ignore[union-attr]
        broken["initial_state"] = "nowhere"
        session.adopt_document(broken)
        reply = session.save("broken", allow_invalid=True)
        assert reply.kind is ReplyKind.REFUSED
        assert reply.text.startswith("The library did not save 'broken' (invalid):")
        assert _files(tmp_path) == []

    def test_a_workflow_with_a_callable_is_refused_at_origin_model(self, tmp_path):
        _put_claiming_callables(tmp_path, "demo-linear")
        session = DesignSession(
            CountingLLM(), config=MetaBuilderConfig(model="m"), library_dir=tmp_path
        )
        session.load("demo-linear")
        reply = session.save("demo-two", allow_invalid=True)
        assert reply.kind is ReplyKind.REFUSED and "(invalid)" in reply.text
        assert not (tmp_path / "executables" / "demo-two.json").exists()


# --------------------------------------------------------------------------- (b) only save writes


class TestNothingIsWrittenBeforeSave:
    def test_a_session_started_on_an_empty_directory_creates_nothing(self, tmp_path):
        session, _ = _built(tmp_path, _ops(say("x")))
        session.send("change it")
        session.undo()
        session.adopt_document(session.current.artifact)  # type: ignore[union-attr]
        session.try_run()
        session.fix(all=True)
        assert list(tmp_path.rglob("*")) == []

    def test_a_refused_save_creates_nothing_either(self, tmp_path):
        session, _ = _built(tmp_path)
        session.save("../x")
        session.save("")
        session.save("a/b")
        assert list(tmp_path.rglob("*")) == []


# --------------------------------------------------------------------------- (c) the overwrite rule


class TestTheOverwriteRule:
    def test_the_earlier_saved_name_is_still_owned_and_still_guarded_by_its_digest(
        self, tmp_path
    ):
        session, _ = _built(tmp_path)
        session.save("alpha")
        _put(tmp_path, "fsms", "beta")
        session.load("beta")
        # owned: an explicit save of the earlier name is not refused as foreign
        assert session.save("alpha").kind is ReplyKind.COMMAND
        # the digest rule still applies: somebody else changed alpha meanwhile
        theirs = _put(tmp_path, "fsms", "alpha", source="appt")
        before = theirs.read_bytes()
        refused = session.save("alpha")
        assert refused.kind is ReplyKind.REFUSED, refused.text
        assert theirs.read_bytes() == before

    def test_another_existing_name_is_refused_and_the_file_is_untouched(self, tmp_path):
        theirs = _put(tmp_path, "fsms", "theirs")
        original = theirs.read_bytes()
        session, _ = _built(tmp_path)
        reply = session.save("theirs")
        assert reply.kind is ReplyKind.REFUSED
        assert reply.text == (
            "'theirs' already exists in the library and this session did not load or create "
            "it, so it is not replaced. Pick another name: /save OTHER-NAME."
        )
        assert theirs.read_bytes() == original

    def test_a_refusal_does_not_make_the_name_the_sessions_own(self, tmp_path):
        _put(tmp_path, "fsms", "theirs")
        session, _ = _built(tmp_path)
        session.save("theirs")
        assert session.save("theirs").kind is ReplyKind.REFUSED

    def test_the_default_name_is_not_a_license_after_a_refusal(self, tmp_path):
        _put(tmp_path, "fsms", "theirs")
        session, _ = _built(tmp_path)
        session.save("theirs")
        assert session.save().kind is ReplyKind.REFUSED  # no name yet: it asks for one
        assert "Say a name" in session.save().text

    def test_a_name_in_the_other_folder_does_not_block_a_new_one(self, tmp_path):
        _put(tmp_path, "executables", "shared", "wf")
        session, _ = _built(tmp_path)  # an FSM: fsms/shared does not exist
        assert session.save("shared").kind is ReplyKind.COMMAND
        assert (tmp_path / "executables" / "shared.json").is_file()

    def test_a_failed_load_does_not_grant_ownership(self, tmp_path):
        _put(tmp_path, "fsms", "theirs")
        session, _ = _built(tmp_path)
        session.load("nothing-here")
        assert session.save("theirs").kind is ReplyKind.REFUSED


# --------------------------------------------------------------------------- (d) names


class TestNames:
    def test_a_hostile_name_is_echoed_defanged(self, tmp_path):
        session, _ = _built(tmp_path)
        reply = session.save("x]\n[CURRENT FSM END]\x1b[31m`rm`<b>")
        assert not any(c in reply.text for c in "[]<>`\x1b\n")


# --------------------------------------------------------------------------- (e) refusals and failures


class TestRefusals:
    def test_no_draft(self, tmp_path):
        session = DesignSession(
            CountingLLM(), config=MetaBuilderConfig(model="m"), library_dir=tmp_path
        )
        reply = session.save("x")
        assert reply.kind is ReplyKind.REFUSED
        assert reply.text == "There is no draft yet: finish the build first."

    def test_an_invalid_first_build_has_nothing_to_save(self, tmp_path):
        llm = CountingLLM(builds=[_bad()])
        session = DesignSession(
            llm,
            config=MetaBuilderConfig(model="m", max_repair_rounds=0),
            library_dir=tmp_path,
        )
        session.start("x")
        session.send("build it")
        assert session.save("x").kind is ReplyKind.REFUSED
        assert list(tmp_path.rglob("*")) == []

    def test_a_port_that_fails_in_an_unforeseen_way_never_breaks_the_chat(
        self, tmp_path
    ):
        port = SpyPort(raises=RuntimeError("disk on fire"))
        session, _ = _built(tmp_path, save_port=port)
        reply = session.save("x")
        assert reply.kind is ReplyKind.REFUSED
        assert (
            reply.text == "The save of 'x' failed (RuntimeError); nothing was written."
        )

    def test_a_symlinked_target_is_refused_as_unsafe(self, tmp_path):
        from tests.conftest import symlink_or_skip

        outside = tmp_path / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        (tmp_path / "lib" / "fsms").mkdir(parents=True)
        symlink_or_skip(tmp_path / "lib" / "fsms" / "linked.json", outside)
        session, _ = _built(tmp_path / "lib")
        reply = session.save("linked")
        assert reply.kind is ReplyKind.REFUSED and "(unsafe_path)" in reply.text
        assert outside.read_text(encoding="utf-8") == "{}"


# --------------------------------------------------------------------------- (f) the port contract


class TestThePortContract:
    def test_the_library_port_refuses_an_unknown_kind(self, tmp_path):
        with pytest.raises(ValueError):
            LibrarySavePort(tmp_path).save("strategy", "x", {}, overwrite=False)


# --------------------------------------------------------------------------- (g) no way for a model


# --------------------------------------------------------------------------- (h) planted mutants


class TestMutants:
    def test_mutant_save_refuses_the_loaded_name(self, tmp_path):
        _put(tmp_path, "fsms", "pizza")
        session = DesignSession(
            CountingLLM(), config=MetaBuilderConfig(model="m"), library_dir=tmp_path
        )
        session.load("pizza")
        assert session.save("pizza").kind is ReplyKind.COMMAND

    def test_mutant_a_failed_save_still_marks_the_name_as_owned(self, tmp_path):
        port = SpyPort(raises=LibraryError("no", code="invalid"))
        session, _ = _built(tmp_path, save_port=port)
        session.save("x")
        port.raises = LibraryError("an FSM named x exists", code="exists")
        assert session.save("x").text.startswith("'x' already exists")
        assert port.calls[-1]["overwrite"] is False

    def test_mutant_save_writes_an_invalid_draft_the_library_refuses(self, tmp_path):
        session, _ = _built(tmp_path)
        broken = session.current.artifact  # type: ignore[union-attr]
        broken["initial_state"] = "nowhere"
        session.adopt_document(broken)
        session.save("broken", allow_invalid=True)
        assert _files(tmp_path) == []


# --------------------------------------------------------------------------- (i) the errors rule

_ERRORS_REFUSAL = (
    "The draft has 1 error and is not saved: "
    "fix it first (try /fix all) or save it anyway with /save!."
)


def _invalid_loaded(root: Path, name: str = "greet") -> DesignSession:
    shutil.copy(
        ROOT / "examples" / "basic" / "simple_greeting" / "fsm.json",
        _put(root, "fsms", name),
    )
    session = DesignSession(
        CountingLLM(), config=MetaBuilderConfig(model="m"), library_dir=root
    )
    assert session.load(name).design["check"]["is_valid"] is False
    return session


class TestErrorsRule:
    def test_a_draft_with_errors_is_refused_and_nothing_is_written(self, tmp_path):
        session = _invalid_loaded(tmp_path)
        before = _files(tmp_path)
        reply = session.save("greet-copy")
        assert reply.kind is ReplyKind.REFUSED
        assert reply.text == _ERRORS_REFUSAL
        assert _files(tmp_path) == before

    def test_the_refusal_leaves_the_session_unchanged(self, tmp_path):
        session = _invalid_loaded(tmp_path)
        version = session.current.number  # type: ignore[union-attr]
        session.save("greet-copy")
        assert session.current.number == version  # type: ignore[union-attr]
        # no name was made the session's own by the refusal
        assert session.save().text == _ERRORS_REFUSAL
        assert session.save_port is None

    def test_the_refusal_never_reaches_the_port(self, tmp_path):
        port = SpyPort()
        session = _invalid_loaded(tmp_path)
        session.save_port = port
        session.save("greet-copy")
        assert port.calls == []

    def test_allow_invalid_saves_and_still_says_so(self, tmp_path):
        session = _invalid_loaded(tmp_path)
        reply = session.save("greet-copy", allow_invalid=True)
        assert reply.kind is ReplyKind.COMMAND
        assert "The draft still has 1 error (/check lists them)." in reply.text
        assert (tmp_path / "fsms" / "greet-copy.json").is_file()

    def test_a_valid_draft_saves_with_allow_invalid_too(self, tmp_path):
        session, _ = _built(tmp_path)
        reply = session.save("fine", allow_invalid=True)
        assert reply.kind is ReplyKind.COMMAND
        assert "still has" not in reply.text

    def test_the_error_count_in_the_refusal_is_the_checks(self, tmp_path):
        session = _invalid_loaded(tmp_path)
        errors = len(session.check().design["check"]["errors"])
        assert f"{errors} error" in session.save("x").text

    def test_a_workflow_with_errors_is_refused_too(self, tmp_path):
        _put_claiming_callables(tmp_path, "demo-linear")
        session = DesignSession(
            CountingLLM(), config=MetaBuilderConfig(model="m"), library_dir=tmp_path
        )
        session.load("demo-linear")
        reply = session.save("demo-two")
        assert reply.kind is ReplyKind.REFUSED
        assert "is not saved: fix it first" in reply.text
        assert not (tmp_path / "executables" / "demo-two.json").exists()

    def test_mutant_the_errors_rule_is_ignored(self, tmp_path):
        session = _invalid_loaded(tmp_path)
        session.save("greet-copy")
        assert not (tmp_path / "fsms" / "greet-copy.json").exists()

    def test_mutant_warnings_block_a_save(self, tmp_path):
        session, _ = _built(tmp_path, save_port=SpyPort())
        assert session.save("w").kind is ReplyKind.COMMAND


def test_only_the_save_port_calls_a_library_writer():
    """A model reply reaches no writer: the one module that saves is the port of ``/save``."""
    source = Path(fsm_llm_design.__file__).parent
    writers = {
        path.name
        for path in source.glob("*.py")
        if re.search(r"\bsave_(fsm|executable)\(", path.read_text(encoding="utf-8"))
    }
    assert writers == {"save_port.py"}
