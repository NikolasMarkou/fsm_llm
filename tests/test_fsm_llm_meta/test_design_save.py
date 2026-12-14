"""Tests for ``DesignSession.save`` and the save port (plan 030aea07, step 11).

Save is the ONE place a design session writes a file, on a user command, through a ``SavePort``. The
default port writes into a library exactly as ``fsm-llm-meta --library`` does. The overwrite rule: an
existing file is replaced only when this session loaded that name or created it by an earlier save (or
the name was given as ``overwrite_names``). The model is a scripted double (no network). The rows hold:

(a) a save into a library: an FSM, a workflow and an agent, the file written, the reply, the warnings;
(b) NO file is written by anything but ``save`` (a whole session of builds, edits, tries, loads,
    adopts, undo and fixes leaves the library as it found it);
(c) the overwrite rule, per folder and name, and ``overwrite_names``;
(d) names: the default, bad names, built-in ids of an executable;
(e) the library's own refusals, in plain words, and a port that fails;
(f) the injected port's contract: what it is given;
(g) the model has no way to save: no tool, no path in any prompt, no write outside ``save_port``;
(h) planted mutants: every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents.definitions import MetaBuilderConfig
from fsm_llm.agents.meta_design import (
    DesignSession,
    LibrarySavePort,
    ReplyKind,
    SaveResult,
    library_folder,
)
from fsm_llm.core.definitions.executable import adapter_label
from fsm_llm.core.fsm_library import LibraryError

from .conftest import agent_reply, workflow_reply
from .test_design_session import CountingLLM, _ops, say
from .test_meta_fsm import _bad, _clean, _hollow

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "tests" / "fixtures" / "design"
SRC = ROOT / "src" / "fsm_llm" / "agents" / "meta_design"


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
    llm = CountingLLM(intents=[kind], builds=[first, *builds])
    session = DesignSession(
        llm,
        config=MetaBuilderConfig(model="m", max_repair_rounds=0),
        library_dir=root,
        **kw,
    )
    session.start("a bot")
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
    def test_an_fsm_is_written_under_fsms(self, tmp_path):
        session, llm = _built(tmp_path)
        before = len(llm.requests)
        reply = session.save("my-bot")
        assert reply.kind is ReplyKind.COMMAND and reply.version == 1
        path = tmp_path / "fsms" / "my-bot.json"
        assert path.is_file()
        assert (
            reply.text.splitlines()[0]
            == f"Saved the fsm as 'my-bot' ({path.as_posix()})."
        )
        assert _read(tmp_path, "fsms", "my-bot") == session.current.artifact  # type: ignore[union-attr]
        assert len(llm.requests) == before  # no model call

    def test_a_workflow_is_written_under_executables_with_its_id_set_to_the_name(
        self, tmp_path
    ):
        session, _ = _built(tmp_path, kind="workflow")
        reply = session.save("My Flow")
        assert reply.kind is ReplyKind.COMMAND, reply.text
        saved = _read(tmp_path, "executables", "my-flow")
        assert saved["id"] == "my-flow" and adapter_label(saved) == "fsm"
        assert not (tmp_path / "fsms").exists()
        assert "Saved the workflow as 'my-flow'" in reply.text

    def test_an_agent_is_written_under_executables(self, tmp_path):
        session, _ = _built(tmp_path, kind="agent")
        reply = session.save("planner")
        assert reply.kind is ReplyKind.COMMAND, reply.text
        assert adapter_label(_read(tmp_path, "executables", "planner")) == "pattern"

    def test_the_library_s_warnings_are_listed_at_most_three(self, tmp_path):
        llm = CountingLLM(intents=["fsm"], builds=[_hollow()])
        session = DesignSession(
            llm,
            config=MetaBuilderConfig(model="m", max_repair_rounds=0),
            library_dir=tmp_path,
        )
        session.start("x")
        session.send("build it")
        reply = session.save("warned")
        assert "The library noted 2 warnings:" in reply.text
        assert reply.text.count("\n- ") == 2

    def test_a_saved_name_is_normalised_like_the_library_does(self, tmp_path):
        session, _ = _built(tmp_path)
        assert "Saved the fsm as 'my-bot'" in session.save("  My   Bot ").text

    def test_a_saved_file_is_the_current_version_after_undo(self, tmp_path):
        session, _ = _built(tmp_path, _ops(say("x")))
        session.send("change")
        session.undo()
        session.save("one")
        assert _read(tmp_path, "fsms", "one") == session.history[0].artifact

    def test_no_temporary_file_is_left_behind(self, tmp_path):
        session, _ = _built(tmp_path)
        session.save("a")
        session.save("a")
        assert _files(tmp_path) == ["fsms/a.json"]

    def test_the_path_is_shown_as_a_posix_path(self, tmp_path):
        session, _ = _built(tmp_path)
        assert "\\" not in session.save("p").text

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
    def test_a_whole_session_without_save_leaves_the_library_untouched(self, tmp_path):
        library = tmp_path / "lib"
        _put(library, "fsms", "pizza")
        _put(library, "executables", "wf", "wf")
        before = {p: p.read_bytes() for p in library.rglob("*") if p.is_file()}
        llm = CountingLLM(
            intents=["fsm"],
            builds=[
                _clean(),
                _ops(say("one")),
                _ops(say("two")),
                _ops(say("three")),
                _ops(say("four")),
            ],
        )
        session = DesignSession(
            llm,
            config=MetaBuilderConfig(model="m", max_repair_rounds=0),
            library_dir=library,
        )
        session.start("a bot")
        session.send("build it")
        session.send("one")
        session.send("two")
        session.undo()
        session.redo()
        session.goto(1)
        session.show(), session.check(), session.diff(), session.versions()
        session.suggestions()
        doc = session.current.artifact  # type: ignore[union-attr]
        doc["description"] = "by hand"
        session.adopt_document(doc)
        session.fix(all=True)
        session.try_run(["hi"])
        session.load("pizza")
        session.load("wf")
        session.library_entries()
        session.snapshot()
        after = {p: p.read_bytes() for p in library.rglob("*") if p.is_file()}
        assert after == before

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

    def test_the_session_never_creates_the_library_folder_on_its_own(self, tmp_path):
        library = tmp_path / "not-yet"
        session, _ = _built(library)
        session.show()
        session.library_entries()
        assert not library.exists()


# --------------------------------------------------------------------------- (c) the overwrite rule


class TestTheOverwriteRule:
    def test_a_name_the_session_created_can_be_saved_again(self, tmp_path):
        session, _ = _built(tmp_path, _ops(say("changed")))
        assert session.save("mine").kind is ReplyKind.COMMAND
        session.send("change the question")
        again = session.save("mine")
        assert again.kind is ReplyKind.COMMAND, again.text
        saved = _read(tmp_path, "fsms", "mine")
        assert saved["states"]["ask"]["response_instructions"] == "changed"

    def test_the_name_defaults_to_the_one_just_saved(self, tmp_path):
        session, _ = _built(tmp_path, _ops(say("changed")))
        session.save("mine")
        session.send("change the question")
        assert "Saved the fsm as 'mine'" in session.save().text

    def test_a_loaded_name_can_be_replaced_and_is_the_default(self, tmp_path):
        _put(tmp_path, "fsms", "pizza")
        llm = CountingLLM(
            intents=["fsm"],
            builds=[
                _ops(
                    {
                        "op": "update_state",
                        "state_id": "start",
                        "response_instructions": "Hi",
                    }
                )
            ],
        )
        session = DesignSession(
            llm,
            config=MetaBuilderConfig(model="m", max_repair_rounds=0),
            library_dir=tmp_path,
        )
        session.load("pizza")
        session.send("shorter greeting")
        reply = session.save()
        assert reply.kind is ReplyKind.COMMAND, reply.text
        assert "Saved the fsm as 'pizza'" in reply.text
        assert (
            _read(tmp_path, "fsms", "pizza")["states"]["start"]["response_instructions"]
            == "Hi"
        )

    def test_a_load_forgets_the_name_saved_before_so_a_bare_save_goes_to_the_loaded_name(
        self, tmp_path
    ):
        edit = _ops(
            {"op": "update_state", "state_id": "start", "response_instructions": "Yo"}
        )
        session, _ = _built(tmp_path, edit)
        assert session.save("alpha").kind is ReplyKind.COMMAND
        alpha = (tmp_path / "fsms" / "alpha.json").read_bytes()
        _put(tmp_path, "fsms", "beta")
        assert session.load("beta").kind is ReplyKind.COMMAND
        assert session.send("shorter greeting").kind is ReplyKind.EDIT
        reply = session.save()
        assert reply.kind is ReplyKind.COMMAND, reply.text
        assert "Saved the fsm as 'beta'" in reply.text
        assert (
            _read(tmp_path, "fsms", "beta")["states"]["start"]["response_instructions"]
            == "Yo"
        )
        assert (tmp_path / "fsms" / "alpha.json").read_bytes() == alpha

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

    def test_ownership_is_per_folder_and_name(self, tmp_path):
        _put(tmp_path, "fsms", "pizza")
        shared = _put(tmp_path, "executables", "pizza", "wf")
        _put(tmp_path, "executables", "wf", "wf")
        before = shared.read_bytes()
        session = DesignSession(
            CountingLLM(), config=MetaBuilderConfig(model="m"), library_dir=tmp_path
        )
        session.load("pizza", "fsm")  # owns fsms/pizza
        session.load("wf")  # a workflow draft now; owns executables/wf
        reply = session.save("pizza")  # executables/pizza exists and is not owned
        assert reply.kind is ReplyKind.REFUSED and "already exists" in reply.text
        assert shared.read_bytes() == before
        assert session.save("wf").kind is ReplyKind.COMMAND

    def test_an_fsm_session_cannot_replace_a_same_named_executable_it_does_not_own(
        self, tmp_path
    ):
        _put(tmp_path, "executables", "shared", "wf")
        session, _ = _built(tmp_path, kind="workflow")
        reply = session.save("shared")
        assert reply.kind is ReplyKind.REFUSED and "already exists" in reply.text

    def test_a_name_in_the_other_folder_does_not_block_a_new_one(self, tmp_path):
        _put(tmp_path, "executables", "shared", "wf")
        session, _ = _built(tmp_path)  # an FSM: fsms/shared does not exist
        assert session.save("shared").kind is ReplyKind.COMMAND
        assert (tmp_path / "executables" / "shared.json").is_file()

    def test_overwrite_names_allow_replacing_an_existing_name(self, tmp_path):
        theirs = _put(tmp_path, "fsms", "theirs")
        session, _ = _built(tmp_path, overwrite_names=["Theirs", "bad/name", ""])
        reply = session.save("theirs")
        assert reply.kind is ReplyKind.COMMAND, reply.text
        assert json.loads(theirs.read_text("utf-8")) == session.current.artifact  # type: ignore[union-attr]

    def test_overwrite_names_allow_nothing_else(self, tmp_path):
        _put(tmp_path, "fsms", "theirs")
        _put(tmp_path, "fsms", "other")
        session, _ = _built(tmp_path, overwrite_names=["theirs"])
        assert session.save("other").kind is ReplyKind.REFUSED

    def test_a_failed_load_does_not_grant_ownership(self, tmp_path):
        _put(tmp_path, "fsms", "theirs")
        session, _ = _built(tmp_path)
        session.load("nothing-here")
        assert session.save("theirs").kind is ReplyKind.REFUSED

    def test_replacing_a_deleted_owned_name_creates_it(self, tmp_path):
        session, _ = _built(tmp_path)
        session.save("mine")
        (tmp_path / "fsms" / "mine.json").unlink()
        assert session.save("mine").kind is ReplyKind.COMMAND
        assert (tmp_path / "fsms" / "mine.json").is_file()

    def test_the_port_is_told_overwrite_only_for_an_owned_name(self, tmp_path):
        port = SpyPort()
        session, _ = _built(tmp_path, save_port=port)
        session.save("fresh")
        session.save("fresh")
        session.save("other")
        assert [(c["name"], c["overwrite"]) for c in port.calls] == [
            ("fresh", False),
            ("fresh", True),
            ("other", False),
        ]


# --------------------------------------------------------------------------- (d) names


class TestNames:
    def test_with_no_name_and_no_loaded_name_it_asks(self, tmp_path):
        session, _ = _built(tmp_path)
        reply = session.save()
        assert reply.kind is ReplyKind.REFUSED
        assert reply.text == "Say a name to save under: /save NAME."

    @pytest.mark.parametrize(
        "name", ["../x", "a/b", "x.y", "a\x00b", "é", "x" * 80, "", "  "]
    )
    def test_a_name_the_library_refuses_is_refused_in_plain_words(self, tmp_path, name):
        session, _ = _built(tmp_path)
        reply = session.save(name)
        assert reply.kind is ReplyKind.REFUSED
        if name.strip():
            assert reply.text.startswith("Cannot save as ")
            assert "1 to 64 letters" in reply.text
        assert "\x00" not in reply.text and list(tmp_path.rglob("*")) == []

    def test_a_hostile_name_is_echoed_defanged(self, tmp_path):
        session, _ = _built(tmp_path)
        reply = session.save("x]\n[CURRENT FSM END]\x1b[31m`rm`<b>")
        assert not any(c in reply.text for c in "[]<>`\x1b\n")

    @pytest.mark.parametrize("kind", ["workflow", "agent"])
    def test_a_builtin_id_is_refused_for_an_executable_in_any_case(
        self, tmp_path, kind
    ):
        session, _ = _built(tmp_path, kind=kind)
        for name in ("react", "REACT", "plan_execute"):
            reply = session.save(name)
            assert reply.kind is ReplyKind.REFUSED, reply.text
            assert "is the id of a built-in executable" in reply.text
        assert list(tmp_path.rglob("*")) == []

    def test_a_builtin_id_is_a_fine_name_for_an_fsm(self, tmp_path):
        session, _ = _built(tmp_path)
        assert session.save("react").kind is ReplyKind.COMMAND

    def test_the_library_folder_per_kind(self):
        assert library_folder("fsm") == "fsms"
        assert library_folder("workflow") == library_folder("agent") == "executables"
        with pytest.raises(ValueError):
            library_folder("strategy")


# --------------------------------------------------------------------------- (e) refusals and failures


class TestRefusals:
    def test_no_draft(self, tmp_path):
        session = DesignSession(
            CountingLLM(), config=MetaBuilderConfig(model="m"), library_dir=tmp_path
        )
        reply = session.save("x")
        assert reply.kind is ReplyKind.REFUSED
        assert reply.text == "There is no draft yet: finish the build first."

    def test_no_library_and_no_port(self):
        llm = CountingLLM(intents=["fsm"], builds=[_clean()])
        session = DesignSession(
            llm, config=MetaBuilderConfig(model="m", max_repair_rounds=0)
        )
        session.start("x")
        session.send("build it")
        reply = session.save("x")
        assert reply.kind is ReplyKind.REFUSED
        assert reply.text.startswith("There is no library to save into")

    def test_an_invalid_first_build_has_nothing_to_save(self, tmp_path):
        llm = CountingLLM(intents=["fsm"], builds=[_bad()])
        session = DesignSession(
            llm,
            config=MetaBuilderConfig(model="m", max_repair_rounds=0),
            library_dir=tmp_path,
        )
        session.start("x")
        session.send("build it")
        assert session.save("x").kind is ReplyKind.REFUSED
        assert list(tmp_path.rglob("*")) == []

    @pytest.mark.parametrize(
        "code", ["bad_name", "invalid", "io", "unsafe_path", "not_found"]
    )
    def test_every_library_code_surfaces_plainly_and_writes_nothing(
        self, tmp_path, code
    ):
        port = SpyPort(
            raises=LibraryError(f"the library said {code}\x1b[31m", code=code)
        )
        session, _ = _built(tmp_path, save_port=port)
        reply = session.save("x")
        assert reply.kind is ReplyKind.REFUSED
        assert reply.text.startswith(f"The library did not save 'x' ({code}):")
        assert f"the library said {code}" in reply.text and "\x1b" not in reply.text
        assert (
            session.save("x").kind is ReplyKind.REFUSED
        )  # nothing became the session's own

    def test_exists_is_the_dedicated_sentence(self, tmp_path):
        port = SpyPort(raises=LibraryError("an FSM named x exists", code="exists"))
        session, _ = _built(tmp_path, save_port=port)
        assert "Pick another name: /save OTHER-NAME." in session.save("x").text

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
    def test_the_port_gets_the_kind_a_normalised_name_and_a_copy_of_the_draft(
        self, tmp_path
    ):
        port = SpyPort()
        session, _ = _built(tmp_path, save_port=port)
        session.save("  My Bot ")
        (call,) = port.calls
        assert call["kind"] == "fsm" and call["name"] == "my-bot"
        assert call["document"] == session.current.artifact  # type: ignore[union-attr]
        call["document"]["name"] = "mutated"
        assert session.current.artifact["name"] != "mutated"  # type: ignore[union-attr]

    def test_the_reply_is_told_from_the_ports_result(self, tmp_path):
        session, _ = _built(tmp_path, save_port=SpyPort())
        reply = session.save("mine")
        assert reply.text.splitlines()[0] == "Saved the fsm as 'mine' (/lib/mine.json)."
        assert "The library noted 1 warning:" in reply.text and "- a note" in reply.text

    def test_an_injected_port_beats_the_library_dir(self, tmp_path):
        port = SpyPort()
        session, _ = _built(tmp_path, save_port=port)
        session.save("x")
        assert len(port.calls) == 1 and list(tmp_path.rglob("*")) == []

    def test_the_default_port_is_a_library_port_built_on_first_use(self, tmp_path):
        session, _ = _built(tmp_path)
        assert session.save_port is None
        session.save("x")
        assert isinstance(session.save_port, LibrarySavePort)

    def test_the_library_port_saves_without_a_session(self, tmp_path):
        port = LibrarySavePort(tmp_path)
        result = port.save(
            "fsm",
            "direct",
            json.loads((DESIGN / "pizza.json").read_text("utf-8")),
            overwrite=False,
        )
        assert result.kind == "fsm" and result.name == "direct"
        assert (
            result.path == tmp_path / "fsms" / "direct.json" and result.path.is_file()
        )
        with pytest.raises(LibraryError) as err:
            port.save("fsm", "direct", {"name": "x"}, overwrite=False)
        assert err.value.code in ("exists", "invalid")

    def test_the_library_port_refuses_an_unknown_kind(self, tmp_path):
        with pytest.raises(ValueError):
            LibrarySavePort(tmp_path).save("strategy", "x", {}, overwrite=False)

    def test_the_library_port_uses_the_reserved_ids_it_is_given(self, tmp_path):
        port = LibrarySavePort(tmp_path, reserved=["mine"])
        doc = json.loads((DESIGN / "agent.json").read_text("utf-8"))
        with pytest.raises(LibraryError) as err:
            port.save("agent", "MINE", doc, overwrite=False)
        assert err.value.code == "bad_name"
        assert port.save("agent", "react", doc, overwrite=False).name == "react"

    def test_the_save_port_is_given_the_session_policy_not_a_widened_one(
        self, tmp_path
    ):
        # a workflow that names an executable the build was not offered is refused at save
        llm = CountingLLM(
            intents=["workflow"],
            builds=[workflow_reply(("a", "reasoning.analytical", "input"))],
        )
        session = DesignSession(
            llm,
            config=MetaBuilderConfig(model="m", max_repair_rounds=0),
            library_dir=tmp_path,
            allow_executables=["reasoning.analytical"],
        )
        session.start("x")
        session.send("build it")
        assert session.save("narrow").kind is ReplyKind.COMMAND


# --------------------------------------------------------------------------- (g) no way for a model


class TestTheModelCannotSave:
    def test_no_request_offers_a_tool_or_names_a_path(self, tmp_path):
        session, llm = _built(tmp_path / "library", _ops(say("x")))
        session.send("change it")
        session.save("x")
        for request in llm.requests:
            assert not getattr(request, "tools", None)
            blob = json.dumps(request.messages, ensure_ascii=False)
            assert str(tmp_path) not in blob and "library/fsms" not in blob

    def test_only_the_save_port_module_calls_a_library_writer(self):
        writers = {"save_fsm", "save_executable"}
        called = set()
        for path in SRC.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text("utf-8"))):
                if isinstance(node, ast.Call):
                    func = node.func
                    name = (
                        func.id
                        if isinstance(func, ast.Name)
                        else getattr(func, "attr", "")
                    )
                    if name in writers:
                        called.add(path.name)
        assert called == {"save_port.py"}

    def test_the_session_modules_call_no_file_writer(self):
        opener = re.compile(r"""\bopen\(|\.write\(|tempfile|shutil\.""")
        for name in (
            "session.py",
            "session_fix.py",
            "session_library.py",
            "session_run.py",
            "session_save.py",
            "session_surface.py",
        ):
            assert not opener.search((SRC / name).read_text("utf-8")), name

    def test_save_is_not_reachable_from_the_edit_lane_or_the_ports_it_hands_text_to(
        self,
    ):
        for name in (
            "ops.py",
            "editlane.py",
            "tryrun.py",
            "suggest.py",
            "decompile.py",
        ):
            text = (SRC / name).read_text("utf-8")
            assert "save_port" not in text and "LibrarySavePort" not in text, name


# --------------------------------------------------------------------------- (h) planted mutants


class TestMutants:
    def test_mutant_save_replaces_any_existing_name(self, tmp_path):
        theirs = _put(tmp_path, "fsms", "theirs")
        before = theirs.read_bytes()
        session, _ = _built(tmp_path)
        session.save("theirs")
        assert theirs.read_bytes() == before

    def test_mutant_save_refuses_the_loaded_name(self, tmp_path):
        _put(tmp_path, "fsms", "pizza")
        session = DesignSession(
            CountingLLM(), config=MetaBuilderConfig(model="m"), library_dir=tmp_path
        )
        session.load("pizza")
        assert session.save("pizza").kind is ReplyKind.COMMAND

    def test_mutant_ownership_ignores_the_folder(self, tmp_path):
        _put(tmp_path, "fsms", "pizza")
        shared = _put(tmp_path, "executables", "pizza", "wf")
        _put(tmp_path, "executables", "wf", "wf")
        before = shared.read_bytes()
        session = DesignSession(
            CountingLLM(), config=MetaBuilderConfig(model="m"), library_dir=tmp_path
        )
        session.load("pizza", "fsm")
        session.load("wf")
        session.save("pizza")
        assert shared.read_bytes() == before

    def test_mutant_a_failed_save_still_marks_the_name_as_owned(self, tmp_path):
        port = SpyPort(raises=LibraryError("no", code="invalid"))
        session, _ = _built(tmp_path, save_port=port)
        session.save("x")
        port.raises = LibraryError("an FSM named x exists", code="exists")
        assert session.save("x").text.startswith("'x' already exists")
        assert port.calls[-1]["overwrite"] is False

    def test_mutant_save_writes_before_it_is_called(self, tmp_path):
        _built(tmp_path)
        assert list(tmp_path.rglob("*")) == []

    def test_mutant_save_writes_an_invalid_draft_the_library_refuses(self, tmp_path):
        session, _ = _built(tmp_path)
        broken = session.current.artifact  # type: ignore[union-attr]
        broken["initial_state"] = "nowhere"
        session.adopt_document(broken)
        session.save("broken", allow_invalid=True)
        assert _files(tmp_path) == []

    def test_mutant_a_builtin_id_is_accepted_for_an_agent(self, tmp_path):
        session, _ = _built(tmp_path, kind="agent")
        assert session.save("react").kind is ReplyKind.REFUSED

    def test_mutant_a_bad_name_is_written_as_given(self, tmp_path):
        session, _ = _built(tmp_path)
        session.save("../escape")
        assert not (tmp_path.parent / "escape.json").exists()

    def test_mutant_the_default_name_is_a_license_to_replace_a_stranger(self, tmp_path):
        _put(tmp_path, "fsms", "theirs")
        session, _ = _built(tmp_path)
        session.save("theirs")
        assert session.save().kind is ReplyKind.REFUSED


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

    def test_a_valid_draft_with_warnings_saves_without_the_flag(self, tmp_path):
        session, _ = _built(tmp_path)
        assert session.current.artifact  # type: ignore[union-attr]
        port = SpyPort()
        session.save_port = port
        reply = session.save("warned")
        assert reply.kind is ReplyKind.COMMAND
        assert "a note" in reply.text and len(port.calls) == 1

    def test_a_valid_draft_saves_with_allow_invalid_too(self, tmp_path):
        session, _ = _built(tmp_path)
        reply = session.save("fine", allow_invalid=True)
        assert reply.kind is ReplyKind.COMMAND
        assert "still has" not in reply.text

    def test_a_broken_draft_does_not_overwrite_a_good_loaded_entry(self, tmp_path):
        session = _invalid_loaded(tmp_path)
        entry = tmp_path / "fsms" / "greet.json"
        before = entry.read_bytes()
        reply = session.save()  # the loaded name: it would be replaced
        assert reply.kind is ReplyKind.REFUSED and reply.text == _ERRORS_REFUSAL
        assert entry.read_bytes() == before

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
