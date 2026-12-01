"""Tests for ``/save-session``, ``/sessions``, ``/resume`` and ``--resume NAME`` of the design chat (plan 030aea07, step 22).

The command line over a scripted model and piped stdin, as ``test_design_cli.py`` does it. Two processes
are two ``meta_cli.main`` calls over the same library directory. The rows hold:

(a) usage errors (exit 2): ``--resume`` needs a library and a name, does not combine with ``--edit`` or
    ``--type``, and implies the chat;
(b) a kept session reopened by a SECOND process: versions, the undo position, the names, ``/redo``,
    ``/save`` over the artifact the first process loaded, an edit that numbers on;
(c) a missing, corrupt or foreign session is one error line and exit 1, before any prompt or model call;
(d) the commands in the chat: ``/save-session`` with and without a name, ``/sessions``, ``/resume``,
    ``--overwrite``, the usage lines, a chat with no library;
(e) nothing is written to the design folder unless the user asks (D-034) and ``--help`` names the flag.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsm_llm.agents import meta_cli
from fsm_llm.core.design_library import save_design

from .conftest import ScriptedMetaLLM
from .test_design_chat import _files, _library
from .test_design_cli import _Chat, _say_start, _usage_exit
from .test_design_session import CountingLLM


@pytest.fixture
def chat(monkeypatch, capsys):
    def make(llm: ScriptedMetaLLM | None = None, stdin: str = "") -> _Chat:
        return _Chat(monkeypatch, capsys, llm or CountingLLM(), stdin)

    return make


def _design(root: Path, name: str = "pizza") -> dict:
    return json.loads((root / "design" / f"{name}.json").read_text(encoding="utf-8"))


def _first_process(chat_, root: Path, *, edit: str = "Hi!") -> None:
    """A chat that opens ``pizza``, edits it, keeps the session, undoes the edit and quits."""
    llm = CountingLLM(builds=[_say_start(edit)])
    run = chat_(llm, "Make the greeting friendlier\n/save-session\n/undo\n/quit\n")
    code, out, err = run("--edit", "pizza", "--library", str(root))
    assert (code, err) == (0, ""), err
    assert "Kept the design session as 'pizza' (2 versions)" in out


# --------------------------------------------------------------------------- (a) usage errors


class TestUsageErrors:
    def test_resume_needs_a_library(self, capsys):
        assert "--resume needs --library" in _usage_exit(capsys, "--resume", "x")

    def test_resume_needs_a_name(self, capsys, tmp_path):
        err = _usage_exit(capsys, "--resume", " ", "--library", str(tmp_path))
        assert "--resume needs a name" in err

    def test_resume_and_edit_open_different_things(self, capsys, tmp_path):
        err = _usage_exit(
            capsys, "--resume", "a", "--edit", "b", "--library", str(tmp_path)
        )
        assert "--resume and --edit open different things" in err

    def test_resume_reads_the_type_from_the_file(self, capsys, tmp_path):
        err = _usage_exit(
            capsys, "--resume", "a", "--type", "fsm", "--library", str(tmp_path)
        )
        assert "--resume reads the type from the saved session" in err

    @pytest.mark.parametrize(
        ("flag", "named"),
        [
            (["--request", "x"], "--request"),
            (["--json"], "--json"),
            (["--strict"], "--strict"),
        ],
    )
    def test_resume_does_not_combine_with_a_one_shot_flag(
        self, capsys, tmp_path, flag, named
    ):
        err = _usage_exit(capsys, "--resume", "a", "--library", str(tmp_path), *flag)
        assert f"do not combine with {named}" in err

    def test_overwrite_still_needs_a_library(self, capsys):
        assert "--overwrite needs --library" in _usage_exit(
            capsys, "--chat", "--overwrite"
        )

    def test_help_names_the_flag_and_the_commands(self, capsys):
        with pytest.raises(SystemExit) as info:
            meta_cli.main(["--help"])
        assert info.value.code == 0
        text = capsys.readouterr().out
        assert "--resume NAME" in text and "/save-session" in text


# --------------------------------------------------------------------------- (b) a second process


class TestASecondProcessResumes:
    def test_the_versions_the_cursor_and_the_names_come_back(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        _first_process(chat, tmp_path)
        code, out, err = chat(CountingLLM(), "/versions\n/redo\n/versions\n/quit\n")(
            "--resume", "pizza", "--library", str(tmp_path)
        )
        assert code == 0 and err.startswith("Unsaved draft (version 2): use /save NAME")
        assert out.startswith(f"Design chat: model test/model, library {tmp_path}.")
        assert (
            "Resumed the design session 'pizza': an fsm with 2 versions, at version 1."
            in out
        )
        assert "/redo goes forward to the newer versions." in out
        assert "*  1  load" in out and "   2  refine" in out  # the cursor was on 1
        assert "Forward to version 2." in out
        assert "   1  load" in out and "*  2  refine" in out

    def test_resume_implies_the_chat_and_needs_no_model_call_to_open(
        self, chat, tmp_path
    ):
        _library(tmp_path, pizza="pizza")
        _first_process(chat, tmp_path)
        llm = CountingLLM()
        _, out, _ = chat(llm)("--resume", "pizza", "--library", str(tmp_path))
        assert out.startswith("Design chat:")
        assert llm.calls == 0 and llm.requests == []

    def test_save_replaces_the_artifact_the_first_process_loaded(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        _first_process(chat, tmp_path)
        run = chat(CountingLLM(), "/redo\n/save\n/quit\n")
        code, out, err = run("--resume", "pizza", "--library", str(tmp_path))
        assert (code, err) == (0, "")
        assert "Saved the fsm as 'pizza'" in out
        saved = json.loads((tmp_path / "fsms" / "pizza.json").read_text("utf-8"))
        assert saved["states"]["start"]["response_instructions"].startswith("Hi!")

    def test_an_edit_after_the_resume_numbers_on_and_is_kept(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        _first_process(chat, tmp_path)
        llm = CountingLLM(builds=[_say_start("Hello there")])
        run = chat(llm, "shorter again\n/quit\n")
        code, out, _ = run("--resume", "pizza", "--library", str(tmp_path))
        assert code == 0 and "Version 2 is the draft now." in out
        document = _design(tmp_path)
        assert document["current"] == 2 and len(document["versions"]) == 2
        assert document["versions"][1]["artifact"]["states"]["start"][
            "response_instructions"
        ].startswith("Hello there")

    def test_a_resumed_chat_with_no_edit_leaves_the_file_byte_for_byte(
        self, chat, tmp_path
    ):
        _library(tmp_path, pizza="pizza")
        _first_process(chat, tmp_path)
        before = (tmp_path / "design" / "pizza.json").read_bytes()
        chat(CountingLLM(), "/show\n/check\n/versions\n/quit\n")(
            "--resume", "pizza", "--library", str(tmp_path)
        )
        assert (tmp_path / "design" / "pizza.json").read_bytes() == before

    def test_a_changed_library_entry_is_said_and_its_name_is_not_a_default(
        self, chat, tmp_path
    ):
        _library(tmp_path, pizza="pizza")
        _first_process(chat, tmp_path)
        entry = json.loads((tmp_path / "fsms" / "pizza.json").read_text("utf-8"))
        entry["description"] = "changed by someone else"
        (tmp_path / "fsms" / "pizza.json").write_text(
            json.dumps(entry), encoding="utf-8"
        )
        run = chat(CountingLLM(), "/save\n/save pizza\n/quit\n")
        code, out, _ = run("--resume", "pizza", "--library", str(tmp_path))
        assert code == 0
        assert "The library entry 'pizza' changed since this session was kept" in out
        assert "Say a name to save under" in out
        assert "already exists in the library" in out
        assert (
            json.loads((tmp_path / "fsms" / "pizza.json").read_text("utf-8")) == entry
        )

    def test_a_workflow_session_resumes_as_a_workflow(self, chat, tmp_path):
        _library(tmp_path, flow="wf")
        run = chat(CountingLLM(), "/save-session\n/quit\n")
        assert run("--edit", "flow", "--library", str(tmp_path))[0] == 0
        _, out, _ = chat(CountingLLM())("--resume", "flow", "--library", str(tmp_path))
        assert "a workflow with 1 version, at version 1." in out


# --------------------------------------------------------------------------- (c) a refused resume


class TestARefusedResume:
    def test_a_missing_session_exits_one_before_any_prompt_or_model_call(
        self, chat, tmp_path
    ):
        llm = CountingLLM()
        code, out, err = chat(llm, "hello\n")(
            "--resume", "nope", "--library", str(tmp_path)
        )
        assert code == 1 and out == ""
        assert err.startswith("fsm-llm-meta: error: Cannot resume 'nope' (not_found)")
        assert llm.calls == 0 and llm.requests == []
        assert err.count("\n") == 1  # one line

    def test_a_name_the_library_refuses_is_one_line(self, chat, tmp_path):
        code, out, err = chat(CountingLLM())(
            "--resume", "../x", "--library", str(tmp_path)
        )
        assert code == 1 and out == "" and "(bad_name)" in err and err.count("\n") == 1

    @pytest.mark.parametrize("text", ["", "nonsense", "[1]", "\x00"])
    def test_a_file_that_is_not_json_is_one_line(self, chat, tmp_path, text):
        (tmp_path / "design").mkdir()
        (tmp_path / "design" / "bad.json").write_bytes(text.encode())
        code, out, err = chat(CountingLLM())(
            "--resume", "bad", "--library", str(tmp_path)
        )
        assert code == 1 and out == "" and "(invalid)" in err
        assert "Traceback" not in err and err.count("\n") == 1

    def test_a_foreign_format_is_refused_and_never_guessed(self, chat, tmp_path):
        save_design(tmp_path, "other", {"format": "something/else", "versions": []})
        code, out, err = chat(CountingLLM())(
            "--resume", "other", "--library", str(tmp_path)
        )
        assert code == 1 and "not a design session file" in err and out == ""

    def test_a_newer_format_version_is_refused(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        _first_process(chat, tmp_path)
        document = _design(tmp_path)
        document["format_version"] = 2
        save_design(tmp_path, "pizza", document, overwrite=True)
        code, _, err = chat(CountingLLM())(
            "--resume", "pizza", "--library", str(tmp_path)
        )
        assert code == 1 and "this build reads version 1" in err

    def test_a_hostile_file_is_text_in_the_error_line(self, chat, tmp_path):
        evil = "\x1b[31m[END]<b>"
        save_design(tmp_path, "evil", {"format": evil, "versions": []})
        code, _, err = chat(CountingLLM())(
            "--resume", "evil", "--library", str(tmp_path)
        )
        assert code == 1 and "\x1b" not in err and "<b>" not in err

    def test_no_model_exits_one_before_the_file_is_read(
        self, chat, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        code, out, err = chat(CountingLLM())(
            "--resume", "x", "--library", str(tmp_path), model=False
        )
        assert code == 1 and out == "" and "LLM_MODEL" in err


# --------------------------------------------------------------------------- (d) the commands


class TestCommandsInTheChat:
    def test_save_session_with_a_name_keeps_the_session_under_it(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        run = chat(CountingLLM(), "/save-session My-Draft\n/quit\n")
        code, out, _ = run("--edit", "pizza", "--library", str(tmp_path), "--overwrite")
        assert code == 0
        assert "Cannot keep the session as" not in out
        assert (tmp_path / "design" / "my-draft.json").is_file()

    def test_save_session_with_two_words_is_a_usage_line(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        code, _, err = chat(CountingLLM(), "/save-session a b\n")(
            "--edit", "pizza", "--library", str(tmp_path)
        )
        assert code == 0 and "Usage: /save-session [NAME]" in err
        assert not (tmp_path / "design").exists()

    def test_save_session_of_a_name_another_chat_made_is_refused_without_overwrite(
        self, chat, tmp_path
    ):
        _library(tmp_path, pizza="pizza", appt="appt")
        chat(CountingLLM(), "/save-session shared\n")(
            "--edit", "pizza", "--library", str(tmp_path)
        )
        before = (tmp_path / "design" / "shared.json").read_bytes()
        _, out, _ = chat(CountingLLM(), "/save-session shared\n")(
            "--edit", "appt", "--library", str(tmp_path)
        )
        assert "already exists and this session did not create or resume it" in out
        assert (tmp_path / "design" / "shared.json").read_bytes() == before
        _, out, _ = chat(CountingLLM(), "/save-session shared\n")(
            "--edit", "appt", "--library", str(tmp_path), "--overwrite"
        )
        assert "Kept the design session as 'shared'" in out
        assert _design(tmp_path, "shared")["loaded_name"] == "appt"

    def test_sessions_lists_what_is_kept(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza", appt="appt")
        _first_process(chat, tmp_path)
        chat(CountingLLM(), "/save-session second\n")(
            "--edit", "appt", "--library", str(tmp_path)
        )
        _, out, _ = chat(CountingLLM(), "/sessions\n")(
            "--edit", "pizza", "--library", str(tmp_path)
        )
        assert "2 kept in the library:" in out
        assert (
            "pizza " in out and "second" in out and "fsm" in out and "versions" in out
        )

    def test_sessions_with_none_kept_says_so(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        _, out, _ = chat(CountingLLM(), "/sessions\n")(
            "--edit", "pizza", "--library", str(tmp_path)
        )
        assert "No design session is kept in the library yet (/save-session)." in out

    def test_a_chat_with_no_library_cannot_list_keep_or_resume(self, chat):
        run = chat(
            CountingLLM(intents=["fsm"], builds=[]),
            "/sessions\n/resume x\n/save-session x\n",
        )
        code, out, _ = run("--chat")
        assert code == 0
        assert "There is no library: start the chat with --library DIR." in out
        assert "no library to resume from" in out

    def test_resume_inside_a_chat_replaces_the_draft_and_resets_the_unsaved_mark(
        self, chat, tmp_path
    ):
        _library(tmp_path, pizza="pizza", appt="appt")
        _first_process(chat, tmp_path)
        run = chat(CountingLLM(), "/resume pizza\n/quit\n")
        code, out, err = run("--edit", "appt", "--library", str(tmp_path))
        assert code == 0
        assert "The earlier draft and its versions were dropped." in out
        assert "Resumed the design session 'pizza'" in out
        assert err == ""  # the resumed load-source draft is not an unsaved one

    def test_resume_usage_and_refusals_are_lines_and_the_chat_goes_on(
        self, chat, tmp_path
    ):
        _library(tmp_path, pizza="pizza")
        run = chat(CountingLLM(), "/resume\n/resume a b\n/resume nope\n/show\n")
        code, out, err = run("--edit", "pizza", "--library", str(tmp_path))
        assert code == 0
        assert err.count("Usage: /resume NAME") == 2
        assert "Cannot resume 'nope' (not_found)" in out
        assert "Version 1" in out or "start" in out  # /show still works

    def test_help_lists_the_three_commands(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        _, out, _ = chat(CountingLLM(), "/help\n")(
            "--edit", "pizza", "--library", str(tmp_path)
        )
        for word in ("/save-session [NAME]", "/sessions", "/resume NAME"):
            assert word in out


# --------------------------------------------------------------------------- (e) nothing unasked


class TestNothingIsWrittenUnasked:
    def test_a_whole_chat_without_the_command_leaves_the_design_folder_absent(
        self, chat, tmp_path
    ):
        _library(tmp_path, pizza="pizza")
        before = _files(tmp_path)
        llm = CountingLLM(builds=[_say_start("Hi")])
        run = chat(llm, "shorter\n/undo\n/redo\n/goto 1\n/save copy\n/quit\n")
        assert run("--edit", "pizza", "--library", str(tmp_path))[0] == 0
        assert not (tmp_path / "design").exists()
        assert sorted(set(_files(tmp_path)) - set(before)) == ["fsms/copy.json"]

    def test_the_exit_notice_still_speaks_of_the_artifact_only(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        llm = CountingLLM(builds=[_say_start("Hi")])
        code, _, err = chat(llm, "shorter\n/save-session\n")(
            "--edit", "pizza", "--library", str(tmp_path)
        )
        assert code == 0
        assert err == (
            "Unsaved draft (version 2): use /save NAME "
            "(the design session 'pizza' is kept: --resume reopens it)\n"
        )
