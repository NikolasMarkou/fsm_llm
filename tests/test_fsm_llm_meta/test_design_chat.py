"""Tests for ``fsm_llm.agents.meta_design.chat``: the slash-command loop (plan 030aea07, step 12).

``run_chat`` is a loop over a ``DesignSession`` with injected ``read``, ``write`` and ``notice``
callables, so it runs here with no terminal. The model is a scripted double (no network). The rows
hold the loop from these sides:

(a) every command reaches the one session method it names, and the text is the reply's text;
(b) the line rules: a blank line is ignored, an unknown command is an error and the loop goes on,
    a usage error calls no session method, a message before the first build is the collect chat;
(c) leaving: ``/quit``, the end of the input, ``KeyboardInterrupt`` (exit 130), and what is
    printed on the way out (the unsaved-draft notice);
(d) an error a command raises is one defanged line and the loop continues;
(e) output is plain: control characters of a reply or an error never reach the terminal;
(f) the chat writes no file but through ``/save`` (the library directory is compared);
(g) one full transcript with the exact expected output;
(h) planted mutants: every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents.definitions import MetaBuilderConfig
from fsm_llm.agents.exceptions import MetaBuilderError
from fsm_llm.agents.meta_design import DesignSession, RunReport
from fsm_llm.agents.meta_design import chat as chat_module
from fsm_llm.agents.meta_design.chat import COMMANDS, PROMPT, run_chat
from fsm_llm.core.fsm_library import LibraryError

from .conftest import ScriptedMetaLLM, agent_reply
from .test_design_session import CountingLLM, _ops, say
from .test_meta_fsm import _clean, _hollow

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "tests" / "fixtures" / "design"
GREETING_FSM = ROOT / "examples" / "basic" / "simple_greeting" / "fsm.json"


class Chat:
    """One scripted run of ``run_chat``: ``lines`` are the user's input, ``out`` and ``err`` what
    was written (the input is echoed into ``out`` as the CLI does on a pipe)."""

    def __init__(
        self,
        session: DesignSession,
        lines: Iterable[str],
        **kw: Any,
    ) -> None:
        self.out: list[str] = []
        self.err: list[str] = []
        self.prompts = 0
        self.session = session
        feed = iter(lines)

        def read(prompt: str) -> str:
            self.prompts += 1
            try:
                line = next(feed)
            except StopIteration:
                raise EOFError from None
            if isinstance(line, BaseException):
                raise line
            self.out.append(f"{prompt}{line}")
            return line

        self.code = run_chat(
            session, read=read, write=self.out.append, notice=self.err.append, **kw
        )

    @property
    def text(self) -> str:
        return "\n".join(self.out)

    @property
    def errors(self) -> str:
        return "\n".join(self.err)


def _session(llm: ScriptedMetaLLM, **kw: Any) -> DesignSession:
    return DesignSession(
        llm, config=MetaBuilderConfig(model="m", max_repair_rounds=0), **kw
    )


def _fsm_session(*edits: Any, **kw: Any) -> tuple[DesignSession, CountingLLM]:
    """An opened session over a scripted model whose first build is the clean FSM."""
    llm = CountingLLM(intents=["fsm"], builds=[_clean(), *edits])
    session = _session(llm, **kw)
    session.start()
    object.__setattr__(llm, "calls", 0)  # count from here: the opening is not a command
    return session, llm


def _hollow_session(*edits: Any, **kw: Any) -> tuple[DesignSession, CountingLLM]:
    llm = CountingLLM(intents=["fsm"], builds=[_hollow(), *edits])
    session = _session(llm, **kw)
    session.start()
    return session, llm


BUILD = ["a bot that asks a pizza size", "build it"]


def _library(root: Path, **docs: str) -> Path:
    """A library holding fixtures: ``name=fixture``."""
    for name, source in docs.items():
        folder = "fsms" if source in ("pizza", "appt", "ticket") else "executables"
        (root / folder).mkdir(parents=True, exist_ok=True)
        shutil.copy(DESIGN / f"{source}.json", root / folder / f"{name}.json")
    return root


def _files(root: Path) -> list[str]:
    return sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
    )


# --------------------------------------------------------------------------- (a) the commands


class TestEveryCommand:
    def test_help_lists_every_command_with_its_summary(self):
        session, _ = _fsm_session()
        chat = Chat(session, ["/help"])
        for _, usage, summary in COMMANDS:
            assert usage in chat.text and summary in chat.text
        assert chat.err == []

    def test_every_listed_command_is_handled(self):
        session, _ = _fsm_session()
        for name, _, _ in COMMANDS:
            if name == "quit":
                continue
            chat = Chat(session, [f"/{name}"])
            assert "Unknown command" not in chat.errors, name

    def test_show_check_suggest_versions_print_the_replies_text(self):
        session, llm = _fsm_session()
        Chat(session, BUILD)
        calls = llm.calls
        chat = Chat(session, ["/show", "/check", "/suggest", "/versions"])
        assert f"{PROMPT}/show" in chat.out
        assert session.show().text in chat.text
        assert session.check().text in chat.text
        assert session.suggestions().text in chat.text
        assert session.versions().text in chat.text
        assert llm.calls == calls + 0  # no command made a model call

    def test_a_message_after_the_build_is_one_change_and_lists_the_suggestions(self):
        session, _ = _hollow_session(_ops(say("Ask which size you want")))
        chat = Chat(session, [*BUILD, "Ask which size", "/quit"])
        assert "Version 2 is the draft now." in chat.text
        assert session.current.number == 2  # type: ignore[union-attr]
        # the first build was valid with two warnings, so both replies list suggestions
        assert chat.text.count("suggestions:") + chat.text.count("suggestion:") >= 1

    def test_undo_redo_goto_move_between_versions(self):
        session, _ = _fsm_session(_ops(say("Ask the size")))
        chat = Chat(session, [*BUILD, "Ask the size", "/undo", "/redo", "/goto 1"])
        assert "Back to version 1." in chat.text
        assert "Forward to version 2." in chat.text
        assert "Now at version 1." in chat.text
        assert session.current.number == 1  # type: ignore[union-attr]

    def test_diff_with_no_numbers_two_numbers_and_one_number(self):
        session, _ = _fsm_session(_ops(say("Ask the size")), _ops(say("Ask nicely")))
        chat = Chat(
            session,
            [*BUILD, "Ask the size", "Ask nicely", "/diff", "/diff 1 3", "/diff 2"],
        )
        assert "Version 2 to version 3:" in chat.text
        assert "Version 1 to version 3:" in chat.text
        assert chat.text.count("Version 1 to version 2:") == 1

    def test_fix_all_and_fix_numbers_call_the_session_fix(self):
        session, _ = _hollow_session(_ops(say("Ask")), _ops(say("Ask again")))
        seen: list[Any] = []
        real = session.fix

        def spy(numbers=None, all=False):
            seen.append((numbers, all))
            return real(numbers, all)

        session.fix = spy  # type: ignore[method-assign]
        chat = Chat(session, [*BUILD, "/fix all", "/fix 1 2"])
        assert seen == [(None, True), ([1, 2], False)]
        assert "Checks after the fix:" in chat.text

    def test_try_passes_the_messages_split_on_a_bar(self):
        session, _ = _fsm_session(run_ports={"fsm": _Port()})
        Chat(session, [*BUILD, "/try hello there | my size is large |  | x"])
        port = session.run_ports["fsm"]
        assert port.calls[0]["messages"] == ("hello there", "my size is large", "x")  # type: ignore[attr-defined]

    def test_try_of_a_workflow_reads_key_value_inputs(self):
        port = _Port()
        llm = CountingLLM(intents=["agent"], builds=[agent_reply()])
        session = _session(llm, run_ports={"agent": port})
        session.start()
        Chat(session, ["an agent", "build it", "/try topic=cats and dogs | depth = 3"])
        assert port.calls[0]["inputs"] == {"topic": "cats and dogs", "depth": "3"}

    def test_try_of_a_workflow_refuses_a_part_without_equals(self):
        port = _Port()
        llm = CountingLLM(intents=["agent"], builds=[agent_reply()])
        session = _session(llm, run_ports={"agent": port})
        session.start()
        chat = Chat(session, ["an agent", "build it", "/try just words"])
        assert "Usage: /try KEY=VALUE | KEY=VALUE" in chat.errors
        assert port.calls == []

    def test_fixrun_goes_to_the_session(self):
        port = _Port(RunReport(kind="fsm", status="ok"))
        session, _ = _fsm_session(run_ports={"fsm": port})
        chat = Chat(session, [*BUILD, "/try hi", "/fixrun"])
        assert "ended ok: there is nothing to fix" in chat.text

    def test_load_list_and_save_use_the_library(self, tmp_path):
        _library(tmp_path, pizza="pizza", flow="wf")
        session = _session(CountingLLM(), library_dir=tmp_path)
        chat = Chat(
            session,
            ["/list", "/load pizza", "/save copy", "/list"],
            library=str(tmp_path),
        )
        assert "2 in the library:" in chat.text and "3 in the library:" in chat.text
        assert "pizza" in chat.text and "fsm" in chat.text and "editable" in chat.text
        assert "Loaded the fsm 'pizza' as version 1." in chat.text
        assert "Saved the fsm as 'copy'" in chat.text
        assert (tmp_path / "fsms" / "copy.json").is_file()

    def test_load_takes_a_kind(self, tmp_path):
        _library(tmp_path, flow="wf")
        session = _session(CountingLLM(), library_dir=tmp_path)
        chat = Chat(session, ["/load flow fsm", "/load flow workflow"], library="x")
        assert "There is no 'flow' in the fsms of the library." in chat.text
        assert "Loaded the workflow 'flow' as version 1." in chat.text

    def test_the_build_reply_does_not_say_the_build_is_finished(self):
        session, _ = _fsm_session()
        chat = Chat(session, BUILD)
        assert "This build is finished" not in chat.text
        assert "send the change as a refine" not in chat.text
        assert "The artifact JSON has been generated" not in chat.text
        assert "This is version 1. Say what to change" in chat.text

    def test_an_unchanged_suggestion_list_is_not_printed_again(self):
        session, _ = _hollow_session(_ops(say("Ask the size")))
        chat = Chat(session, [*BUILD, "Ask the size"])
        assert chat.text.count("2 suggestions:") == 1
        assert (
            "The suggestions are the same as before (/suggest lists them)." in chat.text
        )

    def test_a_load_resets_the_printed_suggestions_so_the_new_draft_prints_its_list(
        self, tmp_path
    ):
        first, _ = _hollow_session(_ops(say("Ask the size")), library_dir=tmp_path)
        Chat(first, [*BUILD, "/save h"], library="x")
        session, _ = _hollow_session(_ops(say("Ask the size")), library_dir=tmp_path)
        chat = Chat(session, [*BUILD, "/load h", "Ask the size"], library="x")
        assert chat.text.count("2 suggestions:") == 2
        assert "The suggestions are the same as before" not in chat.text

    def test_list_without_a_library_says_so(self):
        session, _ = _fsm_session()
        chat = Chat(session, ["/list"])
        assert "There is no library: start the chat with --library DIR." in chat.text

    def test_list_of_an_empty_library(self, tmp_path):
        session = _session(CountingLLM(), library_dir=tmp_path)
        chat = Chat(session, ["/list"], library=str(tmp_path))
        assert "The library holds no FSM, workflow or agent yet." in chat.text

    def test_save_of_an_invalid_draft_is_refused_and_save_bang_writes_it(
        self, tmp_path
    ):
        shutil.copy(GREETING_FSM, _library(tmp_path, g="pizza") / "fsms" / "g.json")
        session = _session(CountingLLM(), library_dir=tmp_path)
        chat = Chat(
            session, ["/load g", "/save copy", "/save! copy"], library=str(tmp_path)
        )
        assert "has 1 error and is not saved" in chat.text
        assert "The draft still has 1 error" in chat.text
        assert (tmp_path / "fsms" / "copy.json").is_file()
        assert chat.err == []

    def test_a_read_only_document_opens_read_only(self, tmp_path):
        shutil.copy(GREETING_FSM, _library(tmp_path, g="pizza") / "fsms" / "g.json")
        _library(tmp_path)
        story = ROOT / "examples" / "basic" / "story_time" / "fsm.json"
        shutil.copy(story, tmp_path / "fsms" / "story.json")
        session = _session(CountingLLM(), library_dir=tmp_path)
        chat = Chat(session, ["/load story", "make it longer"], library=str(tmp_path))
        assert "It is read-only here:" in chat.text
        assert "The change was not applied; the draft is unchanged." in chat.text


class _Port:
    """A run port that records its calls."""

    def __init__(self, report: RunReport | None = None) -> None:
        self.report = report
        self.calls: list[dict[str, Any]] = []

    def run(self, kind: str, document: Any, **kw: Any) -> RunReport:
        self.calls.append({"kind": kind, "document": document, **kw})
        return self.report or RunReport(kind=kind, status="ok")


# --------------------------------------------------------------------------- (b) the line rules


class TestLines:
    def test_the_banner_names_the_model_and_the_library_and_help(self, tmp_path):
        session = _session(CountingLLM(), library_dir=tmp_path)
        chat = Chat(session, [], library=str(tmp_path), model="x/y", opening="Hello.")
        assert chat.out[0] == f"Design chat: model x/y, library {tmp_path}."
        assert chat.out[1] == "Type /help for the commands."
        assert chat.out[3] == "Hello."

    def test_no_library_is_said_in_the_banner(self):
        session = _session(CountingLLM())
        chat = Chat(session, [], model="x/y")
        assert "no library (/save, /load and /list need --library DIR)" in chat.out[0]

    def test_a_blank_line_is_ignored_and_makes_no_call(self):
        session, llm = _fsm_session()
        chat = Chat(session, ["", "   ", "\t"])
        assert llm.calls == 0 and chat.err == []
        assert chat.prompts == 4  # three blank lines, then the end of the input

    def test_an_unknown_command_is_an_error_and_the_loop_goes_on(self):
        session, _ = _fsm_session()
        chat = Chat(session, ["/frobnicate", "/help"])
        assert chat.err[0].startswith(
            "Unknown command /frobnicate. The commands are /help,"
        )
        assert "/quit" in chat.err[0]
        assert "/show" in chat.text  # /help ran after it

    def test_a_command_name_is_case_insensitive_and_its_argument_trimmed(self):
        session, _ = _fsm_session(_ops(say("x y")))
        chat = Chat(session, [*BUILD, "/GOTO   1  "])
        assert "Now at version 1." in chat.text

    def test_a_bare_slash_is_an_unknown_command(self):
        session, _ = _fsm_session()
        chat = Chat(session, ["/"])
        assert chat.err[0].startswith("Unknown command /(none).")

    @pytest.mark.parametrize(
        "line",
        [
            "/goto",
            "/goto x",
            "/goto 1 2",
            "/diff x",
            "/diff 1 2 3",
            "/diff 1 y",
            "/fix",
            "/fix x",
            "/fix 1 y",
            "/load",
            "/load a b c",
            "/save a b",
            "/save! a b",
        ],
    )
    def test_a_usage_error_prints_the_usage_and_calls_no_session_method(self, line):
        session, llm = _fsm_session()
        called: list[str] = []
        for name in ("goto", "diff", "fix", "load", "save"):
            setattr(session, name, lambda *a, _n=name, **k: called.append(_n))
        chat = Chat(session, [line])
        assert chat.err and chat.err[0].startswith("Usage: /")
        assert called == [] and llm.calls == 0

    def test_a_message_before_the_build_is_the_collect_chat(self):
        llm = CountingLLM(intents=["fsm"], builds=[_clean()])
        session = _session(llm)
        session.start()
        chat = Chat(session, ["a bot that asks a size"])
        assert session.current is None
        assert "build" in chat.text.lower()  # the builder's prompt to say 'build it'
        assert chat.err == []

    def test_a_command_before_the_first_build_says_there_is_no_draft(self):
        session, llm = _fsm_session()
        chat = Chat(session, ["/show", "/undo", "/save x"])
        assert chat.text.count("There is no draft yet") >= 2
        assert llm.calls == 0

    def test_a_working_notice_comes_only_before_a_model_call(self):
        session, _ = _fsm_session(_ops(say("Ask the size")))
        chat = Chat(session, [*BUILD, "/show", "Ask the size"], show_working=True)
        working = [e for e in chat.err if e.startswith("Working")]
        assert working == ["Working on it (a model call can take a minute)..."] * 3

    def test_a_slow_call_prints_how_long_it_took(self):
        session, _ = _fsm_session()
        ticks = iter([0.0, 41.4, 100.0, 100.2])
        chat = Chat(session, BUILD, clock=lambda: next(ticks))
        assert "(took 41 s)" in chat.text
        assert chat.text.count("(took") == 1


# --------------------------------------------------------------------------- (c) leaving


class TestLeaving:
    def test_quit_returns_zero_and_reads_no_further(self):
        session, _ = _fsm_session()
        chat = Chat(session, ["/quit", "/help"])
        assert chat.code == 0 and chat.prompts == 1

    def test_the_end_of_the_input_returns_zero(self):
        session, _ = _fsm_session()
        chat = Chat(session, [])
        assert chat.code == 0 and chat.out[-1] == ""

    def test_a_keyboard_interrupt_at_the_prompt_is_130_with_a_notice(self):
        session, _ = _fsm_session()
        chat = Chat(session, ["/help", KeyboardInterrupt()])  # type: ignore[list-item]
        assert chat.code == 130 and "Interrupted." in chat.errors

    def test_a_keyboard_interrupt_in_a_model_call_is_130_and_the_draft_stands(self):
        llm = CountingLLM(intents=["fsm"], builds=[_clean(), KeyboardInterrupt()])
        session = _session(llm)
        session.start()
        chat = Chat(session, [*BUILD, "Ask the size", "/help"])
        assert chat.code == 130 and "Interrupted." in chat.errors
        assert session.current.number == 1  # type: ignore[union-attr]
        assert chat.prompts == 3  # the line after the interrupt was never read

    def test_an_unsaved_draft_is_noticed_at_the_exit(self):
        session, _ = _fsm_session()
        chat = Chat(session, BUILD)
        assert chat.err == ["Unsaved draft (version 1): use /save NAME"]

    def test_nothing_is_noticed_when_there_is_no_draft(self):
        session, _ = _fsm_session()
        assert Chat(session, ["/help"]).err == []

    def test_a_saved_draft_is_not_noticed_and_a_later_change_is(self, tmp_path):
        session, _ = _fsm_session(_ops(say("Ask the size")), library_dir=tmp_path)
        chat = Chat(session, [*BUILD, "/save bot", "Ask the size"])
        assert chat.err == ["Unsaved draft (version 2): use /save NAME"]

    def test_going_back_to_the_saved_version_clears_the_notice(self, tmp_path):
        session, _ = _fsm_session(_ops(say("Ask the size")), library_dir=tmp_path)
        chat = Chat(session, [*BUILD, "/save bot", "Ask the size", "/undo"])
        assert chat.err == []

    def test_a_loaded_document_is_not_unsaved_until_it_changes(self, tmp_path):
        _library(tmp_path, pizza="pizza")
        llm = CountingLLM(intents=["fsm"])
        session = _session(llm, library_dir=tmp_path)
        assert Chat(session, ["/load pizza"], library="x").err == []

    def test_an_opened_load_is_saved_at_the_start(self, tmp_path):
        _library(tmp_path, pizza="pizza")
        session = _session(CountingLLM(), library_dir=tmp_path)
        session.load("pizza")
        assert Chat(session, []).err == []

    def test_the_notice_names_the_current_version_number(self, tmp_path):
        session, _ = _fsm_session(_ops(say("a b")), library_dir=tmp_path)
        chat = Chat(session, [*BUILD, "a b", "/undo"])
        assert chat.err == ["Unsaved draft (version 1): use /save NAME"]

    def test_the_chat_never_prompts_about_the_unsaved_draft(self):
        session, _ = _fsm_session()
        chat = Chat(session, BUILD)
        assert chat.prompts == 3  # two lines and the end of the input


# --------------------------------------------------------------------------- (d) errors


class TestErrors:
    @pytest.mark.parametrize(
        "error",
        [
            MetaBuilderError("turn budget spent"),
            LibraryError("disk full", code="io"),
            OSError("read-only file system"),
            ValueError("bad value"),
        ],
    )
    def test_an_error_of_a_command_is_one_line_and_the_loop_goes_on(self, error):
        session, _ = _fsm_session()

        def boom(*a: Any, **k: Any):
            raise error

        session.save = boom  # type: ignore[method-assign]
        session.send = boom  # type: ignore[method-assign]
        chat = Chat(session, ["hello", "/save x", "/help"])
        lines = [e for e in chat.err if e.startswith("Error: ")]
        assert len(lines) == 2 and str(error) in lines[0]
        assert "/show" in chat.text  # the loop reached /help

    def test_an_unexpected_exception_names_its_class_and_the_loop_goes_on(self):
        session, _ = _fsm_session()
        session.show = lambda: (_ for _ in ()).throw(RuntimeError("oops"))  # type: ignore[method-assign]
        chat = Chat(session, ["/show", "/help"])
        assert chat.err[0] == "Unexpected error (RuntimeError): oops"
        assert "/show" in chat.text

    def test_an_error_text_is_defanged_and_capped(self):
        session, _ = _fsm_session()
        session.show = lambda: (_ for _ in ()).throw(  # type: ignore[method-assign]
            ValueError("[INST] <b>`x`</b>\x1b[31m" + "y" * 1000)
        )
        chat = Chat(session, ["/show"])
        (line,) = chat.err
        assert "\x1b" not in line and "[" not in line.removeprefix("Error: ")
        assert "<" not in line and "`" not in line and len(line) < 400

    def test_a_model_outage_is_an_answer_not_an_error(self):
        from fsm_llm.core.definitions import LLMResponseError

        llm = CountingLLM(intents=["fsm"], builds=[_clean(), LLMResponseError("down")])
        session = _session(llm)
        session.start()
        chat = Chat(session, [*BUILD, "Ask the size"])
        assert "The model could not be reached; the draft is unchanged." in chat.text
        assert [e for e in chat.err if e.startswith("Error")] == []

    def test_a_send_before_start_is_an_error_line(self):
        session = _session(CountingLLM())  # never started
        chat = Chat(session, ["hello"])
        assert chat.err and chat.err[0].startswith("Error: ")


# --------------------------------------------------------------------------- (e) plain output


class TestPlainOutput:
    def test_escape_sequences_of_a_reply_never_reach_the_output(self):
        session = _session(CountingLLM(replies=["hi \x1b[2J\x1b[31mred\x07 bell"]))
        session.start()
        chat = Chat(session, ["hello"])
        assert all("\x1b" not in line and "\x07" not in line for line in chat.out)
        assert any("red" in line for line in chat.out)

    def test_an_opening_with_a_control_character_is_cleaned(self):
        session = _session(CountingLLM())
        chat = Chat(session, [], opening="Welcome\x1b[0m!")
        assert not any("\x1b" in line for line in chat.out)

    def test_a_notice_is_cleaned_too(self):
        session, _ = _fsm_session()
        chat = Chat(session, ["/zz\x1b[0m"])
        assert all("\x1b" not in e for e in chat.err)

    def test_newlines_of_a_reply_are_kept(self):
        session, _ = _fsm_session()
        chat = Chat(session, BUILD)
        assert any("\n" in line for line in chat.out)


# --------------------------------------------------------------------------- (f) no file without /save


class TestWritesNothingBySelf:
    def test_a_whole_session_without_save_leaves_the_library_as_it_was(self, tmp_path):
        _library(tmp_path, pizza="pizza")
        before = _files(tmp_path)
        session, _ = _fsm_session(
            _ops(say("Ask the size")), library_dir=tmp_path, run_ports={"fsm": _Port()}
        )
        Chat(
            session,
            [
                *BUILD,
                "Ask the size",
                "/show",
                "/diff",
                "/check",
                "/suggest",
                "/fix all",
                "/undo",
                "/redo",
                "/try hi",
                "/list",
                "/versions",
                "/load pizza",
                "/quit",
            ],
            library=str(tmp_path),
        )
        assert _files(tmp_path) == before

    def test_save_is_the_one_command_that_writes(self, tmp_path):
        session, _ = _fsm_session(library_dir=tmp_path)
        Chat(session, [*BUILD, "/save bot"], library=str(tmp_path))
        assert _files(tmp_path) == ["fsms/bot.json"]
        saved = json.loads((tmp_path / "fsms" / "bot.json").read_text("utf-8"))
        assert saved == session.current.artifact  # type: ignore[union-attr]

    def test_a_save_without_a_library_writes_nothing_and_says_so(self, tmp_path):
        session, _ = _fsm_session()
        chat = Chat(session, [*BUILD, "/save bot"])
        assert "There is no library to save into" in chat.text

    def test_save_refuses_a_name_the_session_did_not_create(self, tmp_path):
        _library(tmp_path, pizza="pizza")
        session, _ = _fsm_session(library_dir=tmp_path)
        chat = Chat(session, [*BUILD, "/save pizza"], library=str(tmp_path))
        assert "already exists in the library" in chat.text
        assert _files(tmp_path) == ["fsms/pizza.json"]
        pizza = json.loads((tmp_path / "fsms" / "pizza.json").read_text("utf-8"))
        assert pizza == json.loads((DESIGN / "pizza.json").read_text("utf-8"))

    def test_overwrite_lets_save_replace_any_existing_name(self, tmp_path):
        _library(tmp_path, pizza="pizza")
        session, _ = _fsm_session(library_dir=tmp_path)
        chat = Chat(
            session, [*BUILD, "/save pizza"], library=str(tmp_path), overwrite=True
        )
        assert "Saved the fsm as 'pizza'" in chat.text
        pizza = json.loads((tmp_path / "fsms" / "pizza.json").read_text("utf-8"))
        assert pizza == session.current.artifact  # type: ignore[union-attr]

    def test_save_with_no_name_reuses_the_loaded_name(self, tmp_path):
        _library(tmp_path, pizza="pizza")
        session = _session(CountingLLM(), library_dir=tmp_path)
        chat = Chat(session, ["/load pizza", "/save"], library=str(tmp_path))
        assert "Saved the fsm as 'pizza'" in chat.text


# --------------------------------------------------------------------------- (g) one transcript


class TestTranscript:
    def test_collect_build_edit_undo_fix_try_save_exactly(self, tmp_path):
        llm = CountingLLM(
            intents=["fsm"],
            builds=[
                _hollow(),
                _ops(say("Ask which size the customer wants")),
                _ops(say("Ask")),
            ],
        )
        session = _session(llm, library_dir=tmp_path, run_ports={"fsm": _Port()})
        opened = session.start()
        chat = Chat(
            session,
            [
                "a bot that asks a pizza size",
                "build it",
                "Ask which size the customer wants",
                "/undo",
                "/fix all",
                "/try hello | large",
                "/save pizza",
                "/quit",
            ],
            library=str(tmp_path),
            model="m",
            opening=opened.text,
            clock=lambda: 0.0,
        )
        assert chat.code == 0 and chat.err == []
        # The header prints the library as the OS spells it; the save line prints it with forward slashes.
        expected = EXPECTED.replace("{TMP}/", tmp_path.as_posix() + "/")
        assert chat.text == expected.replace("{TMP}", str(tmp_path))


EXPECTED = """\
Design chat: model m, library {TMP}.
Type /help for the commands.

Welcome! I can help you build:
  1. An FSM (Finite State Machine) for stateful conversations
  2. A Workflow: steps that run existing executables, one after another
  3. An Agent: a task prompt over a built-in agent pattern (no tools)

Describe what you'd like to create.
> a bot that asks a pizza size
Noted. Say 'build it' when you're ready.
> build it
Build complete!

Here is the FSM I built:

=== FSM Builder Status ===
Name: Bot
Description: A bot
Initial state: ask
States (2):
  - ask [INITIAL]: ask state
    extraction: Extract size...
    response: Reply in ask...
    collects: size
    -> done: go
  - done [TERMINAL]: done state

Validation: passed (no errors)

This is version 1. Say what to change, or use /show, /check, /try and /save.

2 suggestions:
1. [warning] State 'ask' asks for data and then moves on without it (ask): state 'ask' declares required_context_keys but every edge out of it is unconditional: it moves on without the data
2. [warning] State 'done' says nothing (done): state 'done' has no response_instructions: the bot says nothing there
/fix N or /fix all applies them.
> Ask which size the customer wants
Version 2 is the draft now. done
2 warning(s); /check lists them.

The suggestions are the same as before (/suggest lists them).
> /undo
Back to version 1.
> /fix all
Fixing 2 suggestions: (1) State 'ask' asks for data and then moves on without it; (2) State 'done' says nothing.
Version 2 is the draft now. done
2 warning(s); /check lists them.
Checks after the fix: 0 errors, 2 warnings.
Still open: (1) State 'ask' asks for data and then moves on without it; (2) State 'done' says nothing.
> /try hello | large
The fsm try ran.
> /save pizza
Saved the fsm as 'pizza' ({TMP}/fsms/pizza.json).
The library noted 2 warnings:
- state 'ask' declares required_context_keys but every edge out of it is unconditional: it moves on without the data
- state 'done' has no response_instructions: the bot says nothing there
> /quit"""


# --------------------------------------------------------------------------- (h) planted mutants


class TestMutants:
    def test_mutant_a_blank_line_is_sent_to_the_model(self, monkeypatch):
        """A blank line must be skipped: sending it costs a model call."""
        session, llm = _fsm_session()
        Chat(session, BUILD)
        calls = llm.calls
        Chat(session, ["", "  "])
        assert llm.calls == calls

    def test_mutant_quit_does_not_stop_the_loop(self):
        session, _ = _fsm_session()
        chat = Chat(session, ["/quit", "/help"])
        assert "/show" not in chat.text and chat.prompts == 1

    def test_mutant_interrupt_returns_zero(self):
        session, _ = _fsm_session()
        assert Chat(session, [KeyboardInterrupt()]).code == 130  # type: ignore[list-item]

    def test_mutant_an_error_ends_the_loop(self):
        session, _ = _fsm_session()
        session.show = lambda: (_ for _ in ()).throw(OSError("x"))  # type: ignore[method-assign]
        chat = Chat(session, ["/show", "/help", "/quit"])
        assert chat.prompts == 3

    def test_mutant_unsaved_notice_when_saved(self, tmp_path):
        session, _ = _fsm_session(library_dir=tmp_path)
        assert Chat(session, [*BUILD, "/save b"], library="x").err == []

    def test_mutant_force_flag_is_dropped(self, tmp_path):
        shutil.copy(GREETING_FSM, _library(tmp_path, g="pizza") / "fsms" / "g.json")
        session = _session(CountingLLM(), library_dir=tmp_path)
        Chat(session, ["/load g", "/save! copy"], library=str(tmp_path))
        assert (tmp_path / "fsms" / "copy.json").is_file()

    def test_mutant_save_forces_when_it_should_not(self, tmp_path):
        shutil.copy(GREETING_FSM, _library(tmp_path, g="pizza") / "fsms" / "g.json")
        session = _session(CountingLLM(), library_dir=tmp_path)
        Chat(session, ["/load g", "/save copy"], library=str(tmp_path))
        assert not (tmp_path / "fsms" / "copy.json").exists()

    def test_mutant_overwrite_is_not_passed(self, tmp_path):
        _library(tmp_path, pizza="pizza")
        session, _ = _fsm_session(library_dir=tmp_path)
        chat = Chat(session, [*BUILD, "/save pizza"], library="x", overwrite=False)
        assert "already exists" in chat.text

    def test_mutant_control_characters_pass_through(self):
        session = _session(CountingLLM(replies=["\x1b[31mred"]))
        session.start()
        chat = Chat(session, ["hello"])
        assert not any("\x1b" in x for x in chat.out)

    def test_mutant_a_usage_error_still_calls_the_session(self):
        session, _ = _fsm_session()
        seen: list[Any] = []
        session.goto = lambda n: seen.append(n)  # type: ignore[method-assign]
        Chat(session, ["/goto x"])
        assert seen == []

    def test_mutant_help_misses_a_command(self):
        session, _ = _fsm_session()
        text = Chat(session, ["/help"]).text
        assert all(usage in text for _, usage, _ in COMMANDS)

    def test_mutant_suggestions_are_listed_after_a_no_change(self):
        session, _ = _hollow_session(_ops(say("Ask")))
        chat = Chat(session, [*BUILD, "/quit"])
        assert chat.text.count("suggestions:") == 1

    def test_mutant_the_notice_goes_to_the_normal_channel(self):
        session, _ = _fsm_session()
        chat = Chat(session, BUILD)
        assert "Unsaved draft" not in chat.text

    def test_mutant_module_has_no_other_writer(self):
        source = Path(chat_module.__file__).read_text("utf-8")
        for word in (
            "open(",
            "write_text",
            "write_bytes",
            "save_fsm",
            "save_executable",
        ):
            assert word not in source
