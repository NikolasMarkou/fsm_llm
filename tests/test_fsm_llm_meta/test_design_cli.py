"""Tests for ``fsm-llm-meta --chat`` and ``--edit NAME`` (plan 030aea07, step 12).

The command line over a scripted model and piped stdin (the ``_Cli`` pattern of ``test_meta_cli.py``,
with ``meta_cli.DesignSession`` replaced by a factory that injects the scripted interface). The rows
hold the entry from these sides:

(a) usage errors (exit 2): the one-shot flags do not combine with the chat, ``--edit`` needs a library;
(b) ``--chat``: a piped session end to end, the library written only by ``/save``, the type hint, the
    exit codes (0 after ``/quit`` or the end of the input, 130 for Ctrl-C, 1 for no model);
(c) ``--edit NAME``: a saved FSM opens as version 1, a missing or ambiguous name exits 1 before any
    model call, a read-only document opens with its reason, ``--overwrite``;
(d) ``--help`` lists the new flags; ``MetaBuilderAgent.start(artifact_type=)`` and
    ``DesignSession.save(overwrite=)`` (the two small additions the chat needs);
(e) the one-shot modes stay as they were: ``_save`` shares the draft checker's policy;
(f) planted mutants: every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents import meta_cli
from fsm_llm.agents.definitions import MetaBuilderConfig
from fsm_llm.agents.exceptions import MetaBuilderError
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.agents.meta_design import DesignSession, ReplyKind

from .conftest import ScriptedMetaLLM, workflow_reply
from .test_design_chat import GREETING_FSM, _files, _library
from .test_design_session import CountingLLM, _ops
from .test_meta_fsm import _clean

ROOT = Path(__file__).resolve().parents[2]
_MODEL = "test/model"
_WORKFLOW = workflow_reply(("a", "reasoning.analytical", "input"), name="Flow")


def _say_start(text: str) -> str:
    return _ops(
        {"op": "update_state", "state_id": "start", "response_instructions": text}
    )


class _Chat:
    """Runs ``meta_cli.main`` with a chat flag against a scripted model and piped stdin."""

    def __init__(
        self, monkeypatch, capsys, llm: ScriptedMetaLLM, stdin: str = ""
    ) -> None:
        self.llm, self.capsys = llm, capsys
        real = DesignSession

        def factory(**kwargs: Any) -> DesignSession:
            return real(llm_interface=llm, **kwargs)

        monkeypatch.setattr(meta_cli, "DesignSession", factory)
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))

    def __call__(self, *argv: str, model: bool = True) -> tuple[int, str, str]:
        args = ["--model", _MODEL, *argv] if model else list(argv)
        code = meta_cli.main(args)
        captured = self.capsys.readouterr()
        return code, captured.out, captured.err


@pytest.fixture
def chat(monkeypatch, capsys):
    def make(llm: ScriptedMetaLLM | None = None, stdin: str = "") -> _Chat:
        return _Chat(monkeypatch, capsys, llm or CountingLLM(), stdin)

    return make


def _usage_exit(capsys, *argv: str) -> str:
    with pytest.raises(SystemExit) as info:
        meta_cli.main(["--model", _MODEL, *argv])
    assert info.value.code == 2
    return capsys.readouterr().err


# --------------------------------------------------------------------------- (a) usage errors


class TestUsageErrors:
    @pytest.mark.parametrize(
        ("flags", "named"),
        [
            (["--request", "x"], "--request"),
            (["--json"], "--json"),
            (["--output", "o.json"], "--output"),
            (["--strict"], "--strict"),
            (["--library", "d", "--name", "n"], "--name"),
        ],
    )
    def test_the_chat_does_not_combine_with_a_one_shot_flag(
        self, capsys, tmp_path, flags, named
    ):
        flags = [str(tmp_path) if f == "d" else f for f in flags]
        err = _usage_exit(capsys, "--chat", *flags)
        assert f"--chat and --edit do not combine with {named}" in err

    def test_edit_does_not_combine_with_a_one_shot_flag_either(self, capsys, tmp_path):
        err = _usage_exit(
            capsys, "--edit", "x", "--library", str(tmp_path), "--request", "r"
        )
        assert "do not combine with --request" in err

    def test_edit_needs_a_library(self, capsys):
        assert "--edit needs --library" in _usage_exit(capsys, "--edit", "pizza")

    def test_edit_needs_a_name(self, capsys, tmp_path):
        err = _usage_exit(capsys, "--edit", " ", "--library", str(tmp_path))
        assert "--edit needs a name" in err

    def test_overwrite_still_needs_a_library_in_the_chat(self, capsys):
        assert "--overwrite needs --library" in _usage_exit(
            capsys, "--chat", "--overwrite"
        )

    def test_the_one_shot_rules_are_unchanged_without_the_chat(self, capsys, tmp_path):
        assert "--type needs --request" in _usage_exit(capsys, "--type", "fsm")
        assert "--library and --name go together" in _usage_exit(
            capsys, "--library", str(tmp_path)
        )

    def test_a_bad_type_is_still_refused_by_argparse(self, capsys):
        assert "invalid choice" in _usage_exit(capsys, "--chat", "--type", "robot")


# --------------------------------------------------------------------------- (b) --chat


class TestChat:
    def test_a_piped_session_builds_edits_and_saves(self, chat, tmp_path):
        llm = CountingLLM(
            intents=["fsm"], builds=[_clean(), _ops(_say("Ask which size you want"))]
        )
        run = chat(
            llm,
            "a bot that asks a size\nbuild it\nAsk which size you want\n/save bot\n/quit\n",
        )
        code, out, err = run("--chat", "--library", str(tmp_path))
        assert (code, err) == (0, "")
        assert out.startswith(f"Design chat: model {_MODEL}, library {tmp_path}.")
        assert "> a bot that asks a size" in out  # the piped line is echoed
        assert "Version 2 is the draft now." in out
        assert f"Saved the fsm as 'bot' ({tmp_path.as_posix()}/fsms/bot.json)." in out
        saved = json.loads((tmp_path / "fsms" / "bot.json").read_text("utf-8"))
        assert (
            saved["states"]["ask"]["response_instructions"] == "Ask which size you want"
        )

    def test_a_terminal_chat_prints_the_stage_of_each_call_to_stderr(
        self, chat, monkeypatch
    ):
        class Terminal(io.StringIO):
            def isatty(self) -> bool:
                return True

        llm = CountingLLM(
            intents=["fsm"], builds=[_clean(), _ops(_say_start("Ask which size"))]
        )
        run = chat(llm)
        monkeypatch.setattr(
            sys, "stdin", Terminal("a bot that asks a size\nbuild it\nAsk which size\n")
        )
        code, out, err = run("--chat")
        assert code == 0
        lines = [e for e in err.splitlines() if e.startswith("  ...")]
        words = [e.split("...", 1)[1].split(",")[0].strip() for e in lines]
        assert "Building the draft" in words and "Writing the change" in words
        assert "Checking the draft" in words
        assert not any(
            e.startswith("  ...") for e in out.splitlines()
        )  # stdout is clean

    def test_a_piped_chat_prints_no_stage_line(self, chat):
        llm = CountingLLM(intents=["fsm"], builds=[_clean()])
        code, _, err = chat(llm, "a bot\nbuild it\n/quit\n")("--chat")
        assert code == 0
        assert (
            "  ..." not in err and "Working" not in err
        )  # a transcript is deterministic

    def test_the_end_of_the_input_exits_zero_and_notes_an_unsaved_draft(self, chat):
        run = chat(CountingLLM(intents=["fsm"], builds=[_clean()]), "x\nbuild it\n")
        code, out, err = run("--chat")
        assert code == 0
        assert err == "Unsaved draft (version 1): use /save NAME\n"
        assert "no library" in out

    def test_without_save_nothing_is_written(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        before = _files(tmp_path)
        llm = CountingLLM(intents=["fsm"], builds=[_clean()])
        run = chat(llm, "x\nbuild it\n/show\n/check\n/list\n/quit\n")
        assert run("--chat", "--library", str(tmp_path))[0] == 0
        assert _files(tmp_path) == before

    def test_a_chat_with_no_library_cannot_save(self, chat):
        run = chat(
            CountingLLM(intents=["fsm"], builds=[_clean()]), "x\nbuild it\n/save b\n"
        )
        code, out, _ = run("--chat")
        assert code == 0 and "There is no library to save into" in out

    def test_ctrl_c_exits_130_with_a_notice(self, chat, monkeypatch):
        class Interrupting(io.StringIO):
            def readline(self, *a: Any) -> str:
                raise KeyboardInterrupt

        run = chat(CountingLLM())
        monkeypatch.setattr(sys, "stdin", Interrupting())
        code, _, err = run("--chat")
        assert code == 130 and "Interrupted." in err

    def test_no_model_exits_one_before_any_prompt(self, chat, monkeypatch):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        run = chat(CountingLLM())
        code, out, err = run("--chat", model=False)
        assert code == 1 and out == ""
        assert err.startswith("fsm-llm-meta: error:") and "LLM_MODEL" in err

    def test_a_missing_env_file_exits_one(self, chat, tmp_path):
        code, out, err = chat(CountingLLM())(
            "--chat", "--env-file", str(tmp_path / "no")
        )
        assert code == 1 and out == "" and "fsm-llm-meta: error:" in err

    def test_the_type_flag_fixes_the_first_build(self, chat, tmp_path):
        llm = CountingLLM(intents=["fsm"], builds=[_WORKFLOW])
        run = chat(llm, "a flow\nbuild it\n/save w\n")
        code, _, _ = run("--chat", "--type", "workflow", "--library", str(tmp_path))
        assert code == 0
        assert (tmp_path / "executables" / "w.json").is_file()
        assert not (tmp_path / "fsms").exists()

    def test_without_the_type_flag_the_builder_chooses(self, chat, tmp_path):
        llm = CountingLLM(intents=["fsm"], builds=[_clean()])
        run = chat(llm, "a bot\nbuild it\n/save w\n")
        run("--chat", "--library", str(tmp_path))
        assert (tmp_path / "fsms" / "w.json").is_file()

    def test_executables_and_allow_executable_reach_the_session(
        self, chat, tmp_path, monkeypatch
    ):
        seen: dict[str, Any] = {}
        real = DesignSession

        def spy(**kw: Any) -> DesignSession:
            seen.update(kw)
            return real(llm_interface=CountingLLM(), **kw)

        monkeypatch.setattr(meta_cli, "DesignSession", spy)
        monkeypatch.setattr(sys, "stdin", io.StringIO(""))
        code = meta_cli.main(
            [
                "--model", _MODEL, "--chat", "--allow-executable",
                "reasoning.analytical", "--library", str(tmp_path),
                "--max-turns", "9", "--repair-rounds", "1",
            ]
        )  # fmt: skip
        assert code == 0
        assert seen["allow_executables"] == ["reasoning.analytical"]
        assert seen["library_dir"] == str(tmp_path)
        assert seen["config"].max_turns == 9 and seen["config"].max_repair_rounds == 1
        assert seen["config"].model == _MODEL

    def test_a_bad_executables_directory_exits_one(self, chat, tmp_path):
        code, _, err = chat(CountingLLM())(
            "--chat", "--executables", str(tmp_path / "x")
        )
        assert code == 1 and "fsm-llm-meta: error:" in err


def _say(text: str) -> dict[str, Any]:
    return {"op": "update_state", "state_id": "ask", "response_instructions": text}


# --------------------------------------------------------------------------- (c) --edit


class TestEdit:
    def test_a_saved_fsm_opens_as_version_one_and_is_changed_and_saved(
        self, chat, tmp_path
    ):
        _library(tmp_path, pizza="pizza")
        llm = CountingLLM(builds=[_say_start("Hi! Which pizza size do you want?")])
        run = chat(llm, "Make the greeting friendlier\n/diff\n/save\n/quit\n")
        code, out, err = run("--edit", "pizza", "--library", str(tmp_path))
        assert (code, err) == (0, "")
        assert "Loaded the fsm 'pizza' as version 1." in out
        assert "Version 2 is the draft now." in out
        assert "Version 1 to version 2:" in out
        assert "Saved the fsm as 'pizza'" in out  # the loaded name is the session's own
        saved = json.loads((tmp_path / "fsms" / "pizza.json").read_text("utf-8"))
        assert saved["states"]["start"]["response_instructions"].startswith("Hi!")
        assert len(llm.requests) == 1  # one op-lane call, nothing for the load

    def test_the_opened_entry_is_not_an_unsaved_draft(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        code, _, err = chat(CountingLLM(), "/show\n")(
            "--edit", "pizza", "--library", str(tmp_path)
        )
        assert (code, err) == (0, "")

    def test_a_missing_name_exits_one_before_any_model_call_or_prompt(
        self, chat, tmp_path
    ):
        llm = CountingLLM()
        code, out, err = chat(llm, "hello\n")(
            "--edit", "nope", "--library", str(tmp_path)
        )
        assert code == 1 and out == ""
        assert err == "fsm-llm-meta: error: There is no 'nope' in the library.\n"
        assert llm.calls == 0 and llm.requests == []

    def test_a_name_the_library_refuses_exits_one(self, chat, tmp_path):
        code, out, err = chat(CountingLLM())(
            "--edit", "../x", "--library", str(tmp_path)
        )
        assert code == 1 and out == "" and "Cannot load" in err

    def test_a_name_in_both_folders_needs_the_type(self, chat, tmp_path):
        _library(tmp_path, dup="pizza")
        _library(tmp_path, dup="wf")
        code, out, err = chat(CountingLLM())(
            "--edit", "dup", "--library", str(tmp_path)
        )
        assert code == 1 and "more than one 'dup' (fsm and workflow)" in err
        run = chat(CountingLLM(), "")
        code, out, err = run(
            "--edit", "dup", "--type", "workflow", "--library", str(tmp_path)
        )
        assert code == 0 and "Loaded the workflow 'dup' as version 1." in out

    def test_a_read_only_document_opens_with_its_reason(self, chat, tmp_path):
        _library(tmp_path)
        (tmp_path / "fsms").mkdir(parents=True, exist_ok=True)
        shutil.copy(
            ROOT / "examples" / "basic" / "story_time" / "fsm.json",
            tmp_path / "fsms" / "story.json",
        )
        llm = CountingLLM()
        run = chat(llm, "make it longer\n/show\n/quit\n")
        code, out, err = run("--edit", "story", "--library", str(tmp_path))
        assert code == 0 and err == ""
        assert "It is read-only here:" in out
        assert "The change was not applied; the draft is unchanged." in out
        assert llm.requests == []

    def test_an_invalid_loaded_document_is_opened_and_save_asks_for_the_bang(
        self, chat, tmp_path
    ):
        (tmp_path / "fsms").mkdir()
        shutil.copy(GREETING_FSM, tmp_path / "fsms" / "greet.json")
        run = chat(CountingLLM(), "/save\n/save! copy\n")
        code, out, _ = run("--edit", "greet", "--library", str(tmp_path))
        assert code == 0 and "is not saved: fix it first" in out
        assert (tmp_path / "fsms" / "copy.json").is_file()

    def test_overwrite_lets_save_replace_another_existing_name(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza", appt="appt")
        run = chat(CountingLLM(), "/save appt\n")
        code, out, _ = run("--edit", "pizza", "--library", str(tmp_path))
        assert code == 0 and "already exists in the library" in out
        run = chat(CountingLLM(), "/save appt\n")
        code, out, _ = run("--edit", "pizza", "--library", str(tmp_path), "--overwrite")
        assert "Saved the fsm as 'appt'" in out
        appt = json.loads((tmp_path / "fsms" / "appt.json").read_text("utf-8"))
        assert appt == json.loads((tmp_path / "fsms" / "pizza.json").read_text("utf-8"))

    def test_edit_implies_the_chat(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        _, out, _ = chat(CountingLLM())("--edit", "pizza", "--library", str(tmp_path))
        assert out.startswith("Design chat:")


# --------------------------------------------------------------------------- (d) help and small additions


class TestHelpAndAdditions:
    def test_help_lists_the_new_flags_and_the_epilog(self, capsys):
        with pytest.raises(SystemExit) as info:
            meta_cli.main(["--help"])
        assert info.value.code == 0
        text = capsys.readouterr().out
        for word in ("--chat", "--edit NAME", "design chat", "/help", "/save"):
            assert word in text
        assert "--request TEXT" in text  # the old flags are still listed

    def test_the_agent_start_fixes_the_type(self):
        llm = CountingLLM(intents=["fsm"], builds=[_WORKFLOW])
        agent = MetaBuilderAgent(MetaBuilderConfig(model="m"), llm_interface=llm)
        agent.start(artifact_type="workflow")
        agent.send("a flow")
        agent.send("build it")
        assert agent.get_result().artifact_type.value == "workflow"

    def test_the_agent_start_refuses_an_unknown_type_and_stays_unstarted(self):
        agent = MetaBuilderAgent(
            MetaBuilderConfig(model="m"), llm_interface=CountingLLM()
        )
        with pytest.raises(MetaBuilderError, match="Unknown artifact type"):
            agent.start(artifact_type="robot")
        assert "Welcome" in agent.start()  # nothing was started: a retry works

    def test_the_session_save_overwrite_replaces_a_name_it_did_not_create(
        self, tmp_path
    ):
        _library(tmp_path, pizza="pizza")
        session = DesignSession(
            CountingLLM(intents=["fsm"], builds=[_clean()]),
            config=MetaBuilderConfig(model="m", max_repair_rounds=0),
            library_dir=tmp_path,
        )
        session.start("x")
        session.send("build it")
        assert session.save("pizza").kind is ReplyKind.REFUSED
        assert session.save("pizza", overwrite=True).kind is ReplyKind.COMMAND


# --------------------------------------------------------------------------- (e) the one-shot modes


class TestOneShotUnchanged:
    def test_save_takes_its_policy_from_the_draft_checkers_construction(
        self, chat, tmp_path, monkeypatch
    ):
        seen: list[tuple[Any, ...]] = []
        real = meta_cli.save_policy

        def spy(kind, registry=None, only=(), adapter=None):
            seen.append((kind, tuple(only)))
            return real(kind, registry, only, adapter)

        monkeypatch.setattr(meta_cli, "save_policy", spy)
        monkeypatch.setattr(sys, "stdin", io.StringIO(""))
        real_agent = MetaBuilderAgent
        llm = ScriptedMetaLLM(builds=[_WORKFLOW])
        monkeypatch.setattr(
            meta_cli,
            "MetaBuilderAgent",
            lambda config=None, **kw: real_agent(
                config=config, llm_interface=llm, **kw
            ),
        )
        code = meta_cli.main(
            [
                "--model", _MODEL, "--request", "r", "--type", "workflow",
                "--library", str(tmp_path), "--name", "w",
                "--allow-executable", "reasoning.analytical",
            ]
        )  # fmt: skip
        assert code == 0 and seen == [("workflow", ("reasoning.analytical",))]
        assert (tmp_path / "executables" / "w.json").is_file()


# --------------------------------------------------------------------------- (f) planted mutants


class TestMutants:
    def test_mutant_chat_with_a_request_is_accepted(self, capsys):
        assert "--request" in _usage_exit(capsys, "--chat", "--request", "x")

    def test_mutant_edit_without_library_reaches_the_model(self, capsys, chat):
        llm = CountingLLM()
        chat(llm)
        _usage_exit(capsys, "--edit", "x")
        assert llm.calls == 0

    def test_mutant_edit_does_not_imply_chat(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza")
        _, out, _ = chat(CountingLLM())("--edit", "pizza", "--library", str(tmp_path))
        assert "Loaded the fsm 'pizza'" in out

    def test_mutant_a_failed_load_still_opens_the_chat(self, chat, tmp_path):
        code, out, _ = chat(CountingLLM(), "/help\n")(
            "--edit", "zzz", "--library", str(tmp_path)
        )
        assert code == 1 and "Design chat" not in out

    def test_mutant_the_type_hint_is_dropped(self, chat, tmp_path):
        llm = CountingLLM(intents=["fsm"], builds=[_WORKFLOW])
        chat(llm, "a flow\nbuild it\n/save w\n")(
            "--chat", "--type", "workflow", "--library", str(tmp_path)
        )
        assert (tmp_path / "executables" / "w.json").is_file()

    def test_mutant_overwrite_flag_is_ignored(self, chat, tmp_path):
        _library(tmp_path, pizza="pizza", appt="appt")
        before = (tmp_path / "fsms" / "appt.json").read_text("utf-8")
        chat(CountingLLM(), "/save appt\n")(
            "--edit", "pizza", "--library", str(tmp_path)
        )
        assert (tmp_path / "fsms" / "appt.json").read_text("utf-8") == before

    def test_mutant_ctrl_c_exits_zero(self, chat, monkeypatch):
        class Interrupting(io.StringIO):
            def readline(self, *a: Any) -> str:
                raise KeyboardInterrupt

        run = chat(CountingLLM())
        monkeypatch.setattr(sys, "stdin", Interrupting())
        assert run("--chat")[0] == 130

    def test_mutant_the_model_is_not_required(self, chat, monkeypatch):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        assert chat(CountingLLM())("--chat", model=False)[0] == 1

    def test_mutant_the_piped_line_is_not_echoed(self, chat):
        _, out, _ = chat(CountingLLM(), "/help\n")("--chat")
        assert "> /help" in out
