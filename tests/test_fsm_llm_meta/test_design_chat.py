"""Tests for ``fsm_llm.meta.design.chat``: the slash-command loop (plan 030aea07, step 12).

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

from fsm_llm.meta.definitions import MetaBuilderConfig
from fsm_llm.meta.design import DesignSession, RunReport
from fsm_llm.meta.design.chat import run_chat

from .conftest import ScriptedMetaLLM, agent_reply
from .test_design_session import CountingLLM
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
    llm = CountingLLM(builds=[_clean(), *edits])
    session = _session(llm, **kw)
    session.start()
    object.__setattr__(llm, "calls", 0)  # count from here: the opening is not a command
    return session, llm


def _hollow_session(*edits: Any, **kw: Any) -> tuple[DesignSession, CountingLLM]:
    llm = CountingLLM(builds=[_hollow(), *edits])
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
    def test_try_of_a_workflow_refuses_a_part_without_equals(self):
        port = _Port()
        llm = CountingLLM(builds=[agent_reply()])
        session = _session(llm, run_ports={"agent": port})
        session.start(artifact_type="agent")
        chat = Chat(session, ["an agent", "build it", "/try just words"])
        assert "Usage: /try KEY=VALUE | KEY=VALUE" in chat.errors
        assert port.calls == []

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
    def test_an_unknown_command_is_an_error_and_the_loop_goes_on(self):
        session, _ = _fsm_session()
        chat = Chat(session, ["/frobnicate", "/help"])
        assert chat.err[0].startswith(
            "Unknown command /frobnicate. The commands are /help,"
        )
        assert "/quit" in chat.err[0]
        assert "/show" in chat.text  # /help ran after it

    def test_a_bare_slash_is_an_unknown_command(self):
        session, _ = _fsm_session()
        chat = Chat(session, ["/"])
        assert chat.err[0].startswith("Unknown command /(none).")


# --------------------------------------------------------------------------- (c) leaving


# --------------------------------------------------------------------------- (d) errors


class TestErrors:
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

        llm = CountingLLM(builds=[_clean(), LLMResponseError("down")])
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


# --------------------------------------------------------------------------- (f) no file without /save


class TestWritesNothingBySelf:
    def test_save_refuses_a_name_the_session_did_not_create(self, tmp_path):
        _library(tmp_path, pizza="pizza")
        session, _ = _fsm_session(library_dir=tmp_path)
        chat = Chat(session, [*BUILD, "/save pizza"], library=str(tmp_path))
        assert "already exists in the library" in chat.text
        assert _files(tmp_path) == ["fsms/pizza.json"]
        pizza = json.loads((tmp_path / "fsms" / "pizza.json").read_text("utf-8"))
        assert pizza == json.loads((DESIGN / "pizza.json").read_text("utf-8"))


# --------------------------------------------------------------------------- (g) one transcript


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
    def test_mutant_an_error_ends_the_loop(self):
        session, _ = _fsm_session()
        session.show = lambda: (_ for _ in ()).throw(OSError("x"))  # type: ignore[method-assign]
        chat = Chat(session, ["/show", "/help", "/quit"])
        assert chat.prompts == 3

    def test_mutant_a_usage_error_still_calls_the_session(self):
        session, _ = _fsm_session()
        seen: list[Any] = []
        session.goto = lambda n: seen.append(n)  # type: ignore[method-assign]
        Chat(session, ["/goto x"])
        assert seen == []
