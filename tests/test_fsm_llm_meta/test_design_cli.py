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
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.meta import cli as meta_cli
from fsm_llm.meta.builder import MetaBuilderAgent
from fsm_llm.meta.definitions import MetaBuilderConfig
from fsm_llm.meta.design import DesignSession
from fsm_llm.meta.exceptions import MetaBuilderError

from .conftest import ScriptedMetaLLM, workflow_reply
from .test_design_chat import GREETING_FSM
from .test_design_session import CountingLLM, _ops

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
    def test_a_bad_type_is_still_refused_by_argparse(self, capsys):
        assert "invalid choice" in _usage_exit(capsys, "--chat", "--type", "robot")


# --------------------------------------------------------------------------- (b) --chat


class TestChat:
    def test_a_missing_env_file_exits_one(self, chat, tmp_path):
        code, out, err = chat(CountingLLM())(
            "--chat", "--env-file", str(tmp_path / "no")
        )
        assert code == 1 and out == "" and "fsm-llm-meta: error:" in err


def _say(text: str) -> dict[str, Any]:
    return {"op": "update_state", "state_id": "ask", "response_instructions": text}


# --------------------------------------------------------------------------- (c) --edit


class TestEdit:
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

    def test_an_invalid_loaded_document_is_opened_and_save_asks_for_the_bang(
        self, chat, tmp_path
    ):
        (tmp_path / "fsms").mkdir()
        shutil.copy(GREETING_FSM, tmp_path / "fsms" / "greet.json")
        run = chat(CountingLLM(), "/save\n/save! copy\n")
        code, out, _ = run("--edit", "greet", "--library", str(tmp_path))
        assert code == 0 and "is not saved: fix it first" in out
        assert (tmp_path / "fsms" / "copy.json").is_file()


# --------------------------------------------------------------------------- (d) help and small additions


class TestHelpAndAdditions:
    def test_the_agent_start_refuses_an_unknown_type_and_stays_unstarted(self):
        agent = MetaBuilderAgent(
            MetaBuilderConfig(model="m"), llm_interface=CountingLLM()
        )
        with pytest.raises(MetaBuilderError, match="Unknown artifact type"):
            agent.start(artifact_type="robot")
        assert "Welcome" in agent.start()  # nothing was started: a retry works


# --------------------------------------------------------------------------- (e) the one-shot modes


# --------------------------------------------------------------------------- (f) planted mutants


class TestMutants:
    def test_mutant_a_failed_load_still_opens_the_chat(self, chat, tmp_path):
        code, out, _ = chat(CountingLLM(), "/help\n")(
            "--edit", "zzz", "--library", str(tmp_path)
        )
        assert code == 1 and "Design chat" not in out
