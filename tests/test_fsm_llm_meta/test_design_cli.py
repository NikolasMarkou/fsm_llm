"""Tests for the ``fsm-llm-design`` command (``fsm_llm_design.cli``).

The command line over a scripted model and piped stdin (the ``_Cli`` pattern of ``test_meta_cli.py``,
with ``design_cli.DesignSession`` replaced by a factory that injects the scripted interface). The rows
hold the entry from these sides:

(a) usage errors (exit 2): a flag of the one-shot build is no flag here, a bad ``--type``;
(b) the chat with no mode flag: the exit codes, a missing env file, the role flags;
(c) ``--edit NAME``: a missing or refused name exits 1 before any model call, a document with
    errors opens and ``/save`` asks for ``/save!``;
(d) ``MetaBuilderAgent.start(artifact_type=)``, the small addition the chat needs;
(e) planted mutants: every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

import io
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.meta.builder import MetaBuilderAgent
from fsm_llm.meta.definitions import MetaBuilderConfig
from fsm_llm.meta.exceptions import MetaBuilderError
from fsm_llm_design import DesignSession
from fsm_llm_design import cli as design_cli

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
    """Runs ``design_cli.main`` against a scripted model and piped stdin."""

    def __init__(
        self, monkeypatch, capsys, llm: ScriptedMetaLLM, stdin: str = ""
    ) -> None:
        self.llm, self.capsys = llm, capsys
        real = DesignSession

        def factory(**kwargs: Any) -> DesignSession:
            return real(llm_interface=llm, **kwargs)

        monkeypatch.setattr(design_cli, "DesignSession", factory)
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))

    def __call__(self, *argv: str, model: bool = True) -> tuple[int, str, str]:
        args = ["--model", _MODEL, *argv] if model else list(argv)
        code = design_cli.main(args)
        captured = self.capsys.readouterr()
        return code, captured.out, captured.err


@pytest.fixture
def chat(monkeypatch, capsys):
    def make(llm: ScriptedMetaLLM | None = None, stdin: str = "") -> _Chat:
        return _Chat(monkeypatch, capsys, llm or CountingLLM(), stdin)

    return make


def _usage_exit(capsys, *argv: str) -> str:
    with pytest.raises(SystemExit) as info:
        design_cli.main(["--model", _MODEL, *argv])
    assert info.value.code == 2
    return capsys.readouterr().err


# --------------------------------------------------------------------------- (a) usage errors


class TestUsageErrors:
    def test_a_bad_type_is_still_refused_by_argparse(self, capsys):
        assert "invalid choice" in _usage_exit(capsys, "--type", "robot")

    def test_a_flag_of_the_one_shot_build_is_a_usage_error(self, capsys):
        err = _usage_exit(capsys, "--request", "x")
        assert "unrecognized arguments: --request x" in err


# --------------------------------------------------------------------------- (b) the chat


class TestChat:
    def test_a_missing_env_file_exits_one(self, chat, tmp_path):
        code, out, err = chat(CountingLLM())("--env-file", str(tmp_path / "no"))
        assert code == 1 and out == "" and "fsm-llm-design: error:" in err

    def test_a_bad_role_file_is_refused_before_any_model_call(self, chat, tmp_path):
        llm = ScriptedMetaLLM()
        code, _, err = chat(llm)("--role-catalog", str(tmp_path / "no.json"))

        assert code == 1 and "--role-catalog:" in err and llm.requests == []


class TestRoleFlags:
    """The design session gets the same facts as a one-shot build: the flags are the
    operator's, the session never takes them from a reply."""

    @pytest.fixture
    def sessions(self, monkeypatch):
        seen: list[dict[str, Any]] = []
        llm = ScriptedMetaLLM()

        def factory(**kwargs: Any) -> DesignSession:
            seen.append(kwargs)
            return DesignSession(llm_interface=llm, **kwargs)

        monkeypatch.setattr(design_cli, "DesignSession", factory)
        monkeypatch.setattr(sys, "stdin", io.StringIO("/quit\n"))
        return seen

    def test_no_flag_gives_no_facts_and_allow_roles_gives_facts_with_no_connection(
        self, sessions
    ):
        assert design_cli.main(["--model", _MODEL]) == 0
        assert design_cli.main(["--model", _MODEL, "--allow-roles"]) == 0
        off, on = sessions
        assert off["roles"] is None
        assert on["roles"] == RoleFacts.allow_list()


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
        assert err == "fsm-llm-design: error: There is no 'nope' in the library.\n"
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


# --------------------------------------------------------------------------- (d) small additions


class TestAdditions:
    def test_the_agent_start_refuses_an_unknown_type_and_stays_unstarted(self):
        agent = MetaBuilderAgent(
            MetaBuilderConfig(model="m"), llm_interface=CountingLLM()
        )
        with pytest.raises(MetaBuilderError, match="Unknown artifact type"):
            agent.start(artifact_type="robot")
        assert "Welcome" in agent.start()  # nothing was started: a retry works


# --------------------------------------------------------------------------- (e) planted mutants


class TestMutants:
    def test_mutant_a_failed_load_still_opens_the_chat(self, chat, tmp_path):
        code, out, _ = chat(CountingLLM(), "/help\n")(
            "--edit", "zzz", "--library", str(tmp_path)
        )
        assert code == 1 and "Design chat" not in out
