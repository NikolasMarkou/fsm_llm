"""``call`` states in a chat (plan b437dce8 step 31, epic item 7.1).

``fsm-llm --fsm FILE --executables DIR`` (and ``--library DIR --name N``) runs a definition with a
``call`` state: the frame runs on the message-free loop and hands the chat back only when it stops
for the user (``engine.api.chat_calls.finish_calls``). Without a directory the one-line refusal
stays. The model is a scripted double; no network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from fsm_llm import API
from fsm_llm.__main__ import main_cli
from fsm_llm.core.fsm_library import save_fsm
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm import spawn_support as spawn


def _quiet_kid() -> dict[str, Any]:
    """A child that needs nobody: two states, then its output."""
    fsm = kc._fsm(
        "Kid",
        "c1",
        kc._state("c1", response_instructions="C1.", transitions=[kc._go("c2")]),
        kc._state("c2", response_instructions="C2.", transitions=[kc._go("c3")]),
        kc._state("c3", set={"result": "child-done"}, response_instructions="C3."),
    )
    return spawn.envelope("kid", fsm, outputs=("result",))


def _asking_kid() -> dict[str, Any]:
    """A child that waits for the user to say ``go``."""
    fsm = kc._fsm(
        "Kid",
        "c1",
        kc._state(
            "c1",
            extraction_instructions="Extract go.",
            required_context_keys=["go"],
            response_instructions="Ask.",
            transitions=[
                kc._go(
                    "c3",
                    conditions=kc._when(
                        "go", {"==": [{"var": "go"}, True]}, "the user said go"
                    ),
                )
            ],
        ),
        kc._state("c3", set={"result": "child-done"}, response_instructions="C3."),
    )
    return spawn.envelope("kid", fsm, outputs=("result",))


def _host() -> dict[str, Any]:
    """``hello`` -> ``run`` (calls ``kid``) -> ``done``, or ``sorry`` on a failed call."""
    status = {"var": "call_result.status"}
    return kc._fsm(
        "Host",
        "hello",
        kc._state("hello", response_instructions="Hello.", transitions=[kc._go("run")]),
        kc._state(
            "run",
            call={"target": "kid", "returns": {"out": "result"}, "on_failure": "sorry"},
            transitions=[
                kc._go(
                    "done",
                    priority=1,
                    conditions=kc._when("call_result", {"==": [status, "ok"]}),
                ),
                kc._go(
                    "sorry",
                    priority=2,
                    conditions=kc._when(
                        "call_result", {"in": [status, ["failed", "aborted"]]}
                    ),
                ),
            ],
        ),
        kc._state("done", response_instructions="Done."),
        kc._state("sorry", response_instructions="Sorry."),
    )


class TestFinishCalls:
    def _chat(self, kid: dict[str, Any]) -> tuple[API, str]:
        registry = ExecutableRegistry()
        registry.add_document(kid)
        api = API.from_definition(
            _host(), llm_interface=spawn.Gated(block=None), targets=registry
        )
        conversation_id, _ = api.start_conversation()
        return api, conversation_id

    def _say(self, api: API, conversation_id: str, message: str) -> str:
        from fsm_llm.engine.api.chat_calls import finish_calls

        return finish_calls(
            api, conversation_id, api.converse(message, conversation_id)
        )

    def test_a_frame_that_needs_nobody_is_through_in_one_message(self) -> None:
        api, cid = self._chat(_quiet_kid())
        self._say(api, cid, "hi")
        assert api.has_conversation_ended(cid)
        assert api.get_current_state(cid) == "done"
        assert api.get_data(cid)["out"] == "child-done"

    def test_converse_alone_would_have_handed_the_chat_to_the_child(self) -> None:
        api, cid = self._chat(_quiet_kid())
        api.converse("hi", cid)
        assert api.get_stack_depth(cid) == 2

    def test_a_frame_that_waits_for_the_user_gets_the_next_message(self) -> None:
        api, cid = self._chat(_asking_kid())
        self._say(api, cid, "hi")
        assert (api.get_stack_depth(cid), api.get_current_state(cid)) == (2, "c1")
        self._say(api, cid, "not yet")
        assert (api.get_stack_depth(cid), api.get_current_state(cid)) == (2, "c1")
        self._say(api, cid, "go")
        assert api.has_conversation_ended(cid)
        assert api.get_data(cid)["out"] == "child-done"

    def test_a_definition_with_no_call_state_costs_nothing(self) -> None:
        from fsm_llm.engine.api.chat_calls import finish_calls

        llm = ScriptedLLM(default_response="r")
        fsm = kc._fsm(
            "Plain",
            "a",
            kc._state("a", response_instructions="A.", transitions=[kc._go("b")]),
            kc._state("b", response_instructions="B."),
        )
        api = API.from_definition(fsm, llm_interface=llm)
        cid, greeting = api.start_conversation()
        calls = len(llm.call_history)
        assert finish_calls(api, cid, greeting) == greeting
        assert len(llm.call_history) == calls
        assert api.get_current_state(cid) == "a"


class TestTheCli:
    @pytest.fixture(autouse=True)
    def _isolated(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from fsm_llm.engine.api import conversation

        monkeypatch.chdir(tmp_path)  # the REPL writes logs/ in the working directory
        monkeypatch.setenv("LLM_MODEL", "scripted")
        llm = spawn.Gated(block=None)
        monkeypatch.setattr(conversation, "LiteLLMInterface", lambda **kwargs: llm)

    def _run(
        self, monkeypatch: pytest.MonkeyPatch, *argv: str, say: tuple[str, ...] = ()
    ) -> int:
        lines = iter(say)

        def typed(prompt: str = "") -> str:
            try:
                return next(lines)
            except StopIteration:
                raise EOFError from None

        monkeypatch.setattr("builtins.input", typed)
        monkeypatch.setattr("sys.argv", ["fsm-llm", *argv])
        with patch("fsm_llm.runner.setup_file_logging"):
            return int(main_cli())

    def _fsm(self, tmp_path: Path) -> str:
        path = tmp_path / "host.json"
        path.write_text(json.dumps(_host()), encoding="utf-8")
        return str(path)

    def _executables(self, folder: Path) -> Path:
        folder.mkdir(parents=True)
        doc = {**_quiet_kid(), "lifecycle": "draft"}
        (folder / "kid.json").write_text(json.dumps(doc), encoding="utf-8")
        return folder

    def test_with_executables_the_call_runs_to_the_callers_last_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        folder = self._executables(tmp_path / "exe")
        code = self._run(
            monkeypatch,
            "--fsm", self._fsm(tmp_path), "--executables", str(folder),
            say=("hi",),
        )  # fmt: skip
        out, err = capsys.readouterr()
        assert code == 0, err
        assert '"out": "child-done"' in out

    def test_with_a_library_name_the_target_comes_from_the_library(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        library = tmp_path / "lib"
        save_fsm(library, "host", _host())
        self._executables(library / "executables")
        code = self._run(
            monkeypatch, "--library", str(library), "--name", "host", say=("hi",)
        )
        out, err = capsys.readouterr()
        assert code == 0, err
        assert '"out": "child-done"' in out

    def test_without_a_directory_the_one_line_refusal_stays(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        assert self._run(monkeypatch, "--fsm", self._fsm(tmp_path)) == 1
        out, err = capsys.readouterr()
        assert out == "" and len(err.strip().splitlines()) == 1
        assert err.startswith("Error: this FSM has a 'call' state ('run')")

    def test_an_executables_directory_that_is_not_there_is_one_line(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        code = self._run(
            monkeypatch,
            "--fsm", self._fsm(tmp_path), "--executables", str(tmp_path / "none"),
        )  # fmt: skip
        err = capsys.readouterr().err
        assert code == 1 and "Traceback" not in err
        assert "Error:" in err
