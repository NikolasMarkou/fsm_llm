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
from fsm_llm.engine.executables import ExecutableRegistry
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

    def test_without_a_directory_the_one_line_refusal_stays(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        assert self._run(monkeypatch, "--fsm", self._fsm(tmp_path)) == 1
        out, err = capsys.readouterr()
        assert out == "" and len(err.strip().splitlines()) == 1
        assert err.startswith("Error: this FSM has a 'call' state ('run')")
