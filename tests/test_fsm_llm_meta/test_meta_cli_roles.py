"""``fsm-llm-meta --allow-roles`` and ``--role-catalog FILE`` (plan 32019baf, step 30, D-018, D-019).

The operator turns role authoring on with a flag; a reply or a request can never do it. The rows:
the flags parse and a role file is read once (names only); a bad file is ONE stderr line, exit 1,
no traceback and none of its content; ``--role-catalog`` implies ``--allow-roles``; a one-shot build
writes roles only when enabled (and a scripted reply that holds roles is ignored when it is not);
``--strict`` fails on a role warning. The scripted model is the one of ``test_meta_cli.py``.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.meta import cli as meta_cli
from fsm_llm.meta.builder import MetaBuilderAgent
from tests.test_fsm_llm_meta.conftest import ScriptedMetaLLM

_MODEL = "test/model"
_SECRET = "sk-live-0123456789abcdefghijklmnop"


def _reply(*, role: bool = True, unused: bool = False, model: str | None = None):
    voice: dict[str, Any] = {"name": "clerk", "persona": "Calm and brief."}
    if model:
        voice["model"] = model
    roles = [voice]
    if unused:
        roles.append({"name": "ghost", "persona": "Nobody wears me."})
    states = [
        {
            "state_id": "ask",
            "description": "Ask",
            "purpose": "Ask the name",
            "extraction_instructions": "Extract the name as 'patient'",
            "response_instructions": "Ask for the name",
            "required_context_keys": ["patient"],
        },
        {
            "state_id": "done",
            "description": "Close",
            "purpose": "Close",
            "response_instructions": "Confirm",
        },
    ]
    if role:
        states[0]["role"] = "clerk"
    return json.dumps(
        {
            "name": "Bot",
            "description": "A bot",
            "roles": roles,
            "states": states,
            "transitions": [
                {
                    "from_state": "ask",
                    "target_state": "done",
                    "description": "Name known",
                    "when": {"key": "patient", "op": "exists", "value": ""},
                }
            ],
        }
    )


def _file(tmp_path: Path, doc: Any = None, *, text: str | None = None) -> Path:
    path = tmp_path / "roles.json"
    if text is None:
        text = json.dumps(
            doc
            if doc is not None
            else {
                "connections": {
                    "fast": {"model": "ollama_chat/secret-model-id"},
                    "strong": {"model": "openai/gpt-4o"},
                }
            }
        )
    path.write_text(text, encoding="utf-8")
    return path


class _Cli:
    def __init__(self, monkeypatch, capsys, llm: ScriptedMetaLLM, stdin: str = ""):
        self.llm, self.capsys, self.agents = llm, capsys, []
        real = MetaBuilderAgent
        rig = self

        def factory(config=None, **kwargs):
            agent = real(config=config, llm_interface=llm, **kwargs)
            rig.agents.append((agent, kwargs))
            return agent

        monkeypatch.setattr(meta_cli, "MetaBuilderAgent", factory)
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))

    def __call__(self, *argv: str) -> tuple[int, str, str]:
        code = meta_cli.main(["--model", _MODEL, *argv])
        out = self.capsys.readouterr()
        return code, out.out, out.err


@pytest.fixture
def cli(monkeypatch, capsys):
    def make(llm: ScriptedMetaLLM, stdin: str = "") -> _Cli:
        return _Cli(monkeypatch, capsys, llm, stdin)

    return make


_ONE_SHOT = ("--request", "a bot", "--type", "fsm", "--json")


def _roles_of(out: str) -> Any:
    return json.loads(out)["artifact"].get("roles")


class TestBadFile:
    def test_the_chat_refuses_it_before_any_model_call(self, cli, tmp_path):
        llm = ScriptedMetaLLM()
        code, _, err = cli(llm)("--chat", "--role-catalog", str(tmp_path / "no.json"))

        assert code == 1 and "--role-catalog:" in err and llm.requests == []

    def test_a_bad_file_is_refused_before_the_first_model_call(self, cli, tmp_path):
        llm = ScriptedMetaLLM(builds=[_reply()])
        cli(llm)(*_ONE_SHOT, "--role-catalog", str(tmp_path / "no.json"))

        assert llm.requests == []


class TestOneShotBuild:
    def test_disabled_the_same_reply_builds_without_roles_and_the_agent_gets_none(
        self, cli
    ):
        c = cli(ScriptedMetaLLM(builds=[_reply()]))
        code, out, _ = c(*_ONE_SHOT)

        assert code == 0
        doc = json.loads(out)["artifact"]
        assert "roles" not in doc and "role" not in doc["states"]["ask"]
        assert "roles" not in c.agents[0][1]
        assert '"roles"' not in json.dumps(c.llm.build_requests()[0].response_format)

    def test_a_catalog_offers_its_connections_and_refuses_a_name_outside(
        self, cli, tmp_path
    ):
        path = str(_file(tmp_path))
        good = cli(ScriptedMetaLLM(builds=[_reply(model="fast")]))
        code, out, _ = good(*_ONE_SHOT, "--role-catalog", path)
        assert code == 0 and _roles_of(out)["clerk"]["model"] == "fast"
        enum = good.llm.build_requests()[0].response_format["json_schema"]["schema"][
            "properties"
        ]["roles"]["items"]["properties"]["model"]["enum"]
        assert enum == ["fast", "strong"]

        bad = cli(ScriptedMetaLLM(builds=[_reply(model="gpt-4o")]))
        code, out, _ = bad(*_ONE_SHOT, "--role-catalog", path, "--repair-rounds", "0")
        assert code == 1 and json.loads(out)["is_valid"] is False


class TestStrict:
    def test_an_unused_role_warning_fails_strict_and_saves_nothing(self, cli, tmp_path):
        c = cli(ScriptedMetaLLM(builds=[_reply(unused=True)]))
        code, out, err = c(
            *_ONE_SHOT,
            "--allow-roles",
            "--strict",
            "--library",
            str(tmp_path),
            "--name",
            "bot",
        )
        report = json.loads(out)

        assert code == 1 and report["is_valid"] is True and report["saved_to"] is None
        assert report["strict"] == {"enabled": True, "failed": True}
        assert any("ghost" in w for w in report["validation_warnings"])
        assert not (tmp_path / "fsms" / "bot.json").exists()
        assert "--strict" in err


class TestChat:
    """``--chat`` and ``--edit`` give the design session the same facts as a one-shot build
    (plan 32019baf, step 31): the flags are the operator's, the session never takes them from a
    reply."""

    @pytest.fixture
    def sessions(self, monkeypatch):
        from fsm_llm.meta.design import DesignSession

        seen: list[dict[str, Any]] = []
        llm = ScriptedMetaLLM()

        def factory(**kwargs: Any) -> DesignSession:
            seen.append(kwargs)
            return DesignSession(llm_interface=llm, **kwargs)

        monkeypatch.setattr(meta_cli, "DesignSession", factory)
        monkeypatch.setattr(sys, "stdin", io.StringIO("/quit\n"))
        return seen
