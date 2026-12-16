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

from fsm_llm.agents import meta_cli
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.core.verify.roles import RoleFacts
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


class TestFlags:
    def test_the_flags_parse_and_default_off(self):
        parser = meta_cli._build_parser()

        off = parser.parse_args([])
        assert off.allow_roles is False and off.role_catalog is None
        on = parser.parse_args(["--allow-roles", "--role-catalog", "r.json"])
        assert on.allow_roles is True and on.role_catalog == Path("r.json")

    def test_no_flag_means_no_facts(self):
        args = meta_cli._build_parser().parse_args([])

        assert meta_cli._role_facts(args) is None

    def test_allow_roles_alone_offers_no_connection(self):
        args = meta_cli._build_parser().parse_args(["--allow-roles"])

        facts = meta_cli._role_facts(args)
        assert isinstance(facts, RoleFacts) and facts.connections == ()

    def test_allow_roles_alone_is_no_host_catalog_so_a_connection_is_not_judged(self):
        """Step 39.9 (C-04): a hand-written FSM whose role names a connection is valid and
        saveable under the flag, as without it; a role file (a host catalog) still judges it."""
        from fsm_llm.agents.meta_design import check_draft

        document = {
            "name": "Bot",
            "description": "A bot",
            "initial_state": "ask",
            "version": "5.0",
            "roles": {"clerk": {"model": "fast"}},
            "states": {
                "ask": {
                    "id": "ask",
                    "description": "Ask",
                    "purpose": "Ask",
                    "response_instructions": "Ask",
                    "role": "clerk",
                    "transitions": [{"target_state": "done", "description": "d"}],
                },
                "done": {
                    "id": "done",
                    "description": "Close",
                    "purpose": "Close",
                    "response_instructions": "Confirm",
                },
            },
        }
        args = meta_cli._build_parser().parse_args(["--allow-roles"])
        facts = meta_cli._role_facts(args)
        assert check_draft("fsm", document, roles=facts).is_valid is True
        assert check_draft("fsm", document, roles=None).is_valid is True
        host = RoleFacts.from_dict({"connections": [], "tools": {}, "approvals": {}})
        assert check_draft("fsm", document, roles=host).is_valid is False

    def test_a_catalog_file_gives_its_names_and_implies_the_first_flag(self, tmp_path):
        args = meta_cli._build_parser().parse_args(
            ["--role-catalog", str(_file(tmp_path))]
        )

        assert args.allow_roles is False  # the flag is not needed
        facts = meta_cli._role_facts(args)
        assert facts is not None and facts.connections == ("fast", "strong")

    def test_the_help_names_both_flags_and_the_role_warnings_of_strict(self, capsys):
        with pytest.raises(SystemExit):
            meta_cli.main(["--help"])
        text = "".join(capsys.readouterr().out.split())  # argparse wraps at hyphens

        for word in (
            "--allow-roles",
            "--role-catalog",
            "unused-role",
            "role-taint",
            "role-side-effect-unapproved",
        ):
            assert word in text


class TestBadFile:
    @pytest.mark.parametrize(
        "make",
        [
            lambda tmp: tmp / "missing.json",
            lambda tmp: _file(tmp, text="{not json"),
            lambda tmp: _file(
                tmp, {"connections": {"c": {"model": "m", "api_key": _SECRET}}}
            ),
            lambda tmp: _file(tmp, {"surprise": 1}),
            lambda tmp: tmp,
        ],
    )
    def test_is_one_stderr_line_and_exit_1_with_no_traceback(self, cli, tmp_path, make):
        path = make(tmp_path)
        code, out, err = cli(ScriptedMetaLLM())(*_ONE_SHOT, "--role-catalog", str(path))

        assert code == 1 and out == ""
        lines = [line for line in err.splitlines() if line.strip()]
        assert len(lines) == 1 and lines[0].startswith(
            "fsm-llm-meta: error: --role-catalog:"
        )
        assert "Traceback" not in err

    def test_the_content_and_the_path_are_never_echoed(self, cli, tmp_path):
        path = _file(
            tmp_path, {"connections": {"c": {"model": "m", "api_key": _SECRET}}}
        )
        code, _, err = cli(ScriptedMetaLLM())(*_ONE_SHOT, "--role-catalog", str(path))

        assert code == 1
        assert _SECRET not in err and str(tmp_path) not in err

    def test_the_chat_refuses_it_before_any_model_call(self, cli, tmp_path):
        llm = ScriptedMetaLLM()
        code, _, err = cli(llm)("--chat", "--role-catalog", str(tmp_path / "no.json"))

        assert code == 1 and "--role-catalog:" in err and llm.requests == []

    def test_a_bad_file_is_refused_before_the_first_model_call(self, cli, tmp_path):
        llm = ScriptedMetaLLM(builds=[_reply()])
        cli(llm)(*_ONE_SHOT, "--role-catalog", str(tmp_path / "no.json"))

        assert llm.requests == []


class TestOneShotBuild:
    def test_enabled_a_reply_with_roles_is_built_with_them(self, cli):
        c = cli(ScriptedMetaLLM(builds=[_reply()]))
        code, out, _ = c(*_ONE_SHOT, "--allow-roles")

        assert code == 0
        assert _roles_of(out) == {"clerk": {"persona": "Calm and brief."}}
        _, kwargs = c.agents[0]
        assert kwargs["roles"].connections == ()
        schema = json.dumps(c.llm.build_requests()[0].response_format)
        assert '"roles"' in schema and '"model"' not in json.dumps(
            c.llm.build_requests()[0].response_format["json_schema"]["schema"][
                "properties"
            ]["roles"]
        )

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

    def test_the_connection_records_never_reach_the_prompt(self, cli, tmp_path):
        c = cli(ScriptedMetaLLM(builds=[_reply()]))
        c(*_ONE_SHOT, "--role-catalog", str(_file(tmp_path)))

        text = json.dumps(
            [r.messages for r in c.llm.build_requests()], default=str
        ) + json.dumps([r.response_format for r in c.llm.build_requests()])
        assert "secret-model-id" not in text and "gpt-4o" not in text

    def test_a_workflow_build_is_untouched_by_the_flag(self, cli):
        from tests.test_fsm_llm_meta.conftest import workflow_reply

        reply = workflow_reply(("a", "reasoning.analytical", "input"), name="Flow")
        with_flag = cli(ScriptedMetaLLM(builds=[reply]))
        code, out, _ = with_flag(
            "--request", "r", "--type", "workflow", "--json", "--allow-roles"
        )
        assert code == 0
        plain = cli(ScriptedMetaLLM(builds=[reply]))
        _, out_plain, _ = plain("--request", "r", "--type", "workflow", "--json")
        assert json.loads(out)["artifact"] == json.loads(out_plain)["artifact"]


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

    def test_without_strict_the_same_build_is_saved_with_a_warning(self, cli, tmp_path):
        c = cli(ScriptedMetaLLM(builds=[_reply(unused=True)]))
        code, out, _ = c(
            *_ONE_SHOT, "--allow-roles", "--library", str(tmp_path), "--name", "bot"
        )

        assert code == 0 and json.loads(out)["saved_to"]


class TestChat:
    """``--chat`` and ``--edit`` give the design session the same facts as a one-shot build
    (plan 32019baf, step 31): the flags are the operator's, the session never takes them from a
    reply."""

    @pytest.fixture
    def sessions(self, monkeypatch):
        from fsm_llm.agents.meta_design import DesignSession

        seen: list[dict[str, Any]] = []
        llm = ScriptedMetaLLM()

        def factory(**kwargs: Any) -> DesignSession:
            seen.append(kwargs)
            return DesignSession(llm_interface=llm, **kwargs)

        monkeypatch.setattr(meta_cli, "DesignSession", factory)
        monkeypatch.setattr(sys, "stdin", io.StringIO("/quit\n"))
        return seen

    def test_no_flag_gives_the_session_no_facts(self, sessions):
        assert meta_cli.main(["--model", _MODEL, "--chat"]) == 0

        assert sessions[0]["roles"] is None

    def test_allow_roles_gives_facts_with_no_connection(self, sessions):
        assert meta_cli.main(["--model", _MODEL, "--chat", "--allow-roles"]) == 0

        assert sessions[0]["roles"].connections == ()

    def test_a_catalog_gives_the_names_of_its_connections(self, sessions, tmp_path):
        path = str(_file(tmp_path))
        assert meta_cli.main(["--model", _MODEL, "--chat", "--role-catalog", path]) == 0

        assert sessions[0]["roles"].connections == ("fast", "strong")
