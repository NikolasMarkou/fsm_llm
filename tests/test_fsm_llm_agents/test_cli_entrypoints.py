"""Smoke tests for the fsm_llm.agents CLI entry points.

Covers ``fsm_llm.meta.cli.main_cli`` (the ``fsm-llm-meta`` script)
with ``MetaBuilderAgent`` replaced by a fake, so no LLM is ever called, and
``python -m fsm_llm.agents`` (``fsm_llm.agents.__main__.main``).
"""

from __future__ import annotations

import json

import pytest

from fsm_llm.agents import __main__ as agents_main
from fsm_llm.meta import cli as meta_cli
from fsm_llm.meta.definitions import MetaBuilderResult
from fsm_llm.meta.exceptions import MetaBuilderError

_ARTIFACT = {"name": "Bot", "initial_state": "start", "states": {}}


def _valid_result() -> MetaBuilderResult:
    return MetaBuilderResult(
        artifact=_ARTIFACT,
        artifact_json=json.dumps(_ARTIFACT),
        is_valid=True,
    )


def _install_fake_agent(monkeypatch, outcome) -> None:
    """Replace ``MetaBuilderAgent`` in ``meta_cli``.

    ``outcome`` is either a ``MetaBuilderResult`` returned by
    ``run_interactive`` or a ``BaseException`` instance it raises.
    """

    class _FakeAgent:
        def __init__(self, config=None, **kwargs):
            self.config = config

        def run_interactive(self):
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    monkeypatch.setattr(meta_cli, "MetaBuilderAgent", _FakeAgent)


def _run_meta_cli(monkeypatch, *argv: str) -> int:
    """The exit code of ``fsm-llm-meta`` on ``argv`` (``main_cli`` exits with it)."""
    monkeypatch.setattr("sys.argv", ["fsm-llm-meta", *argv])
    with pytest.raises(SystemExit) as exc:
        meta_cli.main_cli()
    return int(exc.value.code or 0)


class TestMetaCli:
    def test_meta_builder_error_exits_1(self, monkeypatch, capsys):
        _install_fake_agent(monkeypatch, MetaBuilderError("boom"))

        assert _run_meta_cli(monkeypatch) == 1

        captured = capsys.readouterr()
        assert "fsm-llm-meta: error: boom" in captured.err
        assert "boom" not in captured.out

    def test_invalid_result_exits_1_and_writes_nothing(self, monkeypatch, tmp_path):
        result = _valid_result()
        result.is_valid = False
        result.validation_errors = ["no terminal state"]
        _install_fake_agent(monkeypatch, result)
        out = tmp_path / "artifact.json"

        assert _run_meta_cli(monkeypatch, "--output", str(out)) == 1
        assert not out.exists()


class TestAgentsMain:
    def test_list_tools_is_rejected(self, monkeypatch, capsys):
        monkeypatch.setattr("sys.argv", ["fsm_llm.agents", "--list-tools"])

        with pytest.raises(SystemExit) as exc:
            agents_main.main()

        assert exc.value.code == 2
        assert "unrecognized arguments: --list-tools" in capsys.readouterr().err
