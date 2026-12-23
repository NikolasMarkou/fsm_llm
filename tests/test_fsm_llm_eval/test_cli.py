"""Tests for the fsm-llm-eval command line (fsm_llm.eval.__main__)."""

from __future__ import annotations

import pytest

from fsm_llm.eval.__main__ import main_cli


class TestUsage:
    def test_unknown_flag_exits_1_not_2(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main_cli(["run", "--no-such-flag"])
        assert exc.value.code == 1

    def test_examples_is_no_subcommand(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main_cli(["examples"])
        assert exc.value.code == 1
        assert "invalid choice: 'examples'" in capsys.readouterr().err

    def test_help_lists_run_only(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main_cli(["--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "run" in out and "examples" not in out

    def test_version(self, capsys):
        assert main_cli(["--version"]) == 0
        assert capsys.readouterr().out.startswith("fsm-llm-eval ")
