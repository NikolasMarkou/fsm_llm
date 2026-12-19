"""Tests for the fsm-llm-eval command line (fsm_llm.eval.__main__)."""

from __future__ import annotations

from pathlib import Path

import pytest

from fsm_llm.eval.__main__ import build_parser, main_cli
from fsm_llm.eval.examples import ExampleReport, ExampleResult

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def examples_dir(tmp_path: Path) -> Path:
    for name, body in (
        ("basic/ok/run.py", "print('State: a')\nprint('State: b')\n"),
        ("basic/bad/run.py", "import sys\nsys.exit(3)\n"),
    ):
        path = tmp_path / "examples" / name
        path.parent.mkdir(parents=True)
        path.write_text(body, encoding="utf-8")
    return tmp_path / "examples"


class TestUsage:
    def test_unknown_flag_exits_1_not_2(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main_cli(["examples", "--no-such-flag"])
        assert exc.value.code == 1

    def test_help_exits_0(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main_cli(["examples", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        for flag in (
            "--model",
            "--workers",
            "--timeout",
            "--category",
            "--filter",
            "--output-dir",
            "--list",
            "--examples-dir",
            "--python",
            "--config",
            "--fail-under",
        ):
            assert flag in out

    def test_version(self, capsys):
        assert main_cli(["--version"]) == 0
        assert capsys.readouterr().out.startswith("fsm-llm-eval ")

    def test_flag_defaults_are_none_so_config_layers_apply(self):
        args = build_parser().parse_args(["examples"])
        for name in ("model", "workers", "timeout", "output_dir", "fail_under"):
            assert getattr(args, name) is None


class TestConfigErrors:
    def test_missing_config_exits_1(self, examples_dir, tmp_path):
        argv = ["examples", "--list", "--config", str(tmp_path / "nope.json")]
        assert main_cli(argv) == 1


class TestRun:
    def _argv(self, examples_dir: Path, out: Path, *extra: str) -> list[str]:
        return [
            "examples",
            "--examples-dir",
            str(examples_dir),
            "--output-dir",
            str(out),
            "--model",
            "ollama_chat/test:1b",
            *extra,
        ]

    def test_fail_under_exits_2_when_below(self, examples_dir, tmp_path, capsys):
        out = tmp_path / "run"
        assert main_cli(self._argv(examples_dir, out, "--fail-under", "90")) == 2
        assert "below --fail-under" in capsys.readouterr().err

    def test_fail_under_exits_0_when_met(self, examples_dir, tmp_path):
        out = tmp_path / "run"
        argv = self._argv(examples_dir, out, "--filter", "ok", "--fail-under", "100")
        assert main_cli(argv) == 0

    def test_nonempty_output_dir_exits_1(self, examples_dir, tmp_path, capsys):
        out = tmp_path / "run"
        out.mkdir()
        (out / "results.json").write_text("{}", encoding="utf-8")
        assert main_cli(self._argv(examples_dir, out)) == 1
        assert "not empty" in capsys.readouterr().err


class TestInputErrors:
    def test_missing_examples_dir_is_named(self, tmp_path, capsys):
        missing = tmp_path / "nowhere"
        assert main_cli(["examples", "--list", "--examples-dir", str(missing)]) == 1
        err = capsys.readouterr().err
        assert "Examples directory not found" in err and str(missing) in err


def _report_scoring(score_sum: int, count: int, run_dir: Path) -> ExampleReport:
    """A fake report of ``count`` examples whose scores add up to ``score_sum``."""
    scores = [4] * (score_sum // 4) + ([score_sum % 4] if score_sum % 4 else [])
    scores += [0] * (count - len(scores))
    results = [
        ExampleResult(f"c/e{i}", "c", 0, 0.0, "", "", False, score=s)
        for i, s in enumerate(scores)
    ]
    return ExampleReport(run_dir, "m", results, score_sum / (count * 4) * 100, 0.0)
