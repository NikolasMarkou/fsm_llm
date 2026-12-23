"""Tests for the command line of scripts/eval_examples.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsm_llm.eval import EvalConfigError
from tests.test_fsm_llm_eval.support import scorer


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
            scorer.main(["--no-such-flag"])
        assert exc.value.code == 1

    def test_help_exits_0(self, capsys):
        with pytest.raises(SystemExit) as exc:
            scorer.main(["--help"])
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
            "--env-file",
        ):
            assert flag in out

    def test_flag_defaults_are_none_so_config_layers_apply(self):
        args = scorer.build_parser().parse_args([])
        for name in ("model", "workers", "timeout", "output_dir", "fail_under"):
            assert getattr(args, name) is None


class TestConfig:
    def test_missing_config_exits_1(self, examples_dir, tmp_path):
        argv = ["--list", "--config", str(tmp_path / "nope.json")]
        assert scorer.main(argv) == 1

    def test_bad_layers_raise_config_error(self, subtests):
        for layer in [
            {"timeout": 0},
            {"example_timeouts": {"a/x": 0}},
            {"no_such_setting": 1},
        ]:
            with subtests.test(layer=layer):
                with pytest.raises(EvalConfigError):
                    scorer.examples_config(layer)

    def test_a_config_file_sets_the_filters_and_a_flag_wins(
        self, examples_dir, tmp_path, capsys
    ):
        path = tmp_path / "eval.json"
        layer = {"examples_dir": str(examples_dir), "name_filter": "bad"}
        path.write_text(json.dumps(layer), encoding="utf-8")
        assert scorer.main(["--list", "--config", str(path)]) == 0
        listed = capsys.readouterr().out
        assert "basic/bad" in listed and "basic/ok" not in listed
        assert scorer.main(["--list", "--config", str(path), "--filter", "ok"]) == 0
        listed = capsys.readouterr().out
        assert "basic/ok" in listed and "basic/bad" not in listed

    def test_a_later_layer_overrides_one_table_entry(self):
        config = scorer.examples_config(
            {"example_timeouts": {"a/x": 5, "a/y": 6}}, {"example_timeouts": {"a/x": 9}}
        )
        assert config.example_timeouts == {"a/x": 9, "a/y": 6}


class TestRun:
    def _argv(self, examples_dir: Path, out: Path, *extra: str) -> list[str]:
        return [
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
        assert scorer.main(self._argv(examples_dir, out, "--fail-under", "90")) == 2
        assert "below --fail-under" in capsys.readouterr().err

    def test_fail_under_exits_0_when_met(self, examples_dir, tmp_path):
        out = tmp_path / "run"
        argv = self._argv(examples_dir, out, "--filter", "ok", "--fail-under", "100")
        assert scorer.main(argv) == 0

    def test_nonempty_output_dir_exits_1(self, examples_dir, tmp_path, capsys):
        out = tmp_path / "run"
        out.mkdir()
        (out / "results.json").write_text("{}", encoding="utf-8")
        assert scorer.main(self._argv(examples_dir, out)) == 1
        assert "not empty" in capsys.readouterr().err


class TestInputErrors:
    def test_missing_examples_dir_is_named(self, tmp_path, capsys):
        missing = tmp_path / "nowhere"
        assert scorer.main(["--list", "--examples-dir", str(missing)]) == 1
        err = capsys.readouterr().err
        assert "Examples directory not found" in err and str(missing) in err
