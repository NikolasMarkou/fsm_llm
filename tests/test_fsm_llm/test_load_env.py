"""``fsm_llm.load_env`` and the ``fsm-llm`` flags ``--env-file`` and ``--model``.

Plan d454fd62 step 17 (D-005). Nothing reads a ``.env`` file unasked any more
(step 16); ``load_env`` is the one explicit way in and ``--env-file PATH`` is
its CLI form. Precedence everywhere: argument, then the process environment,
then the explicit file, then ``ModelNotConfiguredError``.

The child-process tests run in a temporary directory with a scrubbed
environment whose model-server variables point at a closed port, so none of
them can reach a real model server; the in-process tests replace ``API``.
No test prints the content of a ``.env`` file.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import fsm_llm
from fsm_llm.core.definitions import ModelNotConfiguredError
from tests.test_fsm_llm.support import _child_env

_SRC = Path(fsm_llm.__file__).resolve().parent
_MESSAGE = ModelNotConfiguredError.DEFAULT_MESSAGE


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """An empty working directory and no ``LLM_*`` variable in the process."""
    for name in ("LLM_MODEL", "LLM_TEMPERATURE", "LLM_MAX_TOKENS", "LOAD_ENV_PROBE"):
        monkeypatch.delenv(name, raising=False)
    # Variables a test makes ``load_env`` set: record "unset" as the value to
    # restore, so a later ``monkeypatch.setenv`` cannot restore a loaded value.
    for name in ("LOAD_ENV_A", "LOAD_ENV_B", "LOAD_ENV_KEEP", "LOAD_ENV_NOWHERE"):
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --------------------------------------------------------------------------
# load_env
# --------------------------------------------------------------------------


class TestLoadEnv:
    def test_explicit_path_sets_missing_keys_and_returns_the_path(self, clean_env):
        env_file = clean_env / "my.env"
        env_file.write_text("LLM_MODEL=from-file\nLOAD_ENV_PROBE=1\n", encoding="utf-8")
        assert fsm_llm.load_env(env_file) == env_file
        assert os.environ["LLM_MODEL"] == "from-file"
        assert os.environ["LOAD_ENV_PROBE"] == "1"

    def test_a_string_path_is_accepted(self, clean_env):
        env_file = clean_env / "my.env"
        env_file.write_text("LLM_MODEL=from-file\n", encoding="utf-8")
        assert fsm_llm.load_env(str(env_file)) == env_file
        assert os.environ["LLM_MODEL"] == "from-file"

    def test_a_missing_explicit_path_raises_file_not_found(self, clean_env):
        with pytest.raises(FileNotFoundError, match=r"nope\.env"):
            fsm_llm.load_env(clean_env / "nope.env")
        assert "LLM_MODEL" not in os.environ

    def test_a_directory_is_not_a_file(self, clean_env):
        with pytest.raises(FileNotFoundError):
            fsm_llm.load_env(clean_env)

    def test_no_file_found_returns_none_and_sets_nothing(self, clean_env, monkeypatch):
        # Search from a directory the repository `.env` cannot be above.
        monkeypatch.setattr("dotenv.find_dotenv", lambda *a, **k: "")
        assert fsm_llm.load_env() is None
        assert "LLM_MODEL" not in os.environ


# --------------------------------------------------------------------------
# runner.main: --model and --env-file, in process
# --------------------------------------------------------------------------


def _run_main(**kwargs):
    """Call ``runner.main`` with a fake ``API``; return ``(result, from_file)``."""
    api = MagicMock()
    api.start_conversation.return_value = ("conv-1", "Hello!")
    api.has_conversation_ended.return_value = True
    api.get_data.return_value = {}
    with (
        patch("fsm_llm.runner.API.from_file", return_value=api) as from_file,
        patch("fsm_llm.runner.setup_file_logging"),
    ):
        from fsm_llm.runner import main

        result = main("/tmp/t.json", 5, 1000, **kwargs)
    return result, from_file


class TestRunnerModelAndEnvFile:
    def test_the_env_file_supplies_the_model(self, clean_env):
        env_file = clean_env / "my.env"
        env_file.write_text("LLM_MODEL=file-model\n", encoding="utf-8")
        _, from_file = _run_main(env_file=str(env_file))
        assert from_file.call_args.kwargs["model"] == "file-model"

    def test_the_process_environment_beats_the_env_file(self, clean_env, monkeypatch):
        env_file = clean_env / "my.env"
        env_file.write_text("LLM_MODEL=file-model\n", encoding="utf-8")
        monkeypatch.setenv("LLM_MODEL", "env-model")
        _, from_file = _run_main(env_file=str(env_file))
        assert from_file.call_args.kwargs["model"] == "env-model"

    def test_a_blank_process_model_does_not_block_the_env_file(
        self, clean_env, monkeypatch
    ):
        env_file = clean_env / "my.env"
        env_file.write_text("LLM_MODEL=file-model\n", encoding="utf-8")
        monkeypatch.setenv("LLM_MODEL", "")
        _, from_file = _run_main(env_file=str(env_file))
        assert from_file.call_args.kwargs["model"] == "file-model"

    def test_a_missing_env_file_raises_file_not_found(self, clean_env):
        with pytest.raises(FileNotFoundError):
            _run_main(env_file=str(clean_env / "nope.env"))


# --------------------------------------------------------------------------
# The fsm-llm command, in a child process
# --------------------------------------------------------------------------


def _cli(args: list[str], cwd: Path, **extra_env: str):
    return subprocess.run(
        [sys.executable, "-m", "fsm_llm", *args],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=cwd,
        env=_child_env(**extra_env),
        check=False,
    )


def _stderr_lines(proc: subprocess.CompletedProcess[str]) -> list[str]:
    return [line for line in proc.stderr.splitlines() if line.strip()]


class TestFsmLlmCommand:
    def test_unset_model_exits_1_with_one_line_and_no_traceback(self, tmp_path):
        proc = _cli(["--fsm", str(tmp_path / "f.json")], tmp_path)
        assert proc.returncode == 1, proc.stderr
        assert "Traceback" not in proc.stderr
        lines = _stderr_lines(proc)
        assert len(lines) == 1, proc.stderr
        assert _MESSAGE in lines[0]

    def test_a_cwd_dotenv_is_not_read(self, tmp_path):
        (tmp_path / ".env").write_text("LLM_MODEL=stale\n", encoding="utf-8")
        proc = _cli(["--fsm", str(tmp_path / "f.json")], tmp_path)
        assert proc.returncode == 1
        assert _MESSAGE in proc.stderr

    def test_the_env_file_supplies_the_model(self, tmp_path):
        """With the model supplied by the file the run goes on to the FSM file,
        which does not exist: the one error line names it, not the model."""
        env_file = tmp_path / "my.env"
        env_file.write_text("LLM_MODEL=ollama_chat/never-called\n", encoding="utf-8")
        proc = _cli(
            ["--fsm", str(tmp_path / "missing.json"), "--env-file", str(env_file)],
            tmp_path,
        )
        assert proc.returncode == 1, proc.stderr
        assert "Traceback" not in proc.stderr
        assert _MESSAGE not in proc.stderr
        assert "missing.json" in proc.stderr

    def test_a_blank_shell_model_does_not_block_the_env_file(self, tmp_path):
        """``LLM_MODEL=""`` in the shell plus ``--env-file`` naming a model: the
        run reaches the missing FSM file instead of 'No LLM model is set'."""
        env_file = tmp_path / "my.env"
        env_file.write_text("LLM_MODEL=ollama_chat/never-called\n", encoding="utf-8")
        proc = _cli(
            ["--fsm", str(tmp_path / "missing.json"), "--env-file", str(env_file)],
            tmp_path,
            LLM_MODEL="",
        )
        assert proc.returncode == 1, proc.stderr
        assert _MESSAGE not in proc.stderr
        assert "missing.json" in proc.stderr

    def test_a_missing_env_file_exits_1_with_one_line(self, tmp_path):
        proc = _cli(
            ["--fsm", str(tmp_path / "f.json"), "--env-file", str(tmp_path / "no.env")],
            tmp_path,
        )
        assert proc.returncode == 1, proc.stderr
        assert "Traceback" not in proc.stderr
        lines = _stderr_lines(proc)
        assert len(lines) == 1, proc.stderr
        assert "no.env" in lines[0]

    def test_the_process_environment_beats_the_env_file(self, tmp_path):
        """The file names a model; the process names another. The run reaches
        the missing FSM file either way, so ask the child directly."""
        probe = (
            "import os, sys; from fsm_llm import load_env; "
            "load_env(sys.argv[1]); print(os.environ['LLM_MODEL'])"
        )
        env_file = tmp_path / "my.env"
        env_file.write_text("LLM_MODEL=file-model\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-c", probe, str(env_file)],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=tmp_path,
            env=_child_env(LLM_MODEL="process-model"),
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "process-model"
