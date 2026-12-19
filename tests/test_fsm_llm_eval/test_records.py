"""Tests for fsm_llm.eval.records: rows, JSON, git metadata, run dirs."""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from fsm_llm.eval import (
    EvalError,
    git_commit,
    make_run_dir,
    read_rows,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_NOW = datetime(2026, 9, 29, 9, 30, 45)


class TestRows:
    def test_missing_file_reads_as_empty(self, tmp_path: Path):
        assert read_rows(tmp_path / "absent.jsonl") == []


class TestTimeAndGit:
    def test_git_commit_raises_outside_a_repo(self, tmp_path: Path):
        with pytest.raises((subprocess.CalledProcessError, OSError)):
            git_commit(tmp_path)


class TestMakeRunDir:
    def test_creates_missing_parents(self, tmp_path: Path):
        run_dir = make_run_dir(tmp_path / "a" / "b", "m", cwd=tmp_path, now=_NOW)
        assert run_dir.parent == tmp_path / "a" / "b"

    def test_unwritable_root_raises_eval_error(self, tmp_path: Path):
        blocker = tmp_path / "file"
        blocker.write_text("not a dir", encoding="utf-8")
        with pytest.raises(EvalError):
            make_run_dir(blocker, "m", cwd=tmp_path, now=_NOW)
