"""Tests for fsm_llm.eval.examples: discovery, subprocess runs, reports.

A tiny examples tree is written to a tmp dir; every script runs under the
current interpreter, so no LLM and no repository example is touched.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from fsm_llm.eval import (
    EvalConfig,
    EvalError,
    discover_examples,
    merge_config,
    run_examples,
)
from fsm_llm.eval import examples as examples_mod
from fsm_llm.eval.examples import ExampleTarget, create_output_dir, run_example

_REPO_ROOT = Path(__file__).resolve().parents[2]
# The key sets of the first committed `examples` run (2026-04-01, commit 4025a78,
# `evaluation/2026-04-01_23-35_4025a78_qwen3.5-4b/results.json`, since deleted;
# recoverable with `git show 72388e6^:<that path>`). The format is pinned here so
# the file itself is not needed.
_HISTORICAL_TOP_KEYS = {
    "date",
    "git_commit",
    "model",
    "health_score",
    "total_examples",
    "distribution",
    "results",
}
_HISTORICAL_RESULT_KEYS = {
    "name",
    "category",
    "score",
    "failures",
    "duration",
    "exit_code",
    "timed_out",
}

_OK_SCRIPT = """\
import os, sys
print("model=" + os.environ["LLM_MODEL"])
print("stdin=" + sys.stdin.read().replace("\\n", "|"))
print("State: start")
print("State: done")
print("Extraction rate: 3/3 (100%)")
"""
_BOOM_SCRIPT = "raise RuntimeError('boom')\n"
_SLOW_SCRIPT = "import time\nprint('started', flush=True)\ntime.sleep(30)\n"
_MANUAL_SCRIPT = "x = input('name? ')\nprint('manual got', x)\n"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def examples_dir(tmp_path: Path) -> Path:
    root = tmp_path / "examples"
    _write(root / "basic" / "ok" / "run.py", _OK_SCRIPT)
    _write(root / "basic" / "ok" / "run_manual.py", _MANUAL_SCRIPT)
    _write(root / "basic" / "boom" / "run.py", _BOOM_SCRIPT)
    _write(root / "agents" / "slow" / "run.py", _SLOW_SCRIPT)
    _write(root / "toplevel" / "run.py", "print('too shallow')\n")  # 2 parts: skipped
    return root


def _config(examples_dir: Path, **overrides) -> EvalConfig:
    layer = {
        "examples_dir": str(examples_dir),
        "output_root": str(examples_dir.parent / "evaluation"),
        "model": "ollama_chat/test:1b",
        "workers": 4,
        "example_inputs": {"basic/ok": "hello\nquit\n"},
        # agents default to 180 s in the built-in table, which beats --timeout
        "category_timeouts": {"agents": 1},
    }
    return merge_config(layer, overrides)


class TestDiscovery:
    def test_missing_dir_finds_nothing(self, tmp_path: Path):
        assert discover_examples(_config(tmp_path / "nope")) == []


class TestUndecodableBytesBehaviour:
    """F-WE-08: a non-UTF-8 byte in a script or in its output is data, not a crash."""

    def test_a_run_whose_output_is_not_utf8_is_scored_not_crashed(self, tmp_path: Path):
        script = tmp_path / "run.py"
        script.write_text(
            "import sys\nsys.stdout.buffer.write(b'caf\\xe9\\n')\n", encoding="utf-8"
        )
        target = ExampleTarget(
            name="basic/bytes",
            category="basic",
            path=script,
            interactive=False,
            stdin_data=None,
            timeout=30,
        )
        result = run_example(target, "m", sys.executable, tmp_path)
        assert result.exit_code == 0
        assert result.error is None
        assert result.stdout.startswith("caf")


@pytest.fixture
def finished_run(examples_dir: Path):
    config = _config(examples_dir)
    targets = discover_examples(config)
    run_dir = create_output_dir(config, "ollama_chat/test:1b")
    seen: list[tuple[int, int, str]] = []
    report = run_examples(
        targets,
        config,
        "ollama_chat/test:1b",
        run_dir,
        progress=lambda done, total, r: seen.append((done, total, r.name)),
    )
    return report, seen


class TestRunExamples:
    def test_timeout_keeps_partial_output(self, finished_run):
        report, _ = finished_run
        slow = next(r for r in report.results if r.name == "agents/slow")
        assert slow.timed_out is True
        assert slow.exit_code is None
        assert slow.error == "Timeout after 1s"
        assert slow.score == 1
        assert slow.failures == ["F-LOOP"]


class TestTimeoutPartialOutput:
    """Live finding D4: a timed-out example's log was empty because the child's
    block-buffered stdout pipe was lost when it was killed."""

    def _target(self, tmp_path: Path, body: str, timeout: int = 1) -> ExampleTarget:
        script = tmp_path / "run.py"
        script.write_text(body, encoding="utf-8")
        return ExampleTarget(
            name="agents/buffered",
            category="agents",
            path=script,
            interactive=False,
            stdin_data=None,
            timeout=timeout,
        )

    def test_unflushed_print_survives_the_timeout(self, tmp_path: Path):
        target = self._target(
            tmp_path, "import time\nprint('unflushed line')\ntime.sleep(30)\n"
        )
        result = run_example(target, "m", sys.executable, tmp_path)
        assert result.timed_out is True
        assert "unflushed line" in result.stdout


class TestFailureRecording:
    def test_crashed_worker_is_recorded_not_dropped(self, examples_dir, monkeypatch):
        real = examples_mod.run_example

        def flaky(target, *args):
            if target.name == "basic/ok":
                raise OSError("fork failed")
            return real(target, *args)

        monkeypatch.setattr(examples_mod, "run_example", flaky)
        config = _config(examples_dir, category="basic")
        run_dir = create_output_dir(config, "m")
        report = run_examples(discover_examples(config), config, "m", run_dir)
        ok = next(r for r in report.results if r.name == "basic/ok")
        assert ok.exit_code == -1
        assert ok.score == 0
        assert "fork failed" in (ok.error or "")
        assert len(report.results) == 3

    def test_missing_interpreter_scores_zero(self, tmp_path: Path):
        target = ExampleTarget("c/x", "c", tmp_path / "run.py", False, None, 5)
        result = run_example(target, "m", str(tmp_path / "no-python"), tmp_path)
        assert result.exit_code == -1
        assert result.score == 0

    def test_empty_run_writes_report_without_timing(self, tmp_path: Path):
        config = merge_config({"examples_dir": str(tmp_path)})
        run_dir = tmp_path / "out"
        run_dir.mkdir()
        report = run_examples([], config, "m", run_dir)
        assert report.health == 0.0
        text = (run_dir / "scorecard.md").read_text(encoding="utf-8")
        assert "## Timing" not in text


class TestOutputDir:
    def test_explicit_dir_created_when_missing(self, tmp_path: Path):
        out = tmp_path / "a" / "b"
        assert create_output_dir(EvalConfig(output_dir=str(out)), "m") == out
        assert out.is_dir()

    def test_explicit_nonempty_dir_is_refused(self, tmp_path: Path):
        (tmp_path / "old.txt").write_text("x", encoding="utf-8")
        with pytest.raises(EvalError, match="not empty"):
            create_output_dir(EvalConfig(output_dir=str(tmp_path)), "m")


class TestInterrupt:
    def test_ctrl_c_cancels_queued_examples_and_writes_partial_report(
        self, examples_dir, monkeypatch
    ):
        """Defect guarded: after Ctrl-C the thread pool kept running every
        queued example and wrote no report (review-iter-1 W2)."""
        started: list[str] = []

        def fake(target, *args):
            started.append(target.name)
            time.sleep(0.2)
            return examples_mod._crashed(target, "fake")

        def ctrl_c(*_args):
            raise KeyboardInterrupt

        monkeypatch.setattr(examples_mod, "run_example", fake)
        config = _config(examples_dir, workers=1)
        targets = discover_examples(config)
        run_dir = create_output_dir(config, "m")
        report = run_examples(targets, config, "m", run_dir, progress=ctrl_c)
        time.sleep(0.5)  # let an in-flight example finish in the background
        assert report.interrupted is True
        assert len(report.results) == 1
        assert len(started) < len(targets)  # the queue was cancelled
        data = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        assert data["interrupted"] is True
        assert data["total_examples"] == 1
        scorecard = (run_dir / "scorecard.md").read_text(encoding="utf-8")
        assert "**Interrupted**: yes" in scorecard


class TestSigtermAsInterrupt:
    """`sigterm_as_interrupt`: the handler lives for the run only."""

    def test_sigterm_raises_keyboard_interrupt_and_the_handler_is_restored(self):
        from fsm_llm.eval._pool import sigterm_as_interrupt

        before = signal.getsignal(signal.SIGTERM)
        with sigterm_as_interrupt():
            assert signal.getsignal(signal.SIGTERM) is not before
            with pytest.raises(KeyboardInterrupt):
                signal.raise_signal(signal.SIGTERM)
        assert signal.getsignal(signal.SIGTERM) is before

    def test_the_handler_is_restored_when_the_block_raises(self):
        from fsm_llm.eval._pool import sigterm_as_interrupt

        before = signal.getsignal(signal.SIGTERM)
        with pytest.raises(RuntimeError):
            with sigterm_as_interrupt():
                raise RuntimeError("boom")
        assert signal.getsignal(signal.SIGTERM) is before


def _pid_alive(pid: int) -> bool:
    """True for a running process; a zombie (waiting to be reaped) is dead."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _pids_script(pids_file: Path, seconds: float = 30.0) -> str:
    """An example that starts a grandchild, records both pids, then sleeps.

    *seconds* is how long both sleep: a test that bounds how fast an interrupt
    ends them scales it with its budget, so the bound keeps its meaning.
    """
    return (
        "import os, subprocess, sys, time\n"
        "kid = subprocess.Popen("
        f"[sys.executable, '-c', 'import time; time.sleep({seconds})'])\n"
        f"open({str(pids_file)!r}, 'w').write(str(os.getpid()) + ' ' + str(kid.pid))\n"
        f"time.sleep({seconds})\n"
    )


def _read_pids(pids_file: Path, wait: float = 30.0) -> list[int]:
    """The ``[example pid, grandchild pid]`` the script wrote (waits for them)."""
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        try:
            parts = pids_file.read_text(encoding="utf-8").split()
        except FileNotFoundError:
            parts = []
        if len(parts) == 2:
            return [int(p) for p in parts]
        time.sleep(0.05)
    pytest.fail("the example never wrote its pids")


def _wait_dead(pids: list[int], wait: float = 5.0) -> list[int]:
    """The pids still alive after ``wait`` seconds (``[]`` when all are gone)."""
    deadline = time.monotonic() + wait
    alive = [p for p in pids if _pid_alive(p)]
    while alive and time.monotonic() < deadline:
        time.sleep(0.05)
        alive = [p for p in alive if _pid_alive(p)]
    return alive


@pytest.mark.skipif(
    not Path("/proc/self/stat").exists(), reason="reads /proc to see the pids"
)
class TestSigtermEndsRunningExamples:
    """Review pass 3 NOTE 5 (step 12.34): SIGTERM wrote the report at once but
    the process lived until every running example subprocess finished (up to
    its 360 s harness timeout). An interrupt now ends the running examples."""

    def test_a_timeout_ends_the_examples_own_subprocess_too(
        self, tmp_path: Path, timing_factor: float
    ):
        pids_file = tmp_path / "pids.txt"
        script = tmp_path / "run.py"
        _write(script, _pids_script(pids_file))
        target = ExampleTarget(
            name="basic/slow",
            category="basic",
            path=script,
            interactive=False,
            stdin_data=None,
            timeout=int(2 * timing_factor),
        )
        pids: list[int] = []
        try:
            result = run_example(target, "m", sys.executable, tmp_path)
            pids.extend(_read_pids(pids_file, wait=1 * timing_factor))
            assert result.timed_out is True
            assert _wait_dead(pids, 5.0 * timing_factor) == []
        finally:
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass

    def test_a_child_refused_after_the_interrupt_never_runs(self, tmp_path: Path):
        """A worker that was mid-spawn at the interrupt is not left running."""
        from fsm_llm.eval import _pool

        scope = _pool._ChildScope()
        scope.terminate_all(grace=0)
        script = tmp_path / "run.py"
        _write(script, "print('ran')\n")
        target = ExampleTarget(
            name="basic/x",
            category="basic",
            path=script,
            interactive=False,
            stdin_data=None,
            timeout=30,
        )
        _pool._active.scope = scope
        try:
            with pytest.raises(_pool.PoolInterrupted):
                _pool.run_tracked(
                    [sys.executable, str(script)],
                    cwd=tmp_path,
                    env=os.environ,
                    input=None,
                    timeout=30,
                )
            result = run_example(target, "m", sys.executable, tmp_path)
        finally:
            _pool._active.scope = None
        assert result.exit_code == -1  # never raises: a crashed result
        assert "interrupted" in (result.error or "")
