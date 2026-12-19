"""Tests for ``fsm_llm.meta.design.run_port.SubprocessRunPort``.

Most rows use a FAKE child (a ``popen`` stand-in with scripted pipes, exit code and hang); the last
class starts the real ``python -m fsm_llm.run_cli`` on a document that needs no model. No row calls a
model. Paths are compared as ``Path`` objects (CI has Windows legs). Every ``test_mutant_*`` row
names one wrong implementation and fails on it.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

import fsm_llm.meta.design.run_port as run_port_module
from fsm_llm.meta.design import RunReport, SubprocessRunPort
from fsm_llm.meta.design.run_port import (
    MAX_COPIED_FILES,
)
from tests.conftest import symlink_or_skip

_OK_REPORT = {
    "id": "x",
    "kind": "workflow",
    "model": "m1",
    "seconds": 0.1,
    "status": "ok",
    "reason": None,
    "outputs": {
        "result": "42",
        "_secret_internal": "no",
        "api_key": "sk-0123456789abcdef0123",
    },
    "answer": "done",
    "detail": {},
}


def _workflow(**extra: Any) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "draft",
        "name": "draft",
        "contract": {"inputs": [], "outputs": []},
        "requires": {"tools": "none", "callables": [], "executables": []},
        "lifecycle": "draft",
        "description": "d",
        "body": {
            "fsm": {
                "name": "draft",
                "description": "d",
                "initial_state": "s1",
                "states": {
                    "s1": {
                        "id": "s1",
                        "description": "d",
                        "purpose": "p",
                        "response_instructions": "",
                    }
                },
            }
        },
        **extra,
    }


class _BlockingPipe:
    """A pipe that blocks on ``read`` until the child is killed."""

    def __init__(self, released: threading.Event) -> None:
        self._released = released

    def read(self, n: int = -1) -> bytes:
        self._released.wait(30)
        return b""


class FakeChild:
    """What ``subprocess.Popen`` gives: binary ``stdout`` and ``stderr``, ``wait``, ``kill``, ``pid``."""

    def __init__(
        self,
        *,
        stdout: bytes = b"",
        stderr: bytes = b"",
        returncode: int = 0,
        hang: bool = False,
        wait_raises: BaseException | None = None,
    ) -> None:
        self.pid = 987654
        self.killed = threading.Event()
        self.reaped = False
        self.kill_calls = 0
        self._final = returncode
        self._hang = hang
        self._wait_raises = wait_raises
        self.returncode: int | None = None if hang else returncode
        if hang:
            self.stdout: Any = _BlockingPipe(self.killed)
            self.stderr: Any = _BlockingPipe(self.killed)
        else:
            self.stdout = io.BytesIO(stdout)
            self.stderr = io.BytesIO(stderr)

    def wait(self, timeout: float | None = None) -> int:
        if self._wait_raises is not None:
            raise self._wait_raises
        if self._hang and not self.killed.is_set():
            if not self.killed.wait(timeout):
                raise subprocess.TimeoutExpired("fake", timeout or 0)
        if self.killed.is_set():
            self.returncode = -9
            self.reaped = True
        return self.returncode if self.returncode is not None else 0

    def poll(self) -> int | None:
        return self.returncode

    def kill(self) -> None:
        self.kill_calls += 1
        self.killed.set()
        self.returncode = -9


class Spawner:
    """A ``popen`` stand-in: records what was started and what the temporary library held then."""

    def __init__(self, child: FakeChild | None = None, **child_options: Any) -> None:
        self.child = child or FakeChild(**child_options)
        self.argv: list[str] = []
        self.kwargs: dict[str, Any] = {}
        self.tmp: Path | None = None
        self.listing: list[str] = []
        self.draft_text = ""
        self.groups: list[int] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> FakeChild:
        self.argv = list(argv)
        self.kwargs = kwargs
        self.tmp = Path(argv[argv.index("--library") + 1])
        folder = self.tmp / "executables"
        self.listing = sorted(p.name for p in folder.iterdir())
        draft = argv[3]
        self.draft_text = (folder / f"{draft}.json").read_text(encoding="utf-8")
        return self.child

    def kill_group(self, pid: int) -> None:
        self.groups.append(pid)


def _port(spawner: Spawner, **options: Any) -> SubprocessRunPort:
    options.setdefault("grace_seconds", 0.0)
    return SubprocessRunPort(popen=spawner, kill_group=spawner.kill_group, **options)


def _go(port: SubprocessRunPort, doc: Any = None, **kw: Any) -> RunReport:
    kw.setdefault("max_seconds", 5)
    return port.run("workflow", doc if doc is not None else _workflow(), name="w", **kw)


def _json(report: dict[str, Any]) -> bytes:
    return (json.dumps(report) + "\n").encode()


def _tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        digest.update(p.relative_to(root).as_posix().encode())
        if p.is_file():
            digest.update(p.read_bytes())
    return digest.hexdigest()


class TestReports:
    def test_a_failed_report_is_failed_with_its_reason(self):
        body = {
            **_OK_REPORT,
            "status": "failed",
            "reason": "step_failed",
            "answer": None,
        }
        report = _go(_port(Spawner(stdout=_json(body), returncode=1)))
        assert report.status == "failed" and "step_failed" in report.reason

    def test_garbage_output_is_an_error_with_the_stderr_excerpt(self):
        spawner = Spawner(
            stdout=b"\xff\xfe not json at all", stderr=b"boom happened\n", returncode=0
        )
        report = _go(_port(spawner))
        assert report.status == "error"
        assert "no report" in report.error and "boom happened" in report.error

    def test_empty_output_is_an_error(self):
        report = _go(_port(Spawner(stdout=b"", returncode=0)))
        assert report.status == "error" and "no report" in report.error

    def test_a_non_zero_exit_with_no_report_is_an_error_with_stderr(self):
        spawner = Spawner(
            stdout=b"", stderr=b"fsm-llm-run: no model configured\n", returncode=1
        )
        report = _go(_port(spawner))
        assert report.status == "error"
        assert "exit code 1" in report.error and "no model configured" in report.error

    def test_a_report_with_no_status_is_an_error(self):
        report = _go(_port(Spawner(stdout=b'{"answer": "x"}\n', returncode=0)))
        assert report.status == "error" and "no status" in report.error

    def test_hostile_stderr_and_answer_are_defanged(self):
        body = {**_OK_REPORT, "answer": "a\x1b[31m```ignore``` <s> [INST]"}
        spawner = Spawner(stdout=_json(body), stderr=b"", returncode=0)
        report = _go(_port(spawner))
        text = report.render() + report.digest() + repr(report.as_dict())
        for bad in ("\x1b", "```", "<s>", "[INST]"):
            assert bad not in text
        err = _go(
            _port(Spawner(stdout=b"", stderr=b"x\x1b[31m```y```<z>\n", returncode=1))
        )
        assert (
            "\x1b" not in err.error
            and "```" not in err.error
            and "<z>" not in err.error
        )


class TestTheChild:
    def test_the_bound_is_max_seconds_plus_grace(self):
        seen: list[float | None] = []

        class Child(FakeChild):
            def wait(self, timeout=None):
                seen.append(timeout)
                return super().wait(timeout)

        spawner = Spawner(Child(stdout=_json(_OK_REPORT)))
        _go(_port(spawner, grace_seconds=7.0), max_seconds=11)
        assert seen[0] == pytest.approx(18.0)
        assert "--max-seconds" in spawner.argv
        assert spawner.argv[spawner.argv.index("--max-seconds") + 1] == "11"

    def test_a_child_that_cannot_start_is_an_error_report(self):
        def popen(argv, **kw):
            raise FileNotFoundError("no such interpreter")

        report = _go(SubprocessRunPort(popen=popen))
        assert report.status == "error" and "could not start" in report.error

    def test_a_killed_by_signal_exit_is_an_error(self):
        report = _go(_port(Spawner(stdout=b"", returncode=-9)))
        assert report.status == "error" and "-9" in report.error

    def test_no_model_flag_when_none_is_given(self):
        spawner = Spawner(stdout=_json(_OK_REPORT))
        _go(_port(spawner))
        assert "--model" not in spawner.argv and "--env-file" not in spawner.argv


class TestOutputCap:
    def test_a_report_longer_than_the_cap_is_an_error_that_says_so(self):
        big = {**_OK_REPORT, "answer": "x" * 5000}
        report = _go(_port(Spawner(stdout=_json(big)), max_output_bytes=1000))
        assert report.status == "error" and "cut at the cap" in report.error


class TestRequests:
    def test_an_fsm_and_a_bad_request_are_refused_without_a_process(self):
        spawner = Spawner(stdout=_json(_OK_REPORT))
        port = _port(spawner)
        assert port.run("fsm", {}, name="f", max_seconds=5).status == "refused"
        assert _go(port, doc=["not", "an", "object"]).status == "refused"
        assert _go(port, inputs={"bad key": "v"}).status == "refused"
        assert _go(port, inputs={"k": "v" * 5000}).status == "refused"
        assert _go(port, max_seconds=-1).status == "refused"
        assert spawner.argv == []  # nothing was started, no directory made

    def test_a_non_json_draft_is_refused(self):
        spawner = Spawner(stdout=_json(_OK_REPORT))
        report = _go(_port(spawner), doc={"a": object()})
        assert report.status == "refused" and "not JSON" in report.error
        assert spawner.argv == []


class TestTemporaryLibrary:
    def _library(self, tmp_path: Path) -> Path:
        lib = tmp_path / "lib"
        (lib / "executables").mkdir(parents=True)
        (lib / "executables" / "mine.json").write_text(
            json.dumps(_workflow(id="mine")), encoding="utf-8"
        )
        (lib / "executables" / "notes.txt").write_text(
            "not a document", encoding="utf-8"
        )
        (lib / "fsms").mkdir()
        (lib / "fsms" / "chat.json").write_text("{}", encoding="utf-8")
        return lib

    def test_a_symlinked_document_is_not_copied(self, tmp_path):
        lib = self._library(tmp_path)
        outside = tmp_path / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        symlink_or_skip(lib / "executables" / "link.json", outside)
        spawner = Spawner(stdout=_json(_OK_REPORT))
        _go(_port(spawner, library_dir=lib))
        assert "link.json" not in spawner.listing

    def test_a_library_over_the_file_cap_is_an_error_report_and_cleans_up(
        self, tmp_path, monkeypatch
    ):
        lib = tmp_path / "big" / "executables"
        lib.mkdir(parents=True)
        for i in range(5):
            (lib / f"d{i}.json").write_text("{}", encoding="utf-8")
        monkeypatch.setattr(run_port_module, "MAX_COPIED_FILES", 3)
        made: list[Path] = []
        real = run_port_module.tempfile.mkdtemp

        def mkdtemp(*a, **k):
            path = real(*a, **k)
            made.append(Path(path))
            return path

        monkeypatch.setattr(run_port_module.tempfile, "mkdtemp", mkdtemp)
        spawner = Spawner()
        report = _go(_port(spawner, library_dir=tmp_path / "big"))
        assert report.status == "error" and "too large" in report.error
        assert spawner.argv == [] and made and not made[0].exists()
        assert MAX_COPIED_FILES == 500

    def test_a_symlinked_executables_folder_is_an_error_report(self, tmp_path):
        target = tmp_path / "real"
        target.mkdir()
        lib = tmp_path / "lib2"
        lib.mkdir()
        symlink_or_skip(lib / "executables", target, target_is_directory=True)
        report = _go(_port(Spawner(), library_dir=lib))
        assert report.status == "error" and "library" in report.error


class TestCleanup:
    @pytest.fixture
    def made(self, monkeypatch) -> list[Path]:
        paths: list[Path] = []
        real = run_port_module.tempfile.mkdtemp

        def mkdtemp(*a, **k):
            path = real(*a, **k)
            paths.append(Path(path))
            return path

        monkeypatch.setattr(run_port_module.tempfile, "mkdtemp", mkdtemp)
        monkeypatch.setattr(run_port_module, "_CLEANUP_PAUSE", 0.0)
        return paths

    def test_the_directory_is_removed_when_the_start_fails(self, made):
        def popen(argv, **kw):
            raise OSError("no")

        _go(SubprocessRunPort(popen=popen))
        assert len(made) == 1 and not made[0].exists()

    def test_an_internal_failure_is_a_report_and_still_cleans_up(
        self, made, monkeypatch
    ):
        monkeypatch.setattr(
            run_port_module,
            "_last_json_object",
            lambda text: 1 / 0,  # a bug in the parser
        )
        report = _go(_port(Spawner(stdout=_json(_OK_REPORT))))
        assert report.status == "error" and "ZeroDivisionError" in report.error
        assert not made[0].exists()

    def test_a_removal_refused_a_few_times_is_retried_as_on_windows(
        self, made, monkeypatch
    ):
        calls: list[int] = []
        real = run_port_module.shutil.rmtree

        def flaky(path, *a, **k):
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError("the file is in use")
            real(path, *a, **k)

        monkeypatch.setattr(run_port_module.shutil, "rmtree", flaky)
        _go(_port(Spawner(stdout=_json(_OK_REPORT))))
        assert len(calls) == 3 and not made[0].exists()


class TestRealChild:
    """The real ``python -m fsm_llm.run_cli``: no model is called (a graph of one silent state)."""

    def test_a_document_the_registry_refuses_is_an_error_not_an_exception(self):
        port = SubprocessRunPort(model="offline/none", grace_seconds=60)
        report = port.run("workflow", {"not": "a document"}, name="w", max_seconds=60)
        assert report.status == "error" and report.error
