"""The sites of ``fsm_llm.fileio``: readers that must not block on a FIFO, writers that must
retry a refused replace on Windows.

A store reads a file by a name it derives or lists, so a FIFO under that name used to hold
the calling thread until a writer came. Each read runs on a joined thread with a bound, so a
regression fails instead of hanging the suite. The Windows rows simulate the platform and the
refusal, as ``test_save_replace_retry.py`` does for the other save sites.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents.memory_persistence import load_working_memory
from fsm_llm.agents.python_tools import PythonToolLoader
from fsm_llm.agents.semantic_memory import SemanticMemoryStore
from fsm_llm.core.verify.upgrade import _replace_file
from fsm_llm.engine.session import EventLogSessionStore, FileSessionStore
from fsm_llm.eval.config import EvalConfig
from fsm_llm.eval.examples import discover_examples
from fsm_llm.meta.exceptions import OutputError
from fsm_llm.meta.output import save_artifact
from fsm_llm.monitor.instance_manager.examples import read_json_file
from fsm_llm.okf.writer import _atomic_write as okf_atomic_write
from fsm_llm.runtime import EventLog, LogCorruptError
from tests.conftest import symlink_or_skip

_BOUND_SECONDS = 5.0


def _fifo(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(path)
    return path


def _bounded(fifo: Path, call: Callable[[], Any]) -> Any:
    """``call()`` on a thread: its value, or its exception raised here. A call still running
    after the bound is blocked on *fifo*: it is released with an end of file and fails."""
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = call()
        except BaseException as exc:
            box["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(_BOUND_SECONDS)
    if thread.is_alive():
        deadline = time.monotonic() + _BOUND_SECONDS
        while thread.is_alive() and time.monotonic() < deadline:
            try:
                os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            except OSError:
                pass
            thread.join(0.05)
        pytest.fail(f"the read blocked on the FIFO {fifo.name}")
    if "error" in box:
        raise box["error"]
    return box.get("value")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="a FIFO needs POSIX")
class TestAFifoIsRefused:
    def test_file_session_store(self, tmp_path):
        fifo = _fifo(tmp_path / "s1.json")
        store = FileSessionStore(tmp_path)
        assert _bounded(fifo, lambda: store.load("s1")) is None

    def test_legacy_session_file_of_the_event_log_store(self, tmp_path):
        fifo = _fifo(tmp_path / "legacy" / "s1.json")
        store = EventLogSessionStore(
            EventLog(tmp_path / "log"), legacy_dir=tmp_path / "legacy"
        )
        with pytest.raises(LogCorruptError, match="not a regular file"):
            _bounded(fifo, lambda: store.load("s1"))

    def test_semantic_memory_persist_path(self, tmp_path):
        fifo = _fifo(tmp_path / "memories.json")
        with pytest.raises(ValueError, match="not a regular file"):
            _bounded(fifo, lambda: SemanticMemoryStore(persist_path=str(fifo)))
        assert fifo.is_fifo()

    def test_semantic_memory_load(self, tmp_path):
        fifo = _fifo(tmp_path / "memories.json")
        with pytest.raises(ValueError, match="not a regular file"):
            _bounded(fifo, lambda: SemanticMemoryStore.load(str(fifo)))

    def test_load_working_memory(self, tmp_path):
        fifo = _fifo(tmp_path / "wm.json")
        with pytest.raises(OSError, match="not a regular file"):
            _bounded(fifo, lambda: load_working_memory(str(fifo)))

    def test_event_log_blob(self, tmp_path):
        log = EventLog(tmp_path)
        ref = log.put_json({"a": 1})
        hexed = ref.removeprefix("sha256:")
        path = tmp_path / "blobs" / hexed[:2] / hexed[2:]
        path.unlink()
        fifo = _fifo(path)
        with pytest.raises(LogCorruptError, match="not a regular file"):
            _bounded(fifo, lambda: log.get_json(ref))

    def test_event_log_file(self, tmp_path):
        fifo = _fifo(tmp_path / "logs" / "abc.jsonl")
        log = EventLog(tmp_path)
        with pytest.raises(LogCorruptError, match="not a regular file"):
            _bounded(fifo, lambda: list(log.read("abc")))

    def test_prune_keeps_the_blobs(self, tmp_path):
        log = EventLog(tmp_path)
        ref = log.put_json({"a": 1})
        fifo = _fifo(tmp_path / "logs" / "abc.jsonl")
        report = _bounded(fifo, lambda: log.prune(max_logs=100, blob_grace_seconds=0))
        assert report is not None
        assert log.get_json(ref) == {"a": 1}

    def test_monitor_preset_reader(self, tmp_path):
        fifo = _fifo(tmp_path / "bot.json")
        with pytest.raises(OSError, match="not a regular file"):
            _bounded(fifo, lambda: read_json_file(fifo))

    def test_eval_example_discovery(self, tmp_path):
        fifo = _fifo(tmp_path / "basic" / "bot" / "run.py")
        config = EvalConfig(examples_dir=str(tmp_path))
        found = _bounded(fifo, lambda: discover_examples(config))
        assert [(t.name, t.interactive) for t in found] == [("basic/bot", False)]

    def test_python_tool_directory(self, tmp_path):
        fifo = _fifo(tmp_path / "trap.py")
        report = _bounded(fifo, lambda: PythonToolLoader.load_directory(tmp_path))
        assert report.tools == ()
        assert [Path(f).name for f, _ in report.errors] == ["trap.py"]


class TestALinkedStoreFileIsStillFollowed:
    """The session and memory readers followed a link before the FIFO fix and still do."""

    def test_session_file(self, tmp_path):
        store = FileSessionStore(tmp_path / "sessions")
        real = tmp_path / "real.json"
        real.write_text(
            json.dumps(
                {"conversation_id": "c", "fsm_id": "f", "current_state": "start"}
            ),
            encoding="utf-8",
        )
        symlink_or_skip(tmp_path / "sessions" / "s1.json", real)
        loaded = store.load("s1")
        assert loaded is not None and loaded.current_state == "start"

    def test_working_memory_file(self, tmp_path):
        real = tmp_path / "real.json"
        real.write_text("{}", encoding="utf-8")
        link = tmp_path / "link.json"
        symlink_or_skip(link, real)
        assert load_working_memory(str(link)) is not None


class _Refusing:
    """``os.replace`` that refuses *fail* times, then really replaces."""

    def __init__(self, fail: int) -> None:
        self.fail = fail
        self.calls = 0
        self.real = os.replace

    def __call__(self, src, dst, **kwargs):
        self.calls += 1
        if self.calls <= self.fail:
            raise PermissionError(13, "Access is denied")
        return self.real(src, dst, **kwargs)


def _meta(path: Path) -> None:
    save_artifact({"v": "new"}, path)


def _upgrade(path: Path) -> None:
    _replace_file(str(path), {"v": "new"})


def _okf_default(path: Path) -> None:
    okf_atomic_write(path, b'{\n  "v": "new"\n}')


def _okf_mode(path: Path) -> None:
    okf_atomic_write(path, b'{\n  "v": "new"\n}', mode=0o644)


_SITES = [_meta, _upgrade, _okf_default, _okf_mode]


@pytest.mark.parametrize("save", _SITES, ids=lambda f: f.__name__.strip("_"))
class TestTheReplaceIsRetriedOnWindows:
    def _arm(self, monkeypatch, fail: int, platform: str) -> _Refusing:
        replace = _Refusing(fail)
        monkeypatch.setattr(os, "replace", replace)
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        monkeypatch.setattr(sys, "platform", platform)
        return replace

    def test_one_refusal_is_waited_out(self, save, tmp_path, monkeypatch):
        path = tmp_path / "f.json"
        path.write_text("{}", encoding="utf-8")
        with monkeypatch.context() as patched:
            replace = self._arm(patched, 1, "win32")
            save(path)
        assert replace.calls == 2
        assert json.loads(path.read_text(encoding="utf-8")) == {"v": "new"}
        assert os.listdir(tmp_path) == ["f.json"]

    def test_a_refusal_that_stays_keeps_the_old_file(self, save, tmp_path, monkeypatch):
        path = tmp_path / "f.json"
        path.write_text("{}", encoding="utf-8")
        expected = OutputError if save is _meta else PermissionError
        with monkeypatch.context() as patched:
            replace = self._arm(patched, 10_000, "win32")
            with pytest.raises(expected):
                save(path)
        assert replace.calls == 12
        assert path.read_text(encoding="utf-8") == "{}"
        assert os.listdir(tmp_path) == ["f.json"]

    def test_posix_does_not_retry(self, save, tmp_path, monkeypatch):
        path = tmp_path / "f.json"
        path.write_text("{}", encoding="utf-8")
        expected = OutputError if save is _meta else PermissionError
        with monkeypatch.context() as patched:
            replace = self._arm(patched, 10_000, "linux")
            with pytest.raises(expected):
                save(path)
        assert replace.calls == 1
        assert path.read_text(encoding="utf-8") == "{}"
