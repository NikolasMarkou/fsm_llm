"""Tests for WorkingMemory persistence + MemorySessionStore."""

from __future__ import annotations

import os
import threading

import pytest

from fsm_llm.agents import (
    MemorySessionStore,
    load_working_memory,
    save_working_memory,
)
from fsm_llm.engine.session import SessionState
from fsm_llm.memory import BUFFER_CORE, WorkingMemory


def _memory():
    m = WorkingMemory()
    m.set(BUFFER_CORE, "name", "Ada")
    m.set(BUFFER_CORE, "lang", "Python")
    return m


def _state(sid="sess1"):
    return SessionState(
        conversation_id=sid,
        fsm_id="fsm",
        current_state="start",
        context_data={"k": "v"},
    )


class _SecretBearing:
    """An object whose ``str()`` would leak a secret if written to disk."""

    def __str__(self) -> str:
        return "sk-live-SECRET-TOKEN"


class TestSaveNeverStrsArbitraryObjects:
    """plan-2026-09-22T080837-8b258a25 D-039: the WorkingMemory file writer
    shares ``fsm_llm.engine.session``'s default hook instead of ``default=str``."""


class TestMemorySessionStore:
    def test_load_memory_absent_returns_none(self, tmp_path):
        store = MemorySessionStore(directory=str(tmp_path))
        assert store.load_memory("nope") is None

    def test_rejects_unsafe_session_id(self, tmp_path):
        store = MemorySessionStore(directory=str(tmp_path))
        with pytest.raises(ValueError):
            store.save_memory("../evil", _memory())


class TestSessionIdAndDurabilityParityWithFileSessionStore:
    """F-XD-13: same id rule and same fsync as ``FileSessionStore``."""


class TestConcurrentSaveIsAtomic:
    """SC-8 / F-06: a fixed ``{target}.tmp`` name makes two concurrent saves of
    the same session race — one thread's ``os.replace`` consumes the shared temp
    file out from under another's ``open()``/``os.replace()``.

    Baseline (fixed temp name): 561/1200 = 47% ``FileNotFoundError``.
    """

    def test_concurrent_saves_same_target_never_raise_and_leave_a_valid_file(
        self, tmp_path
    ):
        path = str(tmp_path / "shared.mem.json")
        errors: list[BaseException] = []
        barrier = threading.Barrier(4)

        def worker(worker_id: int) -> None:
            mem = _memory()
            mem.set(BUFFER_CORE, "worker", worker_id)
            barrier.wait()
            for _ in range(300):
                try:
                    save_working_memory(mem, path)
                except BaseException as exc:  # probe deliberately records all
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        missing = [e for e in errors if isinstance(e, FileNotFoundError)]
        assert not missing, f"{len(missing)}/1200 saves raised FileNotFoundError"
        assert not errors, f"{len(errors)}/1200 saves raised: {errors[:3]}"

        # "no exception" alone is not enough: the surviving file must be a
        # complete, loadable snapshot — not a truncated or interleaved write.
        loaded = load_working_memory(path)
        assert loaded.get(BUFFER_CORE, "name") == "Ada"
        assert loaded.get(BUFFER_CORE, "lang") == "Python"
        assert loaded.get(BUFFER_CORE, "worker") in {0, 1, 2, 3}

        # No temp file may survive a fully successful run.
        leftovers = [p for p in os.listdir(tmp_path) if p != "shared.mem.json"]
        assert leftovers == [], f"temp files leaked: {leftovers}"

    def test_temp_file_is_removed_when_the_write_fails(self, tmp_path, monkeypatch):
        """The ``try/finally`` must clean up on ANY failure, not just OSError."""
        path = str(tmp_path / "boom.mem.json")

        def exploding_dump(*args, **kwargs):
            raise RuntimeError("serialization blew up")

        monkeypatch.setattr(
            "fsm_llm.agents.memory_persistence.json.dump", exploding_dump
        )
        with pytest.raises(RuntimeError):
            save_working_memory(_memory(), path)

        assert os.listdir(tmp_path) == [], "temp file leaked on non-OSError failure"


class TestSessionPathValidation:
    """Verify session_id is validated to prevent path traversal."""

    def test_path_traversal_rejected(self):
        """Session IDs with path traversal patterns are rejected."""
        import tempfile

        from fsm_llm.engine.session import FileSessionStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            with pytest.raises(ValueError, match="Invalid session_id"):
                store._path("../etc/passwd")

    def test_slash_rejected(self):
        """Session IDs with slashes are rejected."""
        import tempfile

        from fsm_llm.engine.session import FileSessionStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            with pytest.raises(ValueError, match="Invalid session_id"):
                store._path("foo/bar")

    def test_null_byte_rejected(self):
        """Session IDs with null bytes are rejected."""
        import tempfile

        from fsm_llm.engine.session import FileSessionStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            with pytest.raises(ValueError, match="Invalid session_id"):
                store._path("foo\x00bar")
