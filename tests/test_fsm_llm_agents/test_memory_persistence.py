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


class TestWorkingMemoryFileHelpers:
    def test_save_and_load_roundtrip(self, tmp_path):
        path = str(tmp_path / "mem.json")
        save_working_memory(_memory(), path)
        loaded = load_working_memory(path)
        assert loaded.get(BUFFER_CORE, "name") == "Ada"
        assert loaded.get(BUFFER_CORE, "lang") == "Python"

    def test_save_creates_parent_dirs(self, tmp_path):
        path = str(tmp_path / "nested" / "deep" / "mem.json")
        save_working_memory(_memory(), path)
        assert load_working_memory(path).get(BUFFER_CORE, "name") == "Ada"

    def test_custom_hidden_buffers_survive_the_file_round_trip(self, tmp_path):
        """fsm_llm.memory D-021: these two helpers call
        WorkingMemory.to_dict()/from_dict() with NO hidden_buffers kwarg at
        all -- exactly the caller shape D-021 fixed. Before that fix, a
        custom hidden-buffer set silently reset to DEFAULT_HIDDEN_BUFFERS on
        every reload through this file-backed path."""
        memory = WorkingMemory(
            buffers=("core", "secret"), hidden_buffers=frozenset({"secret"})
        )
        memory.set(BUFFER_CORE, "name", "Ada")
        memory.set("secret", "token", "sk-xyz")

        path = str(tmp_path / "mem_hidden.json")
        save_working_memory(memory, path)
        loaded = load_working_memory(path)

        assert loaded.get("secret", "token") == "sk-xyz"
        all_data = loaded.get_all_data()
        assert "token" not in all_data, "the restored buffer was not hidden"
        assert "name" in all_data


class _SecretBearing:
    """An object whose ``str()`` would leak a secret if written to disk."""

    def __str__(self) -> str:
        return "sk-live-SECRET-TOKEN"


class TestSaveNeverStrsArbitraryObjects:
    """plan-2026-09-22T080837-8b258a25 D-039: the WorkingMemory file writer
    shares ``fsm_llm.engine.session``'s default hook instead of ``default=str``."""

    def test_object_is_written_as_a_type_placeholder(self, tmp_path):
        import datetime
        import json

        m = WorkingMemory()
        m.set(BUFFER_CORE, "creds", _SecretBearing())
        m.set(BUFFER_CORE, "when", datetime.date(2026, 9, 22))
        path = tmp_path / "mem.json"
        save_working_memory(m, str(path))
        text = path.read_text(encoding="utf-8")
        assert "SECRET" not in text
        core = json.loads(text)[BUFFER_CORE]
        assert core["creds"] == "<redacted:_SecretBearing>"
        assert core["when"] == "2026-09-22"


class TestMemorySessionStore:
    def test_requires_base_or_directory(self):
        with pytest.raises(ValueError):
            MemorySessionStore()

    def test_session_state_roundtrip(self, tmp_path):
        store = MemorySessionStore(directory=str(tmp_path))
        store.save("sess1", _state())
        loaded = store.load("sess1")
        assert loaded is not None
        assert loaded.context_data == {"k": "v"}

    def test_memory_roundtrip(self, tmp_path):
        store = MemorySessionStore(directory=str(tmp_path))
        store.save_memory("sess1", _memory())
        mem = store.load_memory("sess1")
        assert mem is not None
        assert mem.get(BUFFER_CORE, "lang") == "Python"

    def test_load_memory_absent_returns_none(self, tmp_path):
        store = MemorySessionStore(directory=str(tmp_path))
        assert store.load_memory("nope") is None

    def test_save_and_load_together(self, tmp_path):
        store = MemorySessionStore(directory=str(tmp_path))
        store.save_session_with_memory("sess1", _state(), _memory())
        state, mem = store.load_session_with_memory("sess1")
        assert state is not None and mem is not None
        assert state.current_state == "start"
        assert mem.get(BUFFER_CORE, "name") == "Ada"

    def test_delete_removes_both(self, tmp_path):
        store = MemorySessionStore(directory=str(tmp_path))
        store.save_session_with_memory("sess1", _state(), _memory())
        assert store.delete("sess1") is True
        assert store.load("sess1") is None
        assert store.load_memory("sess1") is None

    def test_list_sessions_delegates(self, tmp_path):
        store = MemorySessionStore(directory=str(tmp_path))
        store.save("sess1", _state("sess1"))
        store.save("sess2", _state("sess2"))
        assert set(store.list_sessions()) == {"sess1", "sess2"}

    def test_rejects_unsafe_session_id(self, tmp_path):
        store = MemorySessionStore(directory=str(tmp_path))
        with pytest.raises(ValueError):
            store.save_memory("../evil", _memory())

    def test_base_store_directory_is_where_the_memory_goes(self, tmp_path, monkeypatch):
        from fsm_llm.engine.session import FileSessionStore

        workdir = tmp_path / "cwd"
        workdir.mkdir()
        monkeypatch.chdir(workdir)
        custom = tmp_path / "custom"
        store = MemorySessionStore(base=FileSessionStore(custom))
        store.save_memory("sess1", _memory())
        assert (custom / "_memory" / "sess1.mem.json").is_file()
        assert not (workdir / "sessions").exists()

    def test_an_explicit_directory_still_wins_over_the_base_directory(self, tmp_path):
        from fsm_llm.engine.session import FileSessionStore

        store = MemorySessionStore(
            base=FileSessionStore(tmp_path / "base"), directory=tmp_path / "mem"
        )
        store.save_memory("sess1", _memory())
        assert (tmp_path / "mem" / "_memory" / "sess1.mem.json").is_file()

    def test_a_base_store_without_a_directory_needs_one(self):
        from fsm_llm.engine.session import SessionStore

        class _InMemory(SessionStore):
            def save(self, session_id, state):
                pass

            def load(self, session_id):
                return None

            def delete(self, session_id):
                return False

            def list_sessions(self):
                return []

        with pytest.raises(ValueError, match="directory"):
            MemorySessionStore(base=_InMemory())


class TestSessionIdAndDurabilityParityWithFileSessionStore:
    """F-XD-13: same id rule and same fsync as ``FileSessionStore``."""

    @pytest.mark.parametrize("bad", ["abc\n", "abc\n\n", "\n"])
    def test_a_trailing_newline_is_refused_like_the_file_store(self, tmp_path, bad):
        from fsm_llm.engine.session import FileSessionStore

        with pytest.raises(ValueError):
            FileSessionStore(str(tmp_path))._path(bad)
        with pytest.raises(ValueError):
            MemorySessionStore(directory=str(tmp_path)).save_memory(bad, _memory())

    def test_the_temp_file_is_synced_before_the_rename(self, tmp_path, monkeypatch):
        import fsm_llm.agents.memory_persistence as mp

        synced = []
        real_replace = os.replace

        def fake_fsync(fd):
            synced.append(fd)

        def checking_replace(src, dst):
            assert synced, "os.replace ran before any fsync"
            real_replace(src, dst)

        monkeypatch.setattr(mp.os, "fsync", fake_fsync)
        monkeypatch.setattr(mp.os, "replace", checking_replace)
        save_working_memory(_memory(), str(tmp_path / "mem.json"))
        assert len(synced) == 1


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

    def test_valid_session_ids(self):
        """Valid session IDs are accepted."""
        import tempfile

        from fsm_llm.engine.session import FileSessionStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FileSessionStore(tmpdir)
            # These should not raise
            store._path("abc-123")
            store._path("session_456")
            store._path("Conv-ID-789")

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
