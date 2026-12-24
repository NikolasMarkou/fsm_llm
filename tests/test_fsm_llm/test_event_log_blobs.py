"""The blob store of the event log: content addressed, write-if-absent."""

from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fsm_llm import fileio
from fsm_llm.runtime import blobs
from fsm_llm.runtime.blobs import BlobStore
from fsm_llm.runtime.events import EventPayloadError, LogCorruptError, LogWriteError
from tests.conftest import current_timing_factor
from tests.test_fsm_llm.event_log_support import child_env


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files(root: Path, suffix: str | None = None) -> list[Path]:
    found = [p for p in (root / "blobs").rglob("*") if p.is_file()]
    if suffix is None:
        return [p for p in found if p.suffix != ".tmp"]
    return [p for p in found if p.suffix == suffix]


@pytest.fixture
def store(tmp_path: Path) -> BlobStore:
    return BlobStore(tmp_path)


class TestContentAddress:
    @pytest.mark.parametrize(
        "data", [b"", b"a\r\nb\x00\n", bytes(range(256))], ids=["empty", "crlf", "all"]
    )
    def test_any_bytes_round_trip_under_their_hash(
        self, store: BlobStore, tmp_path: Path, data: bytes
    ) -> None:
        ref, digest = store.put(data), _digest(data)
        assert ref == f"sha256:{digest}"
        assert store.get(ref) == data
        (path,) = _files(tmp_path)
        assert path == tmp_path / "blobs" / digest[:2] / digest[2:]
        assert path.read_bytes() == data  # no newline translation on disk (O_BINARY)

    def test_put_json_refuses_what_the_event_encoder_refuses(
        self, store: BlobStore, tmp_path: Path
    ) -> None:
        deep: Any = []
        for _ in range(100_000):
            deep = [deep]
        for bad in (deep, float("nan"), {1, 2}, object()):
            with pytest.raises(EventPayloadError):
                store.put_json({"x": bad})
        assert not (tmp_path / "blobs").exists()

    def test_the_size_cap_is_refused_before_any_write(
        self, store: BlobStore, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setattr(blobs, "MAX_BLOB_BYTES", 10)
        assert store.put(b"x" * 10)
        with pytest.raises(EventPayloadError, match="blob"):
            store.put(b"x" * 11)
        with pytest.raises(EventPayloadError, match="bytes"):
            store.put("text")  # type: ignore[arg-type]
        assert len(_files(tmp_path)) == 1


class TestRefsAndTampering:
    def test_a_tampered_or_missing_blob_is_refused_on_read(
        self, store: BlobStore
    ) -> None:
        ref = store.put(b"abcdef")
        store.path_for(ref).write_bytes(
            b"abcdeX"
        )  # same size: only the re-hash sees it
        with pytest.raises(LogCorruptError, match="hash"):
            store.get(ref)
        store.path_for(ref).unlink()
        with pytest.raises(LogCorruptError, match="missing"):
            store.get(ref)
        assert not store.exists(ref)

    def test_a_blob_over_the_cap_on_disk_is_refused_without_reading_it_all(
        self, store: BlobStore, monkeypatch
    ) -> None:
        ref = store.put(b"x" * 4)
        monkeypatch.setattr(blobs, "MAX_BLOB_BYTES", 3)
        asked: list[int] = []
        real_open = fileio.open_bytes

        class Spy:
            def __init__(self, handle: Any) -> None:
                self.handle = handle

            def __enter__(self) -> Spy:
                return self

            def __exit__(self, *exc: object) -> None:
                self.handle.close()

            def read(self, size: int = -1) -> bytes:
                asked.append(size)
                return self.handle.read(size)  # type: ignore[no-any-return]

        monkeypatch.setattr(
            fileio, "open_bytes", lambda p, **kw: Spy(real_open(p, **kw))
        )
        with pytest.raises(LogCorruptError, match="cap"):
            store.get(ref)
        assert asked == [4]  # the cap plus one, never the whole file


class TestWriteIfAbsent:
    def test_another_oserror_is_a_write_error_and_leaves_no_temp(
        self, store: BlobStore, tmp_path: Path, monkeypatch
    ) -> None:
        def broken(src: str, dst: str) -> None:
            raise OSError(28, "no space")

        monkeypatch.setattr(blobs, "_replace", broken)
        with pytest.raises(LogWriteError):
            store.put(b"payload")
        assert _files(tmp_path, ".tmp") == [] and _files(tmp_path) == []

    def test_the_source_uses_no_symlink(self) -> None:
        tree = ast.parse(Path(blobs.__file__).read_text(encoding="utf-8"))
        assert not [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and n.attr in {"symlink", "link"}
        ]


class TestAWinnerHiddenForAMoment:
    """After a refused replace the winner's file may be unreadable for a moment on win32."""

    def _hide(
        self,
        monkeypatch,
        store: BlobStore,
        *,
        platform: str,
        winner: bytes | None = b"payload",
        hidden: int | None = 3,
    ) -> tuple[list[float], list[Path]]:
        """Patch time, platform, replace and read; return (sleeps, reads) as they fill."""
        sleeps: list[float] = []
        reads: list[Path] = []
        real_read = blobs._read

        def lose(src: str, dst: str) -> None:
            if winner is not None:
                Path(dst).write_bytes(winner)
            raise PermissionError(13, "simulated: a replace is in flight")

        def read(path: Path) -> bytes:
            reads.append(path)
            if hidden is None or len(reads) <= hidden:
                raise PermissionError(13, "simulated: sharing violation")
            return real_read(path)

        monkeypatch.setattr(blobs, "_replace", lose)
        monkeypatch.setattr(blobs, "_read", read)
        monkeypatch.setattr(
            blobs, "time", SimpleNamespace(sleep=sleeps.append), raising=False
        )
        monkeypatch.setattr(
            blobs, "sys", SimpleNamespace(platform=platform), raising=False
        )
        return sleeps, reads

    def test_a_persistent_refusal_with_no_target_raises_after_at_most_20_tries(
        self, store: BlobStore, tmp_path: Path, monkeypatch
    ) -> None:
        sleeps, reads = self._hide(
            monkeypatch, store, platform="win32", winner=None, hidden=None
        )
        with pytest.raises(LogWriteError, match="PermissionError"):
            store.put(b"payload")
        assert len(reads) == 20 and len(sleeps) == 19 and sum(sleeps) < 0.1
        assert _files(tmp_path, ".tmp") == [] and _files(tmp_path) == []


PAYLOADS = 100
CHILD = """
import sys
from fsm_llm.runtime.blobs import BlobStore
store = BlobStore(sys.argv[1])
print("ready", flush=True)
sys.stdin.readline()
for i in range(100):
    store.put(i.to_bytes(4, "big") * 50)
"""


class TestRaces:
    def test_two_processes_racing_on_the_same_payloads_leave_one_file_each(
        self, store: BlobStore, tmp_path: Path
    ) -> None:
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", CHILD, str(tmp_path)],
                env=child_env(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            for _ in range(2)
        ]
        watchdog = threading.Timer(
            50 * current_timing_factor(), lambda: [p.kill() for p in procs]
        )
        watchdog.start()
        try:
            for p in procs:  # both imported and ready: start them together
                assert p.stdout is not None
                assert p.stdout.readline().strip() == b"ready"
            for p in procs:
                assert p.stdin is not None
                p.stdin.write(b"go\n")
                p.stdin.flush()
            results = [p.communicate() for p in procs]
        finally:
            watchdog.cancel()
            for p in procs:
                p.kill()
                p.wait()
        assert [p.returncode for p in procs] == [0, 0], results
        assert len(_files(tmp_path)) == PAYLOADS and not _files(tmp_path, ".tmp")
        for i in range(PAYLOADS):
            data = i.to_bytes(4, "big") * 50
            assert store.get(f"sha256:{_digest(data)}") == data
