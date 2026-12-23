"""
Tests for ``fsm_llm.synthesis.library``: the content-addressed procedure store,
its lifecycle edge table, atomic writes, fail-loud corruption handling and the
signature-first retrieval.
"""

import contextlib
import json
import threading
import time
from pathlib import Path
from typing import Any, ClassVar

import pytest

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.synthesis import SynthesisError, library
from fsm_llm.synthesis.exceptions import LibraryError
from fsm_llm.synthesis.library import FSMLibrary
from tests.conftest import symlink_or_skip

GOAL = "book a table for dinner"


def _fsm(name: str = "Collect", tool: str | None = None) -> FSMDefinition:
    first: dict[str, Any] = {
        "id": "a",
        "description": "a",
        "conversation": {
            "purpose": "p",
        },
        "transitions": [{"target_state": "b", "description": "go"}],
    }
    if tool:
        first["llm"] = {"tools": [{"type": "function", "function": {"name": tool}}]}
    return FSMDefinition(
        name=name,
        description="d",
        initial_state="a",
        states={
            "a": first,
            "b": {
                "id": "b",
                "description": "b",
                "conversation": {
                    "purpose": "p",
                },
            },
        },
    )


def _put(lib: FSMLibrary, name: str = "Collect", **kw: Any) -> library.LibraryRecord:
    kw.setdefault("goal", GOAL)
    kw.setdefault("inputs_required", ["party"])
    kw.setdefault("return_keys", ["slot"])
    return lib.put(_fsm(name), **kw)


@pytest.fixture
def lib(tmp_path: Path) -> FSMLibrary:
    return FSMLibrary(tmp_path / "lib")


def _files(lib: FSMLibrary) -> list[str]:
    return sorted(
        p.relative_to(lib.root).as_posix() for p in lib.root.rglob("*") if p.is_file()
    )


class TestPut:
    def test_approved_by_is_recorded_and_added_once_to_an_existing_record(
        self, lib: FSMLibrary
    ):
        first = _put(lib, lifecycle="verified")
        assert first.provenance["approved_by"] is None
        added = _put(lib, lifecycle="verified", approved_by="reviewer")
        assert added.provenance["approved_by"] == "reviewer"
        assert added.lifecycle == "verified" and added.stats == first.stats
        kept = _put(lib, approved_by="someone else")  # never overwritten
        assert kept.provenance["approved_by"] == "reviewer"
        assert lib.get_record(first.digest) == added
        fresh = _put(lib, "Other", approved_by="  x\x00y  ")
        assert fresh.provenance["approved_by"] == "xy" and fresh.lifecycle == "draft"


class TestLifecycle:
    _OPS = ("verify", "approve", "deprecate")
    _LEGAL: ClassVar[dict[tuple[str, str], str]] = {
        ("draft", "verify"): "verified",
        ("verified", "approve"): "trusted",
        ("draft", "deprecate"): "deprecated",
        ("verified", "deprecate"): "deprecated",
        ("trusted", "deprecate"): "deprecated",
    }

    @staticmethod
    def _call(lib: FSMLibrary, digest: str, op: str):
        return getattr(lib, op)(digest, *(("alice",) if op == "approve" else ()))

    def test_approve_records_who_and_needs_a_name(self, lib: FSMLibrary):
        rec = _put(lib, lifecycle="verified")
        with pytest.raises(SynthesisError):
            lib.approve(rec.digest, "  ")
        assert lib.approve(rec.digest, "alice").provenance["approved_by"] == "alice"

    def test_record_run_trusts_a_verified_entry_at_the_threshold(self, lib: FSMLibrary):
        v = _put(lib, lifecycle="verified")
        d = _put(lib, "Draft")
        for _ in range(2):
            lib.record_run(v.digest, True, trust_after_successes=3)
            lib.record_run(d.digest, True, trust_after_successes=3)
        lib.record_run(v.digest, False, trust_after_successes=3)
        assert lib.get_record(v.digest).lifecycle == "verified"
        done = lib.record_run(v.digest, True, trust_after_successes=3)
        assert (done.lifecycle, done.stats) == ("trusted", {"runs": 4, "successes": 3})
        assert (
            lib.record_run(d.digest, True, trust_after_successes=1).lifecycle == "draft"
        )

    def test_a_repaired_child_is_never_trusted_by_count_only_approve_does(
        self, lib: FSMLibrary
    ):
        """D-038 item 4, D-062: a record with `repair` provenance."""
        parent = _put(lib, lifecycle="verified")
        child = lib.put(
            _fsm("Child"),
            goal=GOAL,
            inputs_required=["party"],
            return_keys=["slot"],
            lifecycle="verified",
            parent=parent.digest,
            repair="ab" * 32,
        )
        for _ in range(4):
            out = lib.record_run(child.digest, True, trust_after_successes=1)
        assert (out.lifecycle, out.stats["successes"]) == ("verified", 4)
        assert out.provenance["approved_by"] is None
        assert lib.approve(child.digest, "alice").lifecycle == "trusted"
        # the control: the parent, with no repair provenance, still earns it
        assert (
            lib.record_run(parent.digest, True, trust_after_successes=1).lifecycle
            == "trusted"
        )

    def test_record_run_without_a_threshold_never_trusts(self, lib: FSMLibrary):
        rec = _put(lib, lifecycle="verified")
        for _ in range(5):
            out = lib.record_run(rec.digest, True)
        assert (out.lifecycle, out.stats["successes"]) == ("verified", 5)
        lib.deprecate(rec.digest)
        assert lib.record_run(rec.digest, False).stats["runs"] == 6


class TestSafety:
    def test_root_that_is_a_file_is_refused(self, tmp_path: Path):
        (tmp_path / "f").write_text("x", encoding="utf-8")
        with pytest.raises(LibraryError):
            FSMLibrary(tmp_path / "f")

    def test_a_failed_second_write_keeps_the_first_file_whole(
        self, lib: FSMLibrary, monkeypatch
    ):
        rec = _put(lib)
        before = (lib.root / "records" / f"{rec.digest}.json").read_bytes()
        monkeypatch.setattr(library.os, "replace", lambda *_a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            lib.record_run(rec.digest, True)
        monkeypatch.undo()
        assert (lib.root / "records" / f"{rec.digest}.json").read_bytes() == before
        assert not [f for f in _files(lib) if f.endswith(".tmp")]

    def test_a_record_with_an_extra_provenance_key_is_still_corrupt(self, lib):
        rec = _put(lib, lifecycle="verified")
        path = lib.root / "records" / f"{rec.digest}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["provenance"]["extra"] = "x"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(LibraryError, match="corrupt record"):
            lib.get_record(rec.digest)

    def test_a_corrupt_record_is_never_overwritten(self, lib: FSMLibrary):
        rec = _put(lib)
        path = lib.root / "records" / f"{rec.digest}.json"
        path.write_text('{"digest": "torn', encoding="utf-8")
        for act in (
            lambda: _put(lib),
            lambda: lib.record_run(rec.digest, True),
            lambda: lib.get_record(rec.digest),
            lambda: lib.search(
                GOAL,
                inputs_available=[],
                return_keys=[],
                tools_allowed=[],
                min_lifecycle="draft",
            ),
            lambda: _put(lib, "Child", parent=rec.digest),
        ):
            with pytest.raises(LibraryError):
                act()
        assert path.read_text(encoding="utf-8") == '{"digest": "torn'

    def test_a_record_filed_under_another_digest_is_refused(self, lib: FSMLibrary):
        a, b = _put(lib), _put(lib, "Other")
        text = (lib.root / "records" / f"{a.digest}.json").read_text(encoding="utf-8")
        (lib.root / "records" / f"{b.digest}.json").write_text(text, encoding="utf-8")
        with pytest.raises(LibraryError, match="another digest"):
            lib.get_record(b.digest)

    def test_a_definition_that_does_not_hash_to_its_name_is_refused(
        self, lib: FSMLibrary
    ):
        rec = _put(lib)
        path = lib.root / "definitions" / f"{rec.digest}.json"
        path.write_text(
            path.read_text(encoding="utf-8").replace('"Collect"', '"Hacked"'),
            encoding="utf-8",
        )
        with pytest.raises(LibraryError, match="does not match"):
            lib.get_definition(rec.digest)
        with pytest.raises(LibraryError):
            _put(lib)  # same digest again: the bad file is not repaired by a put
        assert '"Hacked"' in path.read_text(encoding="utf-8")

    def test_a_definition_that_is_not_a_definition_is_refused(self, lib: FSMLibrary):
        import hashlib

        raw = b'{"name": "x"}'
        digest = hashlib.sha256(raw).hexdigest()
        (lib.root / "definitions").mkdir(parents=True)
        (lib.root / "definitions" / f"{digest}.json").write_bytes(raw)
        with pytest.raises(LibraryError, match="corrupt definition"):
            lib.get_definition(digest)

    def test_unknown_digest_is_a_library_error(self, lib: FSMLibrary):
        for get in (lib.get_record, lib.get_definition):
            with pytest.raises(LibraryError, match="no "):
                get("0" * 64)

    def test_symlinked_entries_are_refused(self, lib: FSMLibrary, tmp_path: Path):
        rec = _put(lib)
        path = lib.root / "records" / f"{rec.digest}.json"
        elsewhere = tmp_path / "copy.json"
        elsewhere.write_bytes(path.read_bytes())
        path.unlink()
        symlink_or_skip(path, elsewhere)
        with pytest.raises(LibraryError, match="refuses a link"):
            lib.get_record(rec.digest)

    def test_a_directory_symlinked_outside_the_root_is_refused(
        self, lib: FSMLibrary, tmp_path: Path
    ):
        outside = tmp_path / "outside"
        outside.mkdir()
        lib.root.mkdir()
        symlink_or_skip(lib.root / "records", outside)
        with pytest.raises(LibraryError):
            _put(lib)
        assert list(outside.iterdir()) == []

    def test_an_unreadable_records_dir_is_a_library_error(self, lib: FSMLibrary):
        lib.root.mkdir()
        (lib.root / "records").write_text("not a dir", encoding="utf-8")
        with pytest.raises(LibraryError):
            lib.search(
                GOAL,
                inputs_available=[],
                return_keys=[],
                tools_allowed=[],
                min_lifecycle="draft",
            )

    def test_a_stray_json_that_is_no_digest_fails_loud(self, lib: FSMLibrary):
        _put(lib)
        (lib.root / "records" / "notes.json").write_text("{}", encoding="utf-8")
        with pytest.raises(LibraryError, match="invalid digest"):
            lib.search(
                GOAL,
                inputs_available=["party"],
                return_keys=[],
                tools_allowed=[],
                min_lifecycle="draft",
            )


class TestNoSizeCap:
    """A library file has no size limit: a record 0.16.0 wrote must keep loading, and one
    file that could not be read would fail every search of the library."""

    OVER = 64 * 2**20 + 1


class TestConcurrency:
    """Eight writers on one record; the lock makes the count exact."""

    @staticmethod
    def _hammer(lib: FSMLibrary, digest: str, monkeypatch) -> int:
        real = FSMLibrary._read_record

        def slow(self, d):  # widen the read-modify-write window
            out = real(self, d)
            time.sleep(0.002)
            return out

        monkeypatch.setattr(FSMLibrary, "_read_record", slow)
        threads = [
            threading.Thread(
                target=lambda: [lib.record_run(digest, True) for _ in range(5)]
            )
            for _ in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        monkeypatch.undo()
        return lib.get_record(digest).stats["runs"]

    def test_negative_control_without_the_lock_counts_are_lost(
        self, lib: FSMLibrary, monkeypatch
    ):
        rec = _put(lib)
        lib._lock = contextlib.nullcontext()  # type: ignore[assignment]
        assert self._hammer(lib, rec.digest, monkeypatch) < 40


class TestSearch:
    @staticmethod
    def _q(lib: FSMLibrary, goal: str = GOAL, **kw: Any):
        kw.setdefault("inputs_available", ["party", "date"])
        kw.setdefault("return_keys", ["slot"])
        kw.setdefault("tools_allowed", [])
        kw.setdefault("min_lifecycle", "draft")
        return lib.search(goal, **kw)

    def test_empty_library(self, lib: FSMLibrary):
        assert self._q(lib) == []

    def test_min_lifecycle_orders_draft_verified_trusted(self, lib: FSMLibrary):
        d, v = _put(lib), _put(lib, "V", lifecycle="verified")
        t = _put(lib, "T", lifecycle="verified")
        lib.approve(t.digest, "alice")
        got = lambda m: {h.record.digest for h in self._q(lib, min_lifecycle=m)}  # noqa: E731
        assert got("draft") == {d.digest, v.digest, t.digest}
        assert got("verified") == {v.digest, t.digest}
        assert got("trusted") == {t.digest}


def _child(lib: FSMLibrary, parent: library.LibraryRecord, **kw: Any):
    """A second definition stored as a repair of ``parent`` (same goal)."""
    kw.setdefault("goal", GOAL)
    return lib.put(
        _fsm("Collect2"),
        inputs_required=["party"],
        return_keys=["slot"],
        lifecycle="verified",
        parent=parent.digest,
        **kw,
    )


class TestRepairLineage:
    def test_a_tie_returns_the_child_of_a_crash_between_the_two_writes(self, lib):
        parent = _put(lib, lifecycle="verified")
        child = _child(lib, parent)
        assert (parent.version, child.version) == ("1.0", "1.1")
        hits = TestSearch._q(lib, min_lifecycle="verified")
        assert [h.record.digest for h in hits] == [child.digest, parent.digest]
        assert hits[0].score == hits[1].score

    def test_deprecate_can_leave_a_trusted_record_alone(self, lib):
        rec = _put(lib, lifecycle="verified")
        lib.approve(rec.digest, "boss")
        assert lib.deprecate(rec.digest, keep_trusted=True).lifecycle == "trusted"
        assert lib.get_record(rec.digest).lifecycle == "trusted"
        other = _put(lib, "Other", lifecycle="verified")
        assert lib.deprecate(other.digest, keep_trusted=True).lifecycle == "deprecated"
        assert lib.deprecate(rec.digest).lifecycle == "deprecated"  # explicit call

    def test_deprecate_keep_trusted_is_idempotent_on_a_deprecated_record(self, lib):
        rec = _put(lib, lifecycle="verified")
        lib.deprecate(rec.digest)
        assert lib.deprecate(rec.digest, keep_trusted=True).lifecycle == "deprecated"
        with pytest.raises(LibraryError):  # the plain call still refuses the edge
            lib.deprecate(rec.digest)
