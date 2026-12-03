"""Tests for ``fsm_llm.okf.editing``: byte-faithful editing of one OKF concept file.

Every refusal row asserts the code, a message that names no path, and a directory tree
that is byte-identical afterwards (no temp file, no new folder). Every accepted save is
followed by a ``load_bundle`` that lists the concept with no error issue in the bundle
(plan f6945fe6, D-002, D-004, D-011, D-012). The bundles are copies of
``tests/fixtures/knowledge/okf/demo``; the fixture itself is never written.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import fsm_llm.okf.editing as okf_editing
import fsm_llm.okf.writer as okf_writer
from fsm_llm.constants import FILE_EDIT_CODES, OKF_MAX_DEPTH, OKF_MAX_FILE_BYTES
from fsm_llm.core.definitions import OKFError
from fsm_llm.okf import (
    bundle_path,
    check_bundle,
    check_concept_text,
    create_bundle,
    delete_concept_file,
    list_bundles,
    load_bundle,
    read_concept_file,
    save_concept_file,
)
from tests.conftest import (
    posix_only,
    run_unless_fifo_blocks,
    skip_if_root,
    symlink_or_skip,
)

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "knowledge" / "okf"
_DOC = "---\ntype: Note\ntitle: A note\n---\nThe body.\n"

Snapshot = dict[str, tuple[str, Any, int]]


def _snapshot(root: Path) -> Snapshot:
    """Every entry under *root* (links not followed): kind, content or target, mode."""
    found: Snapshot = {}
    for here, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(here) / name
            info = os.lstat(path)
            rel = path.relative_to(root).as_posix()
            mode = stat.S_IMODE(info.st_mode)
            if stat.S_ISLNK(info.st_mode):
                found[rel] = ("link", os.readlink(path), 0)
            elif stat.S_ISDIR(info.st_mode):
                found[rel] = ("dir", None, mode)
            elif stat.S_ISREG(info.st_mode):
                found[rel] = ("file", path.read_bytes(), mode)
            else:
                found[rel] = ("other", None, mode)
    return found


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _refused(root: Path, code: str, call: Callable[[], object]) -> OKFError:
    """*call* raises ``OKFError`` with *code*, names no path and changes nothing."""
    before = _snapshot(root)
    with pytest.raises(OKFError) as caught:
        call()
    assert caught.value.details["code"] == code, caught.value
    assert code in FILE_EDIT_CODES
    assert str(root) not in str(caught.value)
    assert root.name not in str(caught.value)
    assert _snapshot(root) == before
    return caught.value


def _loads_clean(bundle: Path, concept_id: str) -> None:
    loaded = load_bundle(bundle)
    assert concept_id in loaded
    errors = [i for i in check_bundle(loaded) if i.severity == "error"]
    assert errors == []


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A root holding a fresh copy of the demo bundle."""
    base = tmp_path / "knowledge-root"
    shutil.copytree(_FIXTURE, base)
    return base


@pytest.fixture
def bundle(root: Path) -> Path:
    return bundle_path(root, "demo")


@pytest.fixture
def umask_022() -> Iterator[None]:
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


class TestFixture:
    def test_the_demo_bundle_loads_with_no_error(self) -> None:
        loaded = load_bundle(_FIXTURE / "demo")
        assert {c.id for c in loaded} == {
            "concepts/alpha",
            "concepts/beta",
            "guides/reviewed",
        }
        assert [i for i in check_bundle(loaded) if i.severity == "error"] == []
        assert loaded.get("concepts/beta").flags() == ["stale"]  # type: ignore[union-attr]
        assert loaded.get("guides/reviewed").trust.value == "human-reviewed"  # type: ignore[union-attr]
        assert loaded.outgoing("concepts/alpha") == ["concepts/beta", "guides/reviewed"]


class TestBundles:
    def test_list_keeps_real_safe_folders_and_counts_the_rest(self, root: Path) -> None:
        (root / ".hidden").mkdir()
        (root / "Bad Name").mkdir()
        (root / "UPPER").mkdir()
        (root / "notes.txt").write_text("x", encoding="utf-8")
        (root / "zeta").mkdir()
        symlink_or_skip(root / "linked", root / "demo", target_is_directory=True)

        assert list_bundles(root) == (["demo", "zeta"], 3)
        assert list_bundles(root, limit=1) == (["demo"], 4)

    def test_a_hostile_folder_name_is_not_listed(self, root: Path) -> None:
        hostile = "<img src=x onerror=alert(1)>"
        try:
            (root / hostile).mkdir()
        except OSError:
            pytest.skip("the file system refuses the name")
        assert list_bundles(root) == (["demo"], 1)

    def test_a_missing_root_is_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(OKFError) as caught:
            list_bundles(tmp_path / "nope")
        assert caught.value.details["code"] == "not_found"

    @pytest.mark.parametrize(
        "name", ["Demo", " demo", "demo ", "a/b", "..", ".", "", "x" * 65, "-x", "a b"]
    )
    def test_a_name_that_is_not_its_own_safe_name_is_bad(
        self, root: Path, name: str
    ) -> None:
        _refused(root, "bad_name", lambda: bundle_path(root, name))
        _refused(root, "bad_name", lambda: create_bundle(root, name))

    def test_a_symlinked_bundle_is_refused(self, root: Path) -> None:
        symlink_or_skip(root / "mirror", root / "demo", target_is_directory=True)
        _refused(root, "unsafe_path", lambda: bundle_path(root, "mirror"))
        _refused(
            root,
            "unsafe_path",
            lambda: read_concept_file(root / "mirror", "concepts/alpha"),
        )
        _refused(
            root,
            "unsafe_path",
            lambda: save_concept_file(
                root / "mirror", "concepts/new", _DOC, expected_digest=None
            ),
        )

    def test_create_makes_one_folder_then_refuses_it(self, root: Path) -> None:
        made = create_bundle(root, "fresh")
        assert made == root.resolve() / "fresh" and made.is_dir()
        assert list(made.iterdir()) == []
        _refused(root, "exists", lambda: create_bundle(root, "fresh"))
        (root / "taken").write_text("x", encoding="utf-8")
        _refused(root, "exists", lambda: create_bundle(root, "taken"))

    def test_create_under_a_missing_root_creates_nothing(self, tmp_path: Path) -> None:
        with pytest.raises(OKFError) as caught:
            create_bundle(tmp_path / "nope", "fresh")
        assert caught.value.details["code"] == "not_found"
        assert not (tmp_path / "nope").exists()

    def test_a_missing_bundle_is_not_found(self, root: Path) -> None:
        missing = bundle_path(root, "absent")
        _refused(root, "not_found", lambda: read_concept_file(missing, "a"))
        _refused(
            root,
            "not_found",
            lambda: save_concept_file(missing, "a", _DOC, expected_digest=None),
        )


class TestRead:
    def test_a_concept_is_its_stored_bytes(self, bundle: Path) -> None:
        stored = (bundle / "concepts" / "alpha.md").read_bytes()
        got = read_concept_file(bundle, "concepts/alpha")
        assert got == {
            "text": stored.decode("utf-8"),
            "digest": _digest(stored),
            "editable": True,
            "reason": None,
        }
        assert "# a comment the editor must keep" in got["text"]

    @pytest.mark.parametrize("concept_id", ["index", "log"])
    def test_index_and_log_open_view_only(self, bundle: Path, concept_id: str) -> None:
        got = read_concept_file(bundle, concept_id)
        assert got["editable"] is False and got["reason"] == "reserved"
        assert got["text"] == (bundle / f"{concept_id}.md").read_text(encoding="utf-8")

    def test_a_file_that_is_not_utf8_opens_view_only(self, bundle: Path) -> None:
        raw = b"---\ntype: X\n---\n\xff\xfe broken\n"
        (bundle / "broken.md").write_bytes(raw)
        got = read_concept_file(bundle, "broken")
        assert got["editable"] is False and got["reason"] == "not UTF-8 text"
        assert got["digest"] == _digest(raw) and "�" in got["text"]

    def test_a_missing_concept_is_not_found(self, root: Path, bundle: Path) -> None:
        _refused(root, "not_found", lambda: read_concept_file(bundle, "concepts/nope"))

    def test_a_file_over_the_cap_is_too_large(self, root: Path, bundle: Path) -> None:
        (bundle / "big.md").write_bytes(b"x" * (OKF_MAX_FILE_BYTES + 1))
        _refused(root, "too_large", lambda: read_concept_file(bundle, "big"))

    @pytest.mark.parametrize(
        "concept_id",
        [
            "../demo/concepts/alpha",
            "/etc/passwd",
            "concepts\\alpha",
            ".hidden/x",
            "concepts//alpha",
            "concepts/./alpha",
            "",
            "concepts/al‮pha",
            "a\x00b",
        ],
    )
    def test_an_unsafe_id_is_bad_name(
        self, root: Path, bundle: Path, concept_id: str
    ) -> None:
        _refused(root, "bad_name", lambda: read_concept_file(bundle, concept_id))
        _refused(
            root,
            "bad_name",
            lambda: save_concept_file(bundle, concept_id, _DOC, expected_digest=None),
        )

    def test_a_symlinked_file_is_refused(self, root: Path, bundle: Path) -> None:
        outside = root.parent / "secret.md"
        outside.write_text(_DOC, encoding="utf-8")
        symlink_or_skip(bundle / "leak.md", outside)
        _refused(root, "unsafe_path", lambda: read_concept_file(bundle, "leak"))

    def test_a_symlinked_folder_on_the_way_is_refused(
        self, root: Path, bundle: Path
    ) -> None:
        symlink_or_skip(bundle / "alias", bundle / "concepts", target_is_directory=True)
        _refused(root, "unsafe_path", lambda: read_concept_file(bundle, "alias/alpha"))

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no mkfifo")
    def test_a_fifo_is_refused_without_blocking(self, root: Path, bundle: Path) -> None:
        fifo = bundle / "pipe.md"
        os.mkfifo(fifo)
        box: dict[str, Any] = {}

        def work() -> None:
            try:
                read_concept_file(bundle, "pipe")
            except OKFError as exc:
                box["code"] = exc.details["code"]

        assert run_unless_fifo_blocks(work, fifo)
        assert box == {"code": "unsafe_path"}
        assert stat.S_ISFIFO(os.lstat(fifo).st_mode)

    def test_a_folder_where_the_file_goes_is_refused(
        self, root: Path, bundle: Path
    ) -> None:
        (bundle / "q.md").mkdir()
        _refused(root, "unsafe_path", lambda: read_concept_file(bundle, "q"))


class TestCheck:
    def test_the_fixture_text_has_no_error(self, bundle: Path) -> None:
        text = (bundle / "concepts" / "alpha.md").read_text(encoding="utf-8")
        assert check_concept_text("concepts/alpha", text) == []

    def test_a_missing_type_is_the_parser_error(self) -> None:
        issues = check_concept_text("x", "---\ntitle: T\n---\nbody\n")
        assert [(i.severity, i.code) for i in issues] == [("error", "type-missing")]

    def test_a_missing_frontmatter_is_an_error(self) -> None:
        codes = {i.code for i in check_concept_text("x", "just a body\n")}
        assert "frontmatter-missing" in codes

    @pytest.mark.parametrize("concept_id", ["index", "Index", "a/LOG", "x/iNdEx"])
    def test_a_reserved_id_is_an_error(self, concept_id: str) -> None:
        issues = check_concept_text(concept_id, _DOC)
        assert [i.code for i in issues if i.severity == "error"] == ["id-reserved"]

    def test_an_unsafe_id_is_an_error(self) -> None:
        issues = check_concept_text("../x", _DOC)
        assert [i.code for i in issues if i.severity == "error"] == ["id-unsafe"]

    def test_a_lone_surrogate_is_not_utf8(self) -> None:
        issues = check_concept_text("x", _DOC + "\ud800\n")
        assert "not-utf8" in {i.code for i in issues if i.severity == "error"}

    def test_the_byte_cap_is_counted_in_utf8(self) -> None:
        head = "---\ntype: Note\n---\n\n"  # an even byte count: the rest is whole "é"
        at_cap = head + "é" * ((OKF_MAX_FILE_BYTES - len(head)) // 2)
        assert len(at_cap.encode("utf-8")) == OKF_MAX_FILE_BYTES
        assert check_concept_text("x", at_cap) == []
        over = check_concept_text("x", at_cap + "a")
        assert [i.code for i in over] == ["file-too-large"]

    def test_control_characters_are_one_info(self) -> None:
        issues = check_concept_text("x", _DOC + "bell \x07 and ‮ here\n")
        assert [(i.severity, i.code) for i in issues] == [("info", "control-chars")]

    def test_crlf_tabs_and_a_bom_are_not_flagged(self) -> None:
        text = "﻿---\r\ntype: Note\r\n---\r\n\tindented\r\n"
        assert check_concept_text("x", text) == []

    def test_a_non_string_text_is_an_error(self) -> None:
        issues = check_concept_text("x", b"bytes")  # type: ignore[arg-type]
        assert [i.code for i in issues] == ["not-text"]


class TestSaveRoundTrip:
    @pytest.mark.parametrize(
        "raw",
        [
            b"---\r\ntype: Note\r\ntitle: CRLF\r\n---\r\nline one\r\nline two\r\n",
            b"\xef\xbb\xbf---\ntype: Note\ntitle: BOM\n---\nbody\n",
            b"---\ntype: Note\n---\nno trailing newline",
            b"---\ntype: Note\ntags: [a,   b]  # flow style and a comment\n---\nx\n",
        ],
        ids=["crlf", "bom", "no-final-newline", "flow-and-comment"],
    )
    def test_open_then_save_unchanged_is_byte_identical(
        self, bundle: Path, raw: bytes
    ) -> None:
        path = bundle / "concepts" / "kept.md"
        path.write_bytes(raw)
        got = read_concept_file(bundle, "concepts/kept")

        digest = save_concept_file(
            bundle, "concepts/kept", got["text"], expected_digest=got["digest"]
        )

        assert path.read_bytes() == raw and digest == got["digest"] == _digest(raw)
        _loads_clean(bundle, "concepts/kept")

    def test_a_save_writes_exactly_the_utf8_of_the_text(self, bundle: Path) -> None:
        got = read_concept_file(bundle, "concepts/alpha")
        text = got["text"].replace("Alpha depends", "Alpha (é, 中) depends") + "\r\n"

        digest = save_concept_file(
            bundle, "concepts/alpha", text, expected_digest=got["digest"]
        )

        stored = (bundle / "concepts" / "alpha.md").read_bytes()
        assert stored == text.encode("utf-8") and digest == _digest(stored)
        assert read_concept_file(bundle, "concepts/alpha")["digest"] == digest
        _loads_clean(bundle, "concepts/alpha")

    @posix_only("POSIX permission bits")
    @pytest.mark.parametrize("mode", [0o644, 0o755, 0o600])
    def test_a_replace_keeps_the_permission_bits(self, bundle: Path, mode: int) -> None:
        path = bundle / "concepts" / "alpha.md"
        os.chmod(path, mode)
        got = read_concept_file(bundle, "concepts/alpha")

        save_concept_file(
            bundle,
            "concepts/alpha",
            got["text"] + "more\n",
            expected_digest=got["digest"],
        )

        assert stat.S_IMODE(os.lstat(path).st_mode) == mode

    @posix_only("POSIX umask")
    def test_a_create_follows_the_umask(self, bundle: Path, umask_022: None) -> None:
        save_concept_file(bundle, "fresh/new/doc", _DOC, expected_digest=None)
        path = bundle / "fresh" / "new" / "doc.md"
        assert stat.S_IMODE(os.lstat(path).st_mode) == 0o644
        assert stat.S_IMODE(os.lstat(path.parent).st_mode) == 0o755
        _loads_clean(bundle, "fresh/new/doc")

    def test_a_create_makes_its_folders_and_loads(self, bundle: Path) -> None:
        digest = save_concept_file(bundle, "notes/today", _DOC, expected_digest=None)
        assert (bundle / "notes" / "today.md").read_bytes() == _DOC.encode()
        assert digest == _digest(_DOC.encode())
        _loads_clean(bundle, "notes/today")

    def test_a_text_of_exactly_the_cap_is_saved_and_loads(self, bundle: Path) -> None:
        head = "---\ntype: Note\n---\n"
        text = head + "a" * (OKF_MAX_FILE_BYTES - len(head))
        save_concept_file(bundle, "huge", text, expected_digest=None)
        assert (bundle / "huge.md").stat().st_size == OKF_MAX_FILE_BYTES
        _loads_clean(bundle, "huge")

    def test_the_deepest_id_the_loader_reads_is_saved_and_loads(
        self, bundle: Path
    ) -> None:
        concept_id = "/".join(["d"] * OKF_MAX_DEPTH + ["leaf"])
        save_concept_file(bundle, concept_id, _DOC, expected_digest=None)
        _loads_clean(bundle, concept_id)

    def test_a_joiner_inside_a_word_is_a_new_id_when_no_lookalike_exists(
        self, bundle: Path
    ) -> None:
        concept_id = "notes/a‍b"  # ZWJ between two letters: kept by the id rule
        save_concept_file(bundle, concept_id, _DOC, expected_digest=None)
        _loads_clean(bundle, concept_id)

    def test_no_temp_file_is_left_after_a_save(self, bundle: Path) -> None:
        got = read_concept_file(bundle, "concepts/alpha")
        save_concept_file(
            bundle, "concepts/alpha", got["text"] + "x\n", expected_digest=got["digest"]
        )
        save_concept_file(bundle, "made", _DOC, expected_digest=None)
        assert [p for p in bundle.rglob("*") if p.name.endswith(".okf-tmp")] == []


class TestSaveRefusals:
    def test_a_stale_digest_is_a_conflict(self, root: Path, bundle: Path) -> None:
        got = read_concept_file(bundle, "concepts/alpha")
        (bundle / "concepts" / "alpha.md").write_text(_DOC, encoding="utf-8")
        _refused(
            root,
            "conflict",
            lambda: save_concept_file(
                bundle, "concepts/alpha", got["text"], expected_digest=got["digest"]
            ),
        )
        assert (bundle / "concepts" / "alpha.md").read_text(encoding="utf-8") == _DOC

    def test_a_file_deleted_since_it_was_read_is_a_conflict(
        self, root: Path, bundle: Path
    ) -> None:
        got = read_concept_file(bundle, "concepts/alpha")
        (bundle / "concepts" / "alpha.md").unlink()
        _refused(
            root,
            "conflict",
            lambda: save_concept_file(
                bundle, "concepts/alpha", got["text"], expected_digest=got["digest"]
            ),
        )

    @pytest.mark.parametrize("digest", ["", "0" * 64, "not-a-digest"])
    def test_a_wrong_digest_is_a_conflict(
        self, root: Path, bundle: Path, digest: str
    ) -> None:
        _refused(
            root,
            "conflict",
            lambda: save_concept_file(
                bundle, "concepts/alpha", _DOC, expected_digest=digest
            ),
        )

    def test_a_create_of_an_existing_id_is_exists(
        self, root: Path, bundle: Path
    ) -> None:
        _refused(
            root,
            "exists",
            lambda: save_concept_file(
                bundle, "concepts/alpha", _DOC, expected_digest=None
            ),
        )

    @pytest.mark.parametrize(
        "concept_id",
        [
            "concepts/Alpha",
            "concepts/ALPHA",
            "Concepts/new",
            "concepts/al‍pha",
            "concepts/al­pha",
            "concepts/alpha‌",
        ],
    )
    def test_a_lookalike_of_an_existing_name_is_exists(
        self, root: Path, bundle: Path, concept_id: str
    ) -> None:
        if concept_id.endswith("‌"):
            # a trailing joiner is a format character the id rule refuses first
            _refused(
                root,
                "bad_name",
                lambda: save_concept_file(
                    bundle, concept_id, _DOC, expected_digest=None
                ),
            )
            return
        _refused(
            root,
            "exists",
            lambda: save_concept_file(bundle, concept_id, _DOC, expected_digest=None),
        )

    @pytest.mark.parametrize("concept_id", ["index", "log", "Index", "a/LOG", "x/Log"])
    def test_a_reserved_id_is_refused_in_any_case(
        self, root: Path, bundle: Path, concept_id: str
    ) -> None:
        _refused(
            root,
            "reserved",
            lambda: save_concept_file(bundle, concept_id, _DOC, expected_digest=None),
        )
        _refused(
            root,
            "reserved",
            lambda: delete_concept_file(bundle, concept_id, expected_digest="x"),
        )

    def test_an_id_deeper_than_the_loader_reads_is_bad_name(
        self, root: Path, bundle: Path
    ) -> None:
        concept_id = "/".join(["d"] * (OKF_MAX_DEPTH + 1) + ["leaf"])
        _refused(
            root,
            "bad_name",
            lambda: save_concept_file(bundle, concept_id, _DOC, expected_digest=None),
        )

    def test_a_lone_surrogate_is_not_text(self, root: Path, bundle: Path) -> None:
        _refused(
            root,
            "not_text",
            lambda: save_concept_file(
                bundle, "new", _DOC + "\udc80\n", expected_digest=None
            ),
        )

    def test_one_byte_over_the_cap_is_too_large(self, root: Path, bundle: Path) -> None:
        head = "---\ntype: Note\n---\n"
        text = head + "a" * (OKF_MAX_FILE_BYTES - len(head) + 1)
        _refused(
            root,
            "too_large",
            lambda: save_concept_file(bundle, "huge", text, expected_digest=None),
        )

    def test_a_text_the_loader_flags_is_invalid_with_its_issues(
        self, root: Path, bundle: Path
    ) -> None:
        error = _refused(
            root,
            "invalid",
            lambda: save_concept_file(
                bundle, "new", "---\ntitle: no type\n---\nx\n", expected_digest=None
            ),
        )
        assert [i["code"] for i in error.details["issues"]] == ["type-missing"]

    def test_a_symlinked_target_is_refused(self, root: Path, bundle: Path) -> None:
        outside = root.parent / "outside.md"
        outside.write_text(_DOC, encoding="utf-8")
        symlink_or_skip(bundle / "leak.md", outside)
        for digest in (None, _digest(_DOC.encode())):
            _refused(
                root,
                "unsafe_path",
                lambda d=digest: save_concept_file(  # type: ignore[misc]
                    bundle, "leak", "---\ntype: X\n---\n", expected_digest=d
                ),
            )
        assert outside.read_text(encoding="utf-8") == _DOC

    def test_a_symlinked_folder_on_the_way_is_refused(
        self, root: Path, bundle: Path
    ) -> None:
        outside = root.parent / "elsewhere"
        outside.mkdir()
        symlink_or_skip(bundle / "alias", outside, target_is_directory=True)
        _refused(
            root,
            "unsafe_path",
            lambda: save_concept_file(bundle, "alias/x", _DOC, expected_digest=None),
        )
        assert list(outside.iterdir()) == []

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no mkfifo")
    def test_a_fifo_at_the_target_is_never_replaced(
        self, root: Path, bundle: Path
    ) -> None:
        fifo = bundle / "pipe.md"
        os.mkfifo(fifo)
        box: dict[str, Any] = {}

        def work() -> None:
            for key, digest in (("create", None), ("replace", _digest(b""))):
                try:
                    save_concept_file(bundle, "pipe", _DOC, expected_digest=digest)
                except OKFError as exc:
                    box[key] = exc.details["code"]

        before = _snapshot(root)
        assert run_unless_fifo_blocks(work, fifo)
        assert box == {"create": "exists", "replace": "unsafe_path"}
        assert _snapshot(root) == before

    def test_a_file_where_a_folder_goes_is_refused(
        self, root: Path, bundle: Path
    ) -> None:
        (bundle / "a").write_text("a plain file", encoding="utf-8")
        _refused(
            root,
            "unsafe_path",
            lambda: save_concept_file(bundle, "a/b", _DOC, expected_digest=None),
        )

    def test_a_folder_where_the_file_goes_is_refused(
        self, root: Path, bundle: Path
    ) -> None:
        (bundle / "q.md").mkdir()
        _refused(
            root,
            "unsafe_path",
            lambda: save_concept_file(bundle, "q", _DOC, expected_digest=None),
        )

    def test_a_stored_file_that_is_not_utf8_is_never_replaced(
        self, root: Path, bundle: Path
    ) -> None:
        raw = b"---\ntype: X\n---\n\xff\n"
        (bundle / "broken.md").write_bytes(raw)
        _refused(
            root,
            "not_text",
            lambda: save_concept_file(
                bundle, "broken", _DOC, expected_digest=_digest(raw)
            ),
        )

    def test_a_failed_replace_leaves_the_file_and_no_temp(
        self, root: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        got = read_concept_file(bundle, "concepts/alpha")

        def refuse(src: str, dst: str) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(okf_writer.os, "replace", refuse)
        error = _refused(
            root,
            "io",
            lambda: save_concept_file(
                bundle, "concepts/alpha", _DOC, expected_digest=got["digest"]
            ),
        )
        assert "disk full" not in str(error)

    def test_a_failed_create_removes_the_folders_it_made(
        self, root: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(src: str, dst: str) -> None:
            raise OSError("no links here")

        monkeypatch.setattr(okf_writer.os, "link", refuse)
        _refused(
            root,
            "io",
            lambda: save_concept_file(
                bundle, "brand/new/deep/doc", _DOC, expected_digest=None
            ),
        )

    def test_two_racing_creates_one_wins(self, bundle: Path) -> None:
        start = threading.Barrier(4)
        results: list[str] = []

        def create(n: int) -> None:
            start.wait()
            try:
                save_concept_file(
                    bundle, "race", _DOC + f"writer {n}\n", expected_digest=None
                )
                results.append(f"ok {n}")
            except OKFError as exc:
                results.append(exc.details["code"])

        threads = [threading.Thread(target=create, args=(n,)) for n in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert sorted(r.split()[0] for r in results) == ["exists"] * 3 + ["ok"]
        (winner,) = [r for r in results if r.startswith("ok")]
        assert (
            (bundle / "race.md")
            .read_text(encoding="utf-8")
            .endswith(f"writer {winner.split()[1]}\n")
        )

    def test_two_saves_with_one_digest_one_wins(self, bundle: Path) -> None:
        got = read_concept_file(bundle, "concepts/alpha")
        start = threading.Barrier(2)
        results: list[str] = []

        def save(n: int) -> None:
            start.wait()
            try:
                save_concept_file(
                    bundle,
                    "concepts/alpha",
                    got["text"] + f"edit {n}\n",
                    expected_digest=got["digest"],
                )
                results.append("ok")
            except OKFError as exc:
                results.append(exc.details["code"])

        threads = [threading.Thread(target=save, args=(n,)) for n in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert sorted(results) == ["conflict", "ok"]


class TestDelete:
    def test_delete_with_the_digest_removes_the_file(self, bundle: Path) -> None:
        got = read_concept_file(bundle, "concepts/beta")
        delete_concept_file(bundle, "concepts/beta", expected_digest=got["digest"])
        assert not (bundle / "concepts" / "beta.md").exists()
        assert (bundle / "concepts").is_dir()
        assert "concepts/beta" not in load_bundle(bundle)

    def test_a_wrong_digest_keeps_the_file(self, root: Path, bundle: Path) -> None:
        _refused(
            root,
            "conflict",
            lambda: delete_concept_file(bundle, "concepts/beta", expected_digest="0"),
        )

    def test_a_missing_file_is_not_found(self, root: Path, bundle: Path) -> None:
        _refused(
            root,
            "not_found",
            lambda: delete_concept_file(bundle, "concepts/nope", expected_digest="0"),
        )

    def test_a_folder_is_never_deleted(self, root: Path, bundle: Path) -> None:
        (bundle / "q.md").mkdir()
        _refused(
            root,
            "unsafe_path",
            lambda: delete_concept_file(bundle, "q", expected_digest="0"),
        )

    def test_a_symlink_is_never_deleted(self, root: Path, bundle: Path) -> None:
        outside = root.parent / "outside.md"
        outside.write_text(_DOC, encoding="utf-8")
        symlink_or_skip(bundle / "leak.md", outside)
        _refused(
            root,
            "unsafe_path",
            lambda: delete_concept_file(
                bundle, "leak", expected_digest=_digest(_DOC.encode())
            ),
        )
        assert outside.read_text(encoding="utf-8") == _DOC


class TestAtomicWriteOptions:
    """``okf.writer._atomic_write`` keywords of D-012 (``write_bundle`` keeps the defaults)."""

    def test_an_exclusive_write_never_replaces_an_existing_file(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "doc.md"
        path.write_bytes(b"first")

        with pytest.raises(FileExistsError):
            okf_writer._atomic_write(path, b"second", exclusive=True)

        assert path.read_bytes() == b"first"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["doc.md"]

    def test_an_exclusive_write_creates_a_new_file(self, tmp_path: Path) -> None:
        path = tmp_path / "doc.md"
        okf_writer._atomic_write(path, b"data", exclusive=True, mode=0o666)
        assert path.read_bytes() == b"data"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["doc.md"]

    @posix_only("POSIX permission bits")
    def test_a_replace_with_a_mode_sets_it_exactly(
        self, tmp_path: Path, umask_022: None
    ) -> None:
        skip_if_root()
        path = tmp_path / "run.py"
        path.write_bytes(b"old")
        okf_writer._atomic_write(path, b"new", mode=0o775)
        assert stat.S_IMODE(os.lstat(path).st_mode) == 0o775

    @posix_only("POSIX permission bits")
    def test_the_default_is_unchanged_for_write_bundle(self, tmp_path: Path) -> None:
        path = tmp_path / "doc.md"
        okf_writer._atomic_write(path, b"data")
        assert stat.S_IMODE(os.lstat(path).st_mode) == 0o600


class TestReviewFixes:
    """Step 10 of plan f6945fe6, fix round A: each row failed on the parent commit."""

    @posix_only("POSIX permission bits")
    def test_a_read_only_file_opens_view_only_and_is_never_replaced(
        self, root: Path, bundle: Path
    ) -> None:
        # A3: the replace needs only the folder's write bit; the file's own must count
        skip_if_root()
        target = bundle / "concepts" / "alpha.md"
        target.chmod(0o444)
        got = read_concept_file(bundle, "concepts/alpha")
        assert got["editable"] is False and got["reason"] == "the file is read-only"
        _refused(
            root,
            "io",
            lambda: save_concept_file(
                bundle, "concepts/alpha", _DOC, expected_digest=got["digest"]
            ),
        )

    @posix_only("POSIX permission bits")
    def test_a_file_in_a_read_only_folder_opens_view_only(self, bundle: Path) -> None:
        skip_if_root()
        folder = bundle / "concepts"
        folder.chmod(0o555)
        try:
            got = read_concept_file(bundle, "concepts/alpha")
        finally:
            folder.chmod(0o755)
        assert got["editable"] is False and got["reason"] == "the folder is read-only"

    @posix_only("POSIX setuid and setgid bits")
    def test_a_replace_keeps_the_setuid_bit(self, bundle: Path) -> None:
        # A6: Linux clears setuid and setgid on a write, so the mode is set after it
        target = bundle / "concepts" / "alpha.md"
        target.chmod(0o4755)
        if stat.S_IMODE(os.lstat(target).st_mode) != 0o4755:
            pytest.skip("this file system does not keep a setuid bit")
        got = read_concept_file(bundle, "concepts/alpha")
        save_concept_file(
            bundle, "concepts/alpha", got["text"] + "x\n", expected_digest=got["digest"]
        )
        assert stat.S_IMODE(os.lstat(target).st_mode) == 0o4755

    def test_a_folder_swapped_for_a_link_after_the_check_is_refused(
        self, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A7: another process turns an existing folder into a link between the check
        # and the write; the walk of the parents sees it (a window remains after it)
        outside = tmp_path / "outside"
        outside.mkdir()
        real = okf_editing._target

        def swap(base: Path, concept_id: str, *, allow_reserved: bool) -> Path:
            found = real(base, concept_id, allow_reserved=allow_reserved)
            guides = base / "guides"
            if guides.is_dir() and not guides.is_symlink():
                shutil.rmtree(guides)
                symlink_or_skip(guides, outside, target_is_directory=True)
            return found

        monkeypatch.setattr(okf_editing, "_target", swap)
        with pytest.raises(OKFError) as caught:
            save_concept_file(bundle, "guides/new", _DOC, expected_digest=None)
        assert caught.value.details["code"] == "unsafe_path"
        assert list(outside.iterdir()) == []

    def test_the_module_source_holds_no_literal_bom(self) -> None:
        # A11: an invisible character in the source is written as its escape
        source = Path(okf_editing.__file__).read_text(encoding="utf-8")
        assert chr(0xFEFF) not in source
