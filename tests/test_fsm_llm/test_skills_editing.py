"""Tests for ``fsm_llm.skills.editing``: byte-faithful editing of one file of a skill.

Every refusal row asserts the code, a message that names no path, and a directory tree
that is byte-identical afterwards (no temp file, no new folder). Every accepted save is
followed by a ``load_skills`` that lists the skill (and the resource) with no error
issue (plan f6945fe6, D-001, D-002, D-004, D-016). The roots are copies of
``tests/fixtures/knowledge/skills``; the fixture itself is never written. Control and
bidi characters are built with ``chr``: this file stays pure ASCII.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import fsm_llm.skills.editing as editing
from fsm_llm.constants import (
    FILE_EDIT_CODES,
)
from fsm_llm.core.definitions import SkillError
from fsm_llm.skills import (
    check_skill_file,
    create_skill,
    delete_skill_file,
    load_skills,
    parse_skill_text,
    read_skill_file,
    save_skill_file,
    skill_path,
)
from fsm_llm.skills.constants import (
    SKILL_MAX_DEPTH,
    SKILL_MAX_FILE_BYTES,
)
from tests.conftest import (
    posix_only,
    run_unless_fifo_blocks,
    skip_if_root,
    symlink_or_skip,
)
from tests.test_fsm_llm.support import _snapshot

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "knowledge" / "skills"
_BIDI, _BOM, _BELL = chr(0x202E), chr(0xFEFF), chr(7)
_SKILL = (
    "---\nname: pdf-tools\ndescription: Reads PDF files. Use for PDFs.\n---\nBody.\n"
)
_TEXT = "Some notes.\n"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _refused(root: Path, code: str, call: Callable[[], object]) -> SkillError:
    """*call* raises ``SkillError`` with *code*, names no path and changes nothing."""
    before = _snapshot(root)
    with pytest.raises(SkillError) as caught:
        call()
    assert caught.value.details["code"] == code, caught.value
    assert code in FILE_EDIT_CODES
    assert str(root) not in str(caught.value)
    assert root.name not in str(caught.value)
    assert _snapshot(root) == before
    return caught.value


def _loads_clean(root: Path, name: str, resource: str | None = None) -> None:
    """``load_skills`` lists *name* (and *resource*) and reports no error."""
    catalog = load_skills(root)
    skill = catalog.get(name)
    assert skill is not None, [(i.code, i.path) for i in catalog.issues]
    assert [i for i in catalog.issues if i.severity == "error"] == []
    if resource is not None:
        assert resource in skill.resources


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A root holding a fresh copy of the two fixture skills."""
    base = tmp_path / "skills-root"
    shutil.copytree(_FIXTURE, base)
    return base


@pytest.fixture
def umask_022() -> Iterator[None]:
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


class TestFixture:
    def test_the_two_skills_load_with_no_issue(self) -> None:
        catalog = load_skills(_FIXTURE)
        assert catalog.names == ("notes", "pdf-tools")
        assert catalog.issues == []
        pdf = catalog.get("pdf-tools")
        assert pdf is not None
        assert pdf.resources == ("reference.md", "scripts/extract.py")
        assert "Read" in pdf.allowed_tools

    @posix_only("POSIX permission bits")
    def test_the_script_keeps_its_execute_bit_in_git(self) -> None:
        mode = os.lstat(_FIXTURE / "pdf-tools" / "scripts" / "extract.py").st_mode
        assert mode & stat.S_IXUSR


class TestSkillPath:
    @pytest.mark.parametrize(
        "folder",
        ["Notes", "a/b", "..", ".", "", "x" * 65, "-x", "a--b", "a b", ".hidden", 5],
    )
    def test_a_folder_that_is_not_a_skill_name_is_bad(
        self, root: Path, folder: Any
    ) -> None:
        _refused(root, "bad_name", lambda: skill_path(root, folder))
        _refused(root, "bad_name", lambda: create_skill(root, folder))

    def test_a_missing_root_is_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(SkillError) as caught:
            create_skill(tmp_path / "nope", "fresh")
        assert caught.value.details["code"] == "not_found"
        assert not (tmp_path / "nope").exists()

    def test_a_symlinked_skill_folder_is_refused(self, root: Path) -> None:
        symlink_or_skip(root / "mirror", root / "notes", target_is_directory=True)
        _refused(root, "unsafe_path", lambda: skill_path(root, "mirror"))
        _refused(
            root,
            "unsafe_path",
            lambda: save_skill_file(
                root, "mirror", "x.md", _TEXT, expected_digest=None
            ),
        )

    def test_a_root_that_is_one_skill_is_refused(self, root: Path) -> None:
        one = root / "notes"
        _refused(one, "unsafe_path", lambda: skill_path(one, "fresh"))
        _refused(one, "unsafe_path", lambda: create_skill(one, "fresh"))


class TestCreate:
    def test_create_makes_a_folder_with_a_template_that_loads_clean(
        self, root: Path
    ) -> None:
        made = create_skill(root, "fresh")
        assert made == root.resolve() / "fresh"
        assert [p.name for p in made.iterdir()] == ["SKILL.md"]
        text = (made / "SKILL.md").read_text(encoding="utf-8")
        skill, issues = parse_skill_text(text, "fresh")
        assert skill is not None and skill.name == "fresh" and issues == []
        assert check_skill_file("fresh", "SKILL.md", text) == []
        _loads_clean(root, "fresh")

    def test_a_taken_name_is_exists(self, root: Path) -> None:
        _refused(root, "exists", lambda: create_skill(root, "notes"))
        (root / "taken").write_text("x", encoding="utf-8")
        _refused(root, "exists", lambda: create_skill(root, "taken"))

    def test_an_earlier_folder_declaring_the_name_is_exists(self, root: Path) -> None:
        # "aaa" sorts first and declares "fresh": the loader would skip a new "fresh"
        (root / "aaa").mkdir()
        (root / "aaa" / "SKILL.md").write_text(
            "---\nname: fresh\ndescription: Claims it.\n---\n", encoding="utf-8"
        )
        _refused(root, "exists", lambda: create_skill(root, "fresh"))

    def test_a_failed_file_create_removes_the_folder(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(src: str, dst: str) -> None:
            raise OSError("no links here")

        monkeypatch.setattr(editing.os, "link", refuse)
        error = _refused(root, "io", lambda: create_skill(root, "fresh"))
        assert "no links here" not in str(error)

    @posix_only("POSIX umask")
    def test_create_follows_the_umask(self, root: Path, umask_022: None) -> None:
        made = create_skill(root, "fresh")
        assert stat.S_IMODE(os.lstat(made).st_mode) == 0o755
        assert stat.S_IMODE(os.lstat(made / "SKILL.md").st_mode) == 0o644

    def test_two_racing_creates_one_wins(self, root: Path) -> None:
        start = threading.Barrier(4)
        results: list[str] = []

        def create() -> None:
            start.wait()
            try:
                create_skill(root, "race")
                results.append("ok")
            except SkillError as exc:
                results.append(exc.details["code"])

        threads = [threading.Thread(target=create) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert sorted(results) == ["exists"] * 3 + ["ok"]
        _loads_clean(root, "race")


class TestRead:
    def test_skill_md_is_its_stored_bytes(self, root: Path) -> None:
        stored = (root / "pdf-tools" / "SKILL.md").read_bytes()
        assert read_skill_file(root, "pdf-tools", "SKILL.md") == {
            "text": stored.decode("utf-8"),
            "digest": _digest(stored),
            "editable": True,
            "reason": None,
        }

    def test_a_resource_is_its_stored_bytes(self, root: Path) -> None:
        stored = (root / "pdf-tools" / "scripts" / "extract.py").read_bytes()
        got = read_skill_file(root, "pdf-tools", "scripts/extract.py")
        assert got["text"] == stored.decode("utf-8") and got["editable"] is True
        assert got["digest"] == _digest(stored)

    def test_a_file_that_is_not_utf8_opens_view_only(self, root: Path) -> None:
        raw = b"caf\xe9\n"
        (root / "notes" / "latin.txt").write_bytes(raw)
        got = read_skill_file(root, "notes", "latin.txt")
        assert got["editable"] is False and got["reason"] == "not UTF-8 text"
        assert got["digest"] == _digest(raw) and chr(0xFFFD) in got["text"]

    def test_a_resource_with_a_nul_opens_view_only(self, root: Path) -> None:
        (root / "notes" / "blob.bin").write_bytes(b"ab\x00cd")
        got = read_skill_file(root, "notes", "blob.bin")
        assert got["editable"] is False and "NUL" in got["reason"]

    def test_a_symlinked_skill_folder_opens_view_only(
        self, root: Path, tmp_path: Path
    ) -> None:
        elsewhere = tmp_path / "elsewhere"
        shutil.copytree(root / "notes", elsewhere)
        symlink_or_skip(root / "linked", elsewhere, target_is_directory=True)
        got = read_skill_file(root, "linked", "SKILL.md")
        assert got["editable"] is False and "symbolic link" in got["reason"]

    def test_a_root_that_is_one_skill_opens_view_only(self, root: Path) -> None:
        got = read_skill_file(root / "notes", "notes", "SKILL.md")
        assert got["editable"] is False and "root" in got["reason"]
        _refused(
            root / "notes",
            "not_found",
            lambda: read_skill_file(root / "notes", "other", "SKILL.md"),
        )

    def test_a_folder_named_off_the_rule_opens_view_only(self, root: Path) -> None:
        shutil.copytree(root / "notes", root / "Odd_Name")
        got = read_skill_file(root, "Odd_Name", "SKILL.md")
        assert got["editable"] is False and "not a skill name" in got["reason"]

    def test_a_missing_file_or_skill_is_not_found(self, root: Path) -> None:
        _refused(root, "not_found", lambda: read_skill_file(root, "notes", "x.md"))
        _refused(root, "not_found", lambda: read_skill_file(root, "nope", "SKILL.md"))

    def test_a_file_over_the_cap_is_too_large(self, root: Path) -> None:
        (root / "notes" / "big.txt").write_bytes(b"x" * (SKILL_MAX_FILE_BYTES + 1))
        _refused(root, "too_large", lambda: read_skill_file(root, "notes", "big.txt"))

    @pytest.mark.parametrize(
        "path",
        [
            "../pdf-tools/SKILL.md",
            "/etc/passwd",
            "scripts\\extract.py",
            ".env",
            "scripts/.secret",
            "scripts//extract.py",
            "scripts/./extract.py",
            "",
            "a" + chr(0) + "b",
            "re" + _BIDI + "ference.md",
            "node_modules/x.js",
            "a/__pycache__/x.pyc",
            "x" * 301,
            5,
        ],
    )
    def test_a_path_the_loader_does_not_list_is_bad_name(
        self, root: Path, path: Any
    ) -> None:
        _refused(root, "bad_name", lambda: read_skill_file(root, "notes", path))
        _refused(
            root,
            "bad_name",
            lambda: save_skill_file(root, "notes", path, _TEXT, expected_digest=None),
        )

    def test_a_path_deeper_than_the_loader_reads_is_bad_name(self, root: Path) -> None:
        path = "/".join(["d"] * (SKILL_MAX_DEPTH + 1) + ["leaf.md"])
        _refused(
            root,
            "bad_name",
            lambda: save_skill_file(root, "notes", path, _TEXT, expected_digest=None),
        )

    @pytest.mark.parametrize("path", ["skill.md", "Skill.MD", "SKILL.MD"])
    def test_a_case_variant_of_skill_md_is_reserved(
        self, root: Path, path: str
    ) -> None:
        _refused(root, "reserved", lambda: read_skill_file(root, "notes", path))
        _refused(
            root,
            "reserved",
            lambda: save_skill_file(root, "notes", path, _TEXT, expected_digest=None),
        )
        _refused(
            root,
            "reserved",
            lambda: delete_skill_file(root, "notes", path, expected_digest="0"),
        )

    def test_a_symlinked_file_is_refused(self, root: Path) -> None:
        outside = root.parent / "secret.txt"
        outside.write_text("secret", encoding="utf-8")
        symlink_or_skip(root / "notes" / "leak.txt", outside)
        _refused(
            root, "unsafe_path", lambda: read_skill_file(root, "notes", "leak.txt")
        )

    def test_a_symlinked_folder_on_the_way_is_refused(self, root: Path) -> None:
        symlink_or_skip(
            root / "pdf-tools" / "alias",
            root / "pdf-tools" / "scripts",
            target_is_directory=True,
        )
        _refused(
            root,
            "unsafe_path",
            lambda: read_skill_file(root, "pdf-tools", "alias/extract.py"),
        )

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no mkfifo")
    def test_a_fifo_is_refused_without_blocking(self, root: Path) -> None:
        fifo = root / "notes" / "pipe.txt"
        os.mkfifo(fifo)
        box: dict[str, Any] = {}

        def work() -> None:
            try:
                read_skill_file(root, "notes", "pipe.txt")
            except SkillError as exc:
                box["code"] = exc.details["code"]

        assert run_unless_fifo_blocks(work, fifo)
        assert box == {"code": "unsafe_path"}
        assert stat.S_ISFIFO(os.lstat(fifo).st_mode)

    def test_a_folder_where_the_file_goes_is_refused(self, root: Path) -> None:
        _refused(
            root, "unsafe_path", lambda: read_skill_file(root, "pdf-tools", "scripts")
        )


class TestCheck:
    def test_the_fixture_files_have_no_issue(self, root: Path) -> None:
        for folder, path in (
            ("pdf-tools", "SKILL.md"),
            ("pdf-tools", "reference.md"),
            ("pdf-tools", "scripts/extract.py"),
            ("notes", "SKILL.md"),
        ):
            text = (root / folder / path).read_text(encoding="utf-8")
            assert check_skill_file(folder, path, text) == [], (folder, path)

    def test_a_name_that_differs_from_the_folder_is_an_error(self) -> None:
        issues = check_skill_file("notes", "SKILL.md", _SKILL)
        assert [(i.severity, i.code) for i in issues] == [
            ("error", "name-dir-mismatch")
        ]

    def test_a_missing_name_is_an_error(self) -> None:
        text = "---\ndescription: Notes.\n---\n"
        issues = check_skill_file("notes", "SKILL.md", text)
        assert [(i.severity, i.code) for i in issues] == [("error", "name-missing")]

    def test_a_missing_description_is_the_parser_error(self) -> None:
        issues = check_skill_file("notes", "SKILL.md", "---\nname: notes\n---\n")
        assert [(i.severity, i.code) for i in issues] == [
            ("error", "description-missing")
        ]

    def test_skill_md_below_the_top_is_a_plain_resource(self) -> None:
        assert check_skill_file("notes", "sub/SKILL.md", "any text\n") == []

    def test_a_nul_in_a_resource_is_not_text(self) -> None:
        issues = check_skill_file("notes", "a.txt", "a" + chr(0) + "b")
        assert "not-text" in {i.code for i in issues if i.severity == "error"}

    def test_a_lone_surrogate_is_not_utf8(self) -> None:
        issues = check_skill_file("notes", "a.txt", "x" + chr(0xD800) + "\n")
        assert "not-utf8" in {i.code for i in issues if i.severity == "error"}

    def test_the_byte_cap_is_counted_in_utf8(self) -> None:
        at_cap = chr(0xE9) * (SKILL_MAX_FILE_BYTES // 2)
        assert len(at_cap.encode("utf-8")) == SKILL_MAX_FILE_BYTES
        assert check_skill_file("notes", "a.txt", at_cap) == []
        over = check_skill_file("notes", "a.txt", at_cap + "a")
        assert [i.code for i in over] == ["file-too-large"]

    def test_control_characters_are_one_info(self) -> None:
        issues = check_skill_file("notes", "a.txt", "bell " + _BELL + _BIDI + "\n")
        assert [(i.severity, i.code) for i in issues] == [("info", "control-chars")]

    def test_crlf_tabs_and_a_bom_are_not_flagged(self) -> None:
        text = _BOM + "line\r\n\tindented\r\n"
        assert check_skill_file("notes", "a.txt", text) == []

    def test_a_non_string_text_is_an_error(self) -> None:
        issues = check_skill_file("notes", "a.txt", b"bytes")  # type: ignore[arg-type]
        assert [i.code for i in issues] == ["not-text"]

    def test_a_bad_folder_and_path_are_errors(self) -> None:
        issues = check_skill_file("Bad Folder", "../x", _TEXT)
        assert [i.code for i in issues] == ["folder-unsafe", "path-unsafe"]


class TestSaveRoundTrip:
    @pytest.mark.parametrize(
        "raw",
        [
            b"---\r\nname: notes\r\ndescription: CRLF.\r\n---\r\nline\r\n",
            b"\xef\xbb\xbf---\nname: notes\ndescription: BOM.\n---\nbody\n",
            b"---\nname: notes\ndescription: Final.\n---\nno trailing newline",
            b"---\nname: notes  # a comment\ndescription: 'Flow.'\n"
            b"metadata: {b: '2',   a: '1'}\n---\nx\n",
        ],
        ids=["crlf", "bom", "no-final-newline", "flow-and-comment"],
    )
    def test_open_then_save_unchanged_is_byte_identical(
        self, root: Path, raw: bytes
    ) -> None:
        path = root / "notes" / "SKILL.md"
        path.write_bytes(raw)
        got = read_skill_file(root, "notes", "SKILL.md")

        digest = save_skill_file(
            root, "notes", "SKILL.md", got["text"], expected_digest=got["digest"]
        )

        assert path.read_bytes() == raw and digest == got["digest"] == _digest(raw)
        _loads_clean(root, "notes")

    def test_a_crlf_resource_saved_unchanged_is_byte_identical(
        self, root: Path
    ) -> None:
        raw = b"a\r\nb\r\n"
        path = root / "pdf-tools" / "reference.md"
        path.write_bytes(raw)
        got = read_skill_file(root, "pdf-tools", "reference.md")
        save_skill_file(
            root,
            "pdf-tools",
            "reference.md",
            got["text"],
            expected_digest=got["digest"],
        )
        assert path.read_bytes() == raw

    def test_a_save_writes_exactly_the_utf8_of_the_text(self, root: Path) -> None:
        got = read_skill_file(root, "notes", "SKILL.md")
        text = got["text"].replace("Keep short", "Keep short (caf" + chr(0xE9) + ")")
        digest = save_skill_file(
            root, "notes", "SKILL.md", text, expected_digest=got["digest"]
        )
        stored = (root / "notes" / "SKILL.md").read_bytes()
        assert stored == text.encode("utf-8") and digest == _digest(stored)
        assert read_skill_file(root, "notes", "SKILL.md")["digest"] == digest
        _loads_clean(root, "notes")

    @posix_only("POSIX permission bits")
    def test_a_replaced_script_keeps_its_execute_bit(self, root: Path) -> None:
        path = root / "pdf-tools" / "scripts" / "extract.py"
        os.chmod(path, 0o755)
        got = read_skill_file(root, "pdf-tools", "scripts/extract.py")

        save_skill_file(
            root,
            "pdf-tools",
            "scripts/extract.py",
            got["text"] + "# edited\n",
            expected_digest=got["digest"],
        )

        assert stat.S_IMODE(os.lstat(path).st_mode) == 0o755
        assert path.read_text(encoding="utf-8").endswith("# edited\n")
        _loads_clean(root, "pdf-tools", "scripts/extract.py")

    @posix_only("POSIX permission bits")
    @pytest.mark.parametrize("mode", [0o644, 0o600, 0o640])
    def test_a_replace_keeps_the_permission_bits(self, root: Path, mode: int) -> None:
        path = root / "notes" / "SKILL.md"
        os.chmod(path, mode)
        got = read_skill_file(root, "notes", "SKILL.md")
        save_skill_file(
            root,
            "notes",
            "SKILL.md",
            got["text"] + "More.\n",
            expected_digest=got["digest"],
        )
        assert stat.S_IMODE(os.lstat(path).st_mode) == mode

    @posix_only("POSIX umask")
    def test_a_create_follows_the_umask(self, root: Path, umask_022: None) -> None:
        save_skill_file(root, "notes", "refs/deep/a.md", _TEXT, expected_digest=None)
        path = root / "notes" / "refs" / "deep" / "a.md"
        assert stat.S_IMODE(os.lstat(path).st_mode) == 0o644
        assert stat.S_IMODE(os.lstat(path.parent).st_mode) == 0o755
        _loads_clean(root, "notes", "refs/deep/a.md")

    def test_a_create_makes_its_folders_and_is_listed(self, root: Path) -> None:
        digest = save_skill_file(
            root, "notes", "templates/day.md", _TEXT, expected_digest=None
        )
        assert (root / "notes" / "templates" / "day.md").read_bytes() == _TEXT.encode()
        assert digest == _digest(_TEXT.encode())
        _loads_clean(root, "notes", "templates/day.md")

    def test_a_text_of_exactly_the_cap_is_saved_and_listed(self, root: Path) -> None:
        save_skill_file(
            root, "notes", "big.txt", "a" * SKILL_MAX_FILE_BYTES, expected_digest=None
        )
        assert (root / "notes" / "big.txt").stat().st_size == SKILL_MAX_FILE_BYTES
        _loads_clean(root, "notes", "big.txt")

    def test_the_deepest_path_the_loader_lists_is_saved_and_listed(
        self, root: Path
    ) -> None:
        path = "/".join(["d"] * SKILL_MAX_DEPTH + ["leaf.md"])
        save_skill_file(root, "notes", path, _TEXT, expected_digest=None)
        _loads_clean(root, "notes", path)

    def test_skill_md_can_be_created_in_an_empty_folder(self, root: Path) -> None:
        (root / "fresh").mkdir()
        text = "---\nname: fresh\ndescription: New.\n---\n"
        save_skill_file(root, "fresh", "SKILL.md", text, expected_digest=None)
        _loads_clean(root, "fresh")

    def test_no_temp_file_is_left_after_a_save(self, root: Path) -> None:
        got = read_skill_file(root, "notes", "SKILL.md")
        save_skill_file(
            root,
            "notes",
            "SKILL.md",
            got["text"] + "x\n",
            expected_digest=got["digest"],
        )
        save_skill_file(root, "notes", "made.md", _TEXT, expected_digest=None)
        assert [p for p in root.rglob("*") if p.name.endswith(".skill-tmp")] == []


class TestSaveRefusals:
    def test_a_stale_digest_is_a_conflict(self, root: Path) -> None:
        got = read_skill_file(root, "pdf-tools", "reference.md")
        (root / "pdf-tools" / "reference.md").write_text(_TEXT, encoding="utf-8")
        _refused(
            root,
            "conflict",
            lambda: save_skill_file(
                root,
                "pdf-tools",
                "reference.md",
                got["text"],
                expected_digest=got["digest"],
            ),
        )

    def test_a_file_deleted_since_it_was_read_is_a_conflict(self, root: Path) -> None:
        got = read_skill_file(root, "pdf-tools", "reference.md")
        (root / "pdf-tools" / "reference.md").unlink()
        _refused(
            root,
            "conflict",
            lambda: save_skill_file(
                root,
                "pdf-tools",
                "reference.md",
                got["text"],
                expected_digest=got["digest"],
            ),
        )

    @pytest.mark.parametrize("digest", ["", "0" * 64, "not-a-digest"])
    def test_a_wrong_digest_is_a_conflict(self, root: Path, digest: str) -> None:
        _refused(
            root,
            "conflict",
            lambda: save_skill_file(
                root, "pdf-tools", "reference.md", _TEXT, expected_digest=digest
            ),
        )

    def test_a_create_of_an_existing_file_is_exists(self, root: Path) -> None:
        for path in ("reference.md", "SKILL.md"):
            _refused(
                root,
                "exists",
                lambda p=path: save_skill_file(  # type: ignore[misc]
                    root, "pdf-tools", p, _SKILL, expected_digest=None
                ),
            )

    def test_a_skill_md_whose_name_differs_is_invalid(self, root: Path) -> None:
        got = read_skill_file(root, "notes", "SKILL.md")
        error = _refused(
            root,
            "invalid",
            lambda: save_skill_file(
                root, "notes", "SKILL.md", _SKILL, expected_digest=got["digest"]
            ),
        )
        assert [i["code"] for i in error.details["issues"]] == ["name-dir-mismatch"]

    def test_a_skill_md_with_no_name_is_invalid(self, root: Path) -> None:
        got = read_skill_file(root, "notes", "SKILL.md")
        _refused(
            root,
            "invalid",
            lambda: save_skill_file(
                root,
                "notes",
                "SKILL.md",
                "---\ndescription: Notes.\n---\n",
                expected_digest=got["digest"],
            ),
        )

    def test_a_skill_md_the_loader_skips_is_invalid(self, root: Path) -> None:
        got = read_skill_file(root, "notes", "SKILL.md")
        for text in ("no frontmatter\n", "---\nname: notes\n---\n", "---\n[\n---\n"):
            _refused(
                root,
                "invalid",
                lambda t=text: save_skill_file(  # type: ignore[misc]
                    root, "notes", "SKILL.md", t, expected_digest=got["digest"]
                ),
            )

    def test_an_earlier_folder_declaring_the_name_refuses_skill_md(
        self, root: Path
    ) -> None:
        (root / "aaa").mkdir()
        (root / "aaa" / "SKILL.md").write_text(
            "---\nname: notes\ndescription: Claims it.\n---\n", encoding="utf-8"
        )
        got = read_skill_file(root, "notes", "SKILL.md")
        # step 10 (A4): a check issue, `invalid` with `name-claimed`, no longer `exists`
        _refused(
            root,
            "invalid",
            lambda: save_skill_file(
                root, "notes", "SKILL.md", got["text"], expected_digest=got["digest"]
            ),
        )

    def test_a_link_to_this_folder_does_not_claim_its_name(self, root: Path) -> None:
        symlink_or_skip(root / "aaa", root / "notes", target_is_directory=True)
        got = read_skill_file(root, "notes", "SKILL.md")
        save_skill_file(
            root,
            "notes",
            "SKILL.md",
            got["text"] + "x\n",
            expected_digest=got["digest"],
        )
        assert "notes" in load_skills(root)

    def test_a_lone_surrogate_is_not_text(self, root: Path) -> None:
        _refused(
            root,
            "not_text",
            lambda: save_skill_file(
                root, "notes", "a.txt", "x" + chr(0xDC80), expected_digest=None
            ),
        )

    def test_a_nul_in_a_resource_is_not_text(self, root: Path) -> None:
        _refused(
            root,
            "not_text",
            lambda: save_skill_file(
                root, "notes", "a.bin", "a" + chr(0) + "b", expected_digest=None
            ),
        )

    def test_one_byte_over_the_cap_is_too_large(self, root: Path) -> None:
        _refused(
            root,
            "too_large",
            lambda: save_skill_file(
                root,
                "notes",
                "big.txt",
                "a" * (SKILL_MAX_FILE_BYTES + 1),
                expected_digest=None,
            ),
        )

    def test_a_stored_file_that_is_not_text_is_never_replaced(self, root: Path) -> None:
        for name, raw in (("latin.txt", b"caf\xe9\n"), ("blob.bin", b"a\x00b")):
            (root / "notes" / name).write_bytes(raw)
            _refused(
                root,
                "not_text",
                lambda n=name, r=raw: save_skill_file(  # type: ignore[misc]
                    root, "notes", n, _TEXT, expected_digest=_digest(r)
                ),
            )

    def test_a_symlinked_target_is_refused(self, root: Path) -> None:
        outside = root.parent / "outside.txt"
        outside.write_text(_TEXT, encoding="utf-8")
        symlink_or_skip(root / "notes" / "leak.txt", outside)
        for digest in (None, _digest(_TEXT.encode())):
            _refused(
                root,
                "unsafe_path",
                lambda d=digest: save_skill_file(  # type: ignore[misc]
                    root, "notes", "leak.txt", "new\n", expected_digest=d
                ),
            )
        assert outside.read_text(encoding="utf-8") == _TEXT

    def test_a_symlinked_folder_on_the_way_is_refused(self, root: Path) -> None:
        outside = root.parent / "elsewhere"
        outside.mkdir()
        symlink_or_skip(root / "notes" / "alias", outside, target_is_directory=True)
        _refused(
            root,
            "unsafe_path",
            lambda: save_skill_file(
                root, "notes", "alias/x.md", _TEXT, expected_digest=None
            ),
        )
        assert list(outside.iterdir()) == []

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no mkfifo")
    def test_a_fifo_at_the_target_is_never_replaced(self, root: Path) -> None:
        fifo = root / "notes" / "pipe.txt"
        os.mkfifo(fifo)
        box: dict[str, Any] = {}

        def work() -> None:
            for key, digest in (("create", None), ("replace", _digest(b""))):
                try:
                    save_skill_file(
                        root, "notes", "pipe.txt", _TEXT, expected_digest=digest
                    )
                except SkillError as exc:
                    box[key] = exc.details["code"]

        before = _snapshot(root)
        assert run_unless_fifo_blocks(work, fifo)
        assert box == {"create": "exists", "replace": "unsafe_path"}
        assert _snapshot(root) == before

    def test_a_file_where_a_folder_goes_is_refused(self, root: Path) -> None:
        _refused(
            root,
            "unsafe_path",
            lambda: save_skill_file(
                root, "pdf-tools", "reference.md/x.md", _TEXT, expected_digest=None
            ),
        )

    def test_a_folder_where_the_file_goes_is_refused(self, root: Path) -> None:
        _refused(
            root,
            "unsafe_path",
            lambda: save_skill_file(
                root, "pdf-tools", "scripts", _TEXT, expected_digest=None
            ),
        )

    def test_a_missing_skill_folder_is_not_found(self, root: Path) -> None:
        _refused(
            root,
            "not_found",
            lambda: save_skill_file(
                root, "absent", "a.md", _TEXT, expected_digest=None
            ),
        )

    def test_a_failed_replace_leaves_the_file_and_no_temp(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        got = read_skill_file(root, "pdf-tools", "reference.md")

        def refuse(src: str, dst: str) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(editing.os, "replace", refuse)
        error = _refused(
            root,
            "io",
            lambda: save_skill_file(
                root, "pdf-tools", "reference.md", _TEXT, expected_digest=got["digest"]
            ),
        )
        assert "disk full" not in str(error)

    def test_a_failed_create_removes_the_folders_it_made(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(src: str, dst: str) -> None:
            raise OSError("no links here")

        monkeypatch.setattr(editing.os, "link", refuse)
        _refused(
            root,
            "io",
            lambda: save_skill_file(
                root, "notes", "brand/new/deep/doc.md", _TEXT, expected_digest=None
            ),
        )

    def test_two_racing_creates_one_wins(self, root: Path) -> None:
        start = threading.Barrier(4)
        results: list[str] = []

        def create(n: int) -> None:
            start.wait()
            try:
                save_skill_file(
                    root, "notes", "race.md", f"writer {n}\n", expected_digest=None
                )
                results.append(f"ok {n}")
            except SkillError as exc:
                results.append(exc.details["code"])

        threads = [threading.Thread(target=create, args=(n,)) for n in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert sorted(r.split()[0] for r in results) == ["exists"] * 3 + ["ok"]
        (winner,) = [r for r in results if r.startswith("ok")]
        stored = (root / "notes" / "race.md").read_text(encoding="utf-8")
        assert stored == f"writer {winner.split()[1]}\n"

    def test_two_saves_with_one_digest_one_wins(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The digest check and the replace share one lock hold (D-004).

        The stored read is slowed, so without the lock both saves read the old
        digest before either writes and both succeed (the lock mutant fails here)."""
        got = read_skill_file(root, "pdf-tools", "reference.md")
        real = editing._read_stored_for_change

        def slow(target: Path) -> bytes:
            data = real(target)
            time.sleep(0.2)
            return data

        monkeypatch.setattr(editing, "_read_stored_for_change", slow)
        start = threading.Barrier(2)
        results: list[str] = []

        def save(n: int) -> None:
            start.wait()
            try:
                save_skill_file(
                    root,
                    "pdf-tools",
                    "reference.md",
                    got["text"] + f"edit {n}\n",
                    expected_digest=got["digest"],
                )
                results.append("ok")
            except SkillError as exc:
                results.append(exc.details["code"])

        threads = [threading.Thread(target=save, args=(n,)) for n in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert sorted(results) == ["conflict", "ok"]


class TestLookalikeCreate:
    """A create whose name differs from a stored one only by case, Unicode form or an
    invisible joiner is refused, as the OKF editor refuses it: the two would be one file
    on Windows or macOS and look like one file in a listing."""

    @pytest.mark.parametrize(
        ("stored", "asked"),
        [
            ("memo.md", "Memo.md"),
            ("caf\u00e9.md", "cafe\u0301.md"),
            ("report.md", "re\u00adport.md"),
            ("assets/a.md", "Assets/b.md"),
        ],
    )
    def test_a_lookalike_of_an_existing_name_is_exists(
        self, root: Path, stored: str, asked: str
    ) -> None:
        save_skill_file(root, "notes", stored, _TEXT, expected_digest=None)
        _refused(
            root,
            "exists",
            lambda: save_skill_file(root, "notes", asked, _TEXT, expected_digest=None),
        )

    def test_another_name_beside_it_and_a_replace_of_it_still_save(
        self, root: Path
    ) -> None:
        digest = save_skill_file(root, "notes", "memo.md", _TEXT, expected_digest=None)
        save_skill_file(root, "notes", "memos.md", _TEXT, expected_digest=None)
        save_skill_file(root, "notes", "memo.md", "new\n", expected_digest=digest)
        _loads_clean(root, "notes", "memos.md")


class TestDelete:
    def test_delete_with_the_digest_removes_the_file(self, root: Path) -> None:
        got = read_skill_file(root, "pdf-tools", "reference.md")
        delete_skill_file(
            root, "pdf-tools", "reference.md", expected_digest=got["digest"]
        )
        assert not (root / "pdf-tools" / "reference.md").exists()
        skill = load_skills(root).get("pdf-tools")
        assert skill is not None and skill.resources == ("scripts/extract.py",)

    def test_a_folder_left_empty_is_kept(self, root: Path) -> None:
        got = read_skill_file(root, "pdf-tools", "scripts/extract.py")
        delete_skill_file(
            root, "pdf-tools", "scripts/extract.py", expected_digest=got["digest"]
        )
        assert (root / "pdf-tools" / "scripts").is_dir()

    def test_skill_md_is_never_deleted(self, root: Path) -> None:
        got = read_skill_file(root, "notes", "SKILL.md")
        _refused(
            root,
            "reserved",
            lambda: delete_skill_file(
                root, "notes", "SKILL.md", expected_digest=got["digest"]
            ),
        )

    def test_a_wrong_digest_keeps_the_file(self, root: Path) -> None:
        _refused(
            root,
            "conflict",
            lambda: delete_skill_file(
                root, "pdf-tools", "reference.md", expected_digest="0"
            ),
        )

    def test_a_missing_file_is_not_found(self, root: Path) -> None:
        _refused(
            root,
            "not_found",
            lambda: delete_skill_file(root, "notes", "nope.md", expected_digest="0"),
        )

    def test_a_folder_is_never_deleted(self, root: Path) -> None:
        _refused(
            root,
            "unsafe_path",
            lambda: delete_skill_file(
                root, "pdf-tools", "scripts", expected_digest="0"
            ),
        )

    def test_a_symlink_is_never_deleted(self, root: Path) -> None:
        outside = root.parent / "outside.txt"
        outside.write_text(_TEXT, encoding="utf-8")
        symlink_or_skip(root / "notes" / "leak.txt", outside)
        _refused(
            root,
            "unsafe_path",
            lambda: delete_skill_file(
                root, "notes", "leak.txt", expected_digest=_digest(_TEXT.encode())
            ),
        )
        assert outside.read_text(encoding="utf-8") == _TEXT

    def test_a_symlinked_skill_folder_is_never_written(
        self, root: Path, tmp_path: Path
    ) -> None:
        elsewhere = tmp_path / "elsewhere"
        shutil.copytree(root / "notes", elsewhere)
        symlink_or_skip(root / "linked", elsewhere, target_is_directory=True)
        got = read_skill_file(root, "linked", "SKILL.md")
        before = _snapshot(elsewhere)
        _refused(
            root,
            "unsafe_path",
            lambda: delete_skill_file(
                root, "linked", "SKILL.md", expected_digest=got["digest"]
            ),
        )
        assert _snapshot(elsewhere) == before


class TestAtomicWrite:
    """The local copy of the atomic write (D-010 of plan d7719b03: one per store)."""

    def test_an_exclusive_write_never_replaces_an_existing_file(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "doc.md"
        path.write_bytes(b"first")
        with pytest.raises(FileExistsError):
            editing._atomic_write(path, b"second", exclusive=True, mode=0o666)
        assert path.read_bytes() == b"first"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["doc.md"]

    @posix_only("POSIX permission bits")
    def test_a_replace_with_a_mode_sets_it_exactly(
        self, tmp_path: Path, umask_022: None
    ) -> None:
        skip_if_root()
        path = tmp_path / "run.py"
        path.write_bytes(b"old")
        editing._atomic_write(path, b"new", exclusive=False, mode=0o775)
        assert stat.S_IMODE(os.lstat(path).st_mode) == 0o775
        assert path.read_bytes() == b"new"


class TestReviewFixes:
    """Step 10 of plan f6945fe6, fix round A: each row failed on the parent commit."""

    @pytest.mark.parametrize("path", ["Skill.md/x.md", "SKILL.MD/a/b.md", "skill.md/x"])
    def test_a_case_variant_of_skill_md_is_no_folder_name(
        self, root: Path, path: str
    ) -> None:
        # A1: a folder named like SKILL.md would make the skill unloadable for good
        _refused(
            root,
            "reserved",
            lambda: save_skill_file(
                root, "pdf-tools", path, "x\n", expected_digest=None
            ),
        )

    def test_the_reserved_wording_is_not_the_delete_wording(self, root: Path) -> None:
        # A10: a read of a case variant says the name is reserved, not "cannot be deleted"
        refused = _refused(
            root, "reserved", lambda: read_skill_file(root, "notes", "SKILL.MD")
        )
        assert "deleted" not in str(refused)
        got = read_skill_file(root, "notes", "SKILL.md")
        refused = _refused(
            root,
            "reserved",
            lambda: delete_skill_file(
                root, "notes", "SKILL.md", expected_digest=got["digest"]
            ),
        )
        assert "cannot be deleted" in str(refused)

    @posix_only("POSIX permission bits")
    def test_a_read_only_file_opens_view_only_and_is_never_replaced(
        self, root: Path
    ) -> None:
        # A3: the replace needs only the folder's write bit; the file's own must count
        skip_if_root()
        target = root / "pdf-tools" / "reference.md"
        target.chmod(0o444)
        got = read_skill_file(root, "pdf-tools", "reference.md")
        assert got["editable"] is False and got["reason"] == "the file is read-only"
        _refused(
            root,
            "io",
            lambda: save_skill_file(
                root,
                "pdf-tools",
                "reference.md",
                "new\n",
                expected_digest=got["digest"],
            ),
        )

    @posix_only("POSIX permission bits")
    def test_a_file_in_a_read_only_folder_opens_view_only(self, root: Path) -> None:
        skip_if_root()
        folder = root / "pdf-tools" / "scripts"
        folder.chmod(0o555)
        try:
            got = read_skill_file(root, "pdf-tools", "scripts/extract.py")
        finally:
            folder.chmod(0o755)
        assert got["editable"] is False and got["reason"] == "the folder is read-only"

    @posix_only("POSIX setuid and setgid bits")
    def test_a_replace_keeps_the_setuid_bit(self, root: Path) -> None:
        # A6: Linux clears setuid and setgid on a write, so the mode is set after it
        target = root / "pdf-tools" / "scripts" / "extract.py"
        target.chmod(0o4755)
        if stat.S_IMODE(os.lstat(target).st_mode) != 0o4755:
            pytest.skip("this file system does not keep a setuid bit")
        got = read_skill_file(root, "pdf-tools", "scripts/extract.py")
        save_skill_file(
            root,
            "pdf-tools",
            "scripts/extract.py",
            got["text"] + "# x\n",
            expected_digest=got["digest"],
        )
        assert stat.S_IMODE(os.lstat(target).st_mode) == 0o4755

    def test_a_folder_swapped_for_a_link_after_the_check_is_refused(
        self, root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A7: another process turns an existing folder into a link between the check
        # and the write; the walk of the parents sees it (a window remains after it)
        outside = tmp_path / "outside"
        outside.mkdir()
        real = editing._target

        def swap(directory: Path, parts: tuple[str, ...], **kwargs) -> Path:
            found = real(directory, parts, **kwargs)
            scripts = directory / "scripts"
            if scripts.is_dir() and not scripts.is_symlink():
                shutil.rmtree(scripts)
                symlink_or_skip(scripts, outside, target_is_directory=True)
            return found

        monkeypatch.setattr(editing, "_target", swap)
        with pytest.raises(SkillError) as caught:
            save_skill_file(
                root, "pdf-tools", "scripts/new.py", "x = 1\n", expected_digest=None
            )
        assert caught.value.details["code"] == "unsafe_path"
        assert list(outside.iterdir()) == []

    def test_create_skill_promises_no_error_not_no_issue(self, root: Path) -> None:
        # A12: a folder name holding "claude" loads with the name-reserved warning
        assert "no error" in (create_skill.__doc__ or "")
        create_skill(root, "claude-notes")
        catalog = load_skills(root)
        assert catalog.get("claude-notes") is not None
        assert [i for i in catalog.issues if i.severity == "error"] == []

    def test_a_resource_needs_a_folder_that_holds_skill_md(self, root: Path) -> None:
        # A2: a folder the loader does not read is no skill: no read, no write
        (root / "orphan").mkdir()
        (root / "orphan" / "note.md").write_text("x\n", encoding="utf-8")
        _refused(root, "not_found", lambda: read_skill_file(root, "orphan", "note.md"))
        _refused(
            root,
            "not_found",
            lambda: save_skill_file(
                root, "orphan", "new.md", "x\n", expected_digest=None
            ),
        )
        _refused(
            root,
            "not_found",
            lambda: delete_skill_file(
                root, "orphan", "note.md", expected_digest=_digest(b"x\n")
            ),
        )

    def test_a_linked_folder_with_no_skill_md_is_not_read(
        self, root: Path, tmp_path: Path
    ) -> None:
        outside = tmp_path / "plain"
        outside.mkdir()
        (outside / "secret.txt").write_text("secret\n", encoding="utf-8")
        symlink_or_skip(root / "slash", outside, target_is_directory=True)
        _refused(
            root, "not_found", lambda: read_skill_file(root, "slash", "secret.txt")
        )

    def test_an_earlier_claim_is_a_check_issue_and_an_invalid_save(
        self, root: Path
    ) -> None:
        # A4: the claim is an error issue of the check, so a save is `invalid` with it
        (root / "aaa").mkdir()
        (root / "aaa" / "SKILL.md").write_text(
            "---\nname: notes\ndescription: Claims it.\n---\n", encoding="utf-8"
        )
        got = read_skill_file(root, "notes", "SKILL.md")
        found = check_skill_file("notes", "SKILL.md", got["text"], root=root)
        assert [(i.code, i.severity) for i in found] == [("name-claimed", "error")]
        assert check_skill_file("notes", "SKILL.md", got["text"]) == []
        refused = _refused(
            root,
            "invalid",
            lambda: save_skill_file(
                root, "notes", "SKILL.md", got["text"], expected_digest=got["digest"]
            ),
        )
        assert [i["code"] for i in refused.details["issues"]] == ["name-claimed"]
