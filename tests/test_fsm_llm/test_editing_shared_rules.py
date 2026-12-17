"""The refusals the OKF and the Agent Skills file editors have in common.

One row per rule, run against both editors: the code, the whole message and, where two
checks could answer, which one does. The rules are served by ``fsm_llm.fileio``; the
message tables, the locks and the id and path rules stay in each package.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.definitions import FSMError, OKFError, SkillError
from fsm_llm.okf import editing as okf_editing
from fsm_llm.okf.constants import (
    OKF_MAX_FILE_BYTES,
)
from fsm_llm.skills import editing as skills_editing
from fsm_llm.skills.constants import (
    SKILL_MAX_FILE_BYTES,
)
from tests.conftest import skip_if_root, symlink_or_skip

_TEXT = "---\ntype: Concept\n---\nbody\n"
_EDITED = "---\ntype: Concept\n---\nedited\n"


@dataclass(frozen=True)
class _Editor:
    """One editor behind one shape: ``path`` is a file name inside its folder."""

    module: Any
    error: type[FSMError]
    cap: int
    folder: Path
    read: Callable[[str], dict[str, Any]]
    save: Callable[[str, str | None], str]
    delete: Callable[[str, Any], None]
    open_root: Callable[[Any], Any]
    child: str
    not_found: str
    exists: str
    lookalike: str
    not_text: str
    link: str
    directory: str

    def file(self, name: str) -> Path:
        return self.folder / name


def _okf(root: Path) -> _Editor:
    bundle = root / "demo"
    bundle.mkdir(parents=True)

    def cid(name: str) -> str:
        return name.removesuffix(".md")

    exists = "a file or folder with that name, or a lookalike of it, exists"
    return _Editor(
        module=okf_editing,
        error=OKFError,
        cap=OKF_MAX_FILE_BYTES,
        folder=bundle,
        read=lambda n: okf_editing.read_concept_file(bundle, cid(n)),
        save=lambda n, d: okf_editing.save_concept_file(
            bundle, cid(n), _EDITED, expected_digest=d
        ),
        delete=lambda n, d: okf_editing.delete_concept_file(
            bundle, cid(n), expected_digest=d
        ),
        open_root=lambda r: okf_editing.bundle_path(r, "demo"),
        child="demo",
        not_found="no such bundle or concept",
        exists=exists,
        lookalike=exists,
        not_text="the text is not valid UTF-8",
        # OKF refuses these two in its path check, which says what it found
        link="the target passes through a symbolic link",
        directory="the target is an existing directory",
    )


def _skills(root: Path) -> _Editor:
    folder = root / "demo"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: demo\ndescription: A demo.\n---\n", encoding="utf-8"
    )
    edit = skills_editing
    return _Editor(
        module=edit,
        error=SkillError,
        cap=SKILL_MAX_FILE_BYTES,
        folder=folder,
        read=lambda n: edit.read_skill_file(root, "demo", n),
        save=lambda n, d: edit.save_skill_file(
            root, "demo", n, _EDITED, expected_digest=d
        ),
        delete=lambda n, d: edit.delete_skill_file(root, "demo", n, expected_digest=d),
        open_root=lambda r: edit.skill_path(r, "demo"),
        child="demo",
        not_found="no such skill or file",
        exists="a file or folder with that name exists, or an earlier skill folder declares the name",
        lookalike="a file or folder with a lookalike of that name exists",
        not_text="the text is not UTF-8 text without NUL bytes",
        link=_UNSAFE,
        directory=_UNSAFE,
    )


_UNSAFE = "the target is a link, a special file or not where it should be"
_TOO_LARGE = "the file is over the size limit"
_CONFLICT = "the file changed since it was read"
_IO = "the file system refused the operation"


@pytest.fixture(params=[_okf, _skills], ids=["okf", "skills"])
def editor(request: pytest.FixtureRequest, tmp_path: Path) -> _Editor:
    made: _Editor = request.param(tmp_path / "root")
    # bytes: `write_text` would store CRLF on Windows, and the editors read exact bytes
    made.file("a.md").write_bytes(_TEXT.encode())
    return made


def _refused(
    editor: _Editor, code: str, message: str, act: Callable[[], object]
) -> None:
    with pytest.raises(editor.error) as caught:
        act()
    assert caught.value.details == {"code": code}
    assert str(caught.value) == message


def _digest_of(editor: _Editor, name: str = "a.md") -> str:
    digest: str = editor.read(name)["digest"]
    return digest


posix = pytest.mark.skipif(os.name != "posix", reason="POSIX file modes and FIFOs")


class TestRoot:
    def test_a_missing_root(self, editor: _Editor, tmp_path: Path) -> None:
        _refused(
            editor,
            "not_found",
            editor.not_found,
            lambda: editor.open_root(tmp_path / "nope"),
        )

    def test_a_root_that_is_a_file(self, editor: _Editor) -> None:
        _refused(
            editor,
            "not_found",
            editor.not_found,
            lambda: editor.open_root(editor.file("a.md")),
        )

    def test_a_root_that_is_no_path(self, editor: _Editor) -> None:
        _refused(editor, "io", _IO, lambda: editor.open_root(7))

    def test_the_child_of_a_root_is_returned_resolved(
        self, editor: _Editor, tmp_path: Path
    ) -> None:
        link = tmp_path / "alias"
        symlink_or_skip(link, editor.folder.parent, target_is_directory=True)
        assert editor.open_root(link) == editor.folder.resolve()

    def test_a_child_that_is_a_link(self, editor: _Editor, tmp_path: Path) -> None:
        other = tmp_path / "other"
        other.mkdir()
        symlink_or_skip(other / "demo", editor.folder, target_is_directory=True)
        _refused(editor, "unsafe_path", _UNSAFE, lambda: editor.open_root(other))


class TestStoredRead:
    def test_a_missing_file(self, editor: _Editor) -> None:
        _refused(editor, "not_found", editor.not_found, lambda: editor.read("b.md"))

    def test_a_link(self, editor: _Editor) -> None:
        symlink_or_skip(editor.file("b.md"), editor.file("a.md"))
        _refused(editor, "unsafe_path", editor.link, lambda: editor.read("b.md"))

    def test_a_directory(self, editor: _Editor) -> None:
        editor.file("b.md").mkdir()
        _refused(editor, "unsafe_path", editor.directory, lambda: editor.read("b.md"))

    @posix
    def test_a_fifo(self, editor: _Editor) -> None:
        os.mkfifo(editor.file("b.md"))
        _refused(editor, "unsafe_path", _UNSAFE, lambda: editor.read("b.md"))

    def test_a_file_over_the_cap(self, editor: _Editor) -> None:
        editor.file("b.md").write_bytes(b"x" * (editor.cap + 1))
        _refused(editor, "too_large", _TOO_LARGE, lambda: editor.read("b.md"))

    def test_a_file_at_the_cap(self, editor: _Editor) -> None:
        editor.file("b.md").write_bytes(b"x" * editor.cap)
        assert len(editor.read("b.md")["text"]) == editor.cap

    @posix
    def test_an_unreadable_file(self, editor: _Editor) -> None:
        skip_if_root()
        editor.file("a.md").chmod(0o000)
        try:
            _refused(editor, "io", _IO, lambda: editor.read("a.md"))
        finally:
            editor.file("a.md").chmod(0o644)

    def test_a_name_stored_under_another_spelling(
        self, editor: _Editor, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _case_insensitive(monkeypatch, editor.file("B.md"))
        _refused(editor, "not_found", editor.not_found, lambda: editor.read("B.md"))


def _case_insensitive(monkeypatch: pytest.MonkeyPatch, seen: Path) -> None:
    """``lexists`` finds *seen* although no entry is stored under that spelling."""
    real = os.path.lexists
    monkeypatch.setattr(
        os.path, "lexists", lambda p: os.fspath(p) == os.fspath(seen) or real(p)
    )


class TestViewReason:
    def test_a_writable_text(self, editor: _Editor) -> None:
        got = editor.read("a.md")
        assert (got["editable"], got["reason"], got["text"]) == (True, None, _TEXT)

    def test_not_utf8(self, editor: _Editor) -> None:
        editor.file("a.md").write_bytes(b"\xff")
        got = editor.read("a.md")
        assert (got["editable"], got["reason"]) == (False, "not UTF-8 text")

    @posix
    def test_a_read_only_file_comes_before_not_utf8(self, editor: _Editor) -> None:
        skip_if_root()
        editor.file("a.md").write_bytes(b"\xff")
        editor.file("a.md").chmod(0o444)
        assert editor.read("a.md")["reason"] == "the file is read-only"

    @posix
    def test_a_read_only_folder_comes_before_a_read_only_file(
        self, editor: _Editor
    ) -> None:
        skip_if_root()
        editor.file("a.md").chmod(0o444)
        editor.folder.chmod(0o555)
        try:
            assert editor.read("a.md")["reason"] == "the folder is read-only"
        finally:
            editor.folder.chmod(0o755)


class TestReplace:
    def test_a_file_that_vanished(self, editor: _Editor) -> None:
        _refused(editor, "conflict", _CONFLICT, lambda: editor.save("b.md", "0" * 64))

    def test_a_wrong_digest(self, editor: _Editor) -> None:
        _refused(editor, "conflict", _CONFLICT, lambda: editor.save("a.md", "0" * 64))
        assert editor.file("a.md").read_text(encoding="utf-8") == _TEXT

    def test_a_digest_that_is_no_string(self, editor: _Editor) -> None:
        _refused(editor, "conflict", _CONFLICT, lambda: editor.save("a.md", 7))  # type: ignore[arg-type]

    def test_the_digest_is_judged_before_the_encoding(self, editor: _Editor) -> None:
        editor.file("a.md").write_bytes(b"\xff")
        _refused(editor, "conflict", _CONFLICT, lambda: editor.save("a.md", "0" * 64))

    def test_a_stored_file_that_is_not_utf8(self, editor: _Editor) -> None:
        editor.file("a.md").write_bytes(b"\xff")
        digest = _digest_of(editor)
        _refused(
            editor, "not_text", editor.not_text, lambda: editor.save("a.md", digest)
        )

    def test_a_nul_in_the_stored_bytes(self, editor: _Editor) -> None:
        editor.file("a.md").write_bytes(b"a\0b")
        digest = _digest_of(editor)
        if editor.module is skills_editing:  # a skill resource is text without NUL
            _refused(
                editor, "not_text", editor.not_text, lambda: editor.save("a.md", digest)
            )
        else:
            editor.save("a.md", digest)
            assert editor.file("a.md").read_text(encoding="utf-8") == _EDITED

    @posix
    def test_a_read_only_file(self, editor: _Editor) -> None:
        skip_if_root()
        digest = _digest_of(editor)
        editor.file("a.md").chmod(0o444)
        _refused(
            editor, "io", "the file is read-only", lambda: editor.save("a.md", digest)
        )

    @posix
    def test_a_read_only_folder(self, editor: _Editor) -> None:
        skip_if_root()
        digest = _digest_of(editor)
        editor.folder.chmod(0o555)
        try:
            _refused(
                editor,
                "io",
                "the folder is read-only",
                lambda: editor.save("a.md", digest),
            )
        finally:
            editor.folder.chmod(0o755)

    @posix
    def test_the_encoding_is_judged_before_the_read_only_bit(
        self, editor: _Editor
    ) -> None:
        skip_if_root()
        editor.file("a.md").write_bytes(b"\xff")
        digest = _digest_of(editor)
        editor.file("a.md").chmod(0o444)
        _refused(
            editor, "not_text", editor.not_text, lambda: editor.save("a.md", digest)
        )

    @posix
    def test_the_permission_bits_are_kept(self, editor: _Editor) -> None:
        editor.file("a.md").chmod(0o751)
        editor.save("a.md", _digest_of(editor))
        assert editor.file("a.md").stat().st_mode & 0o7777 == 0o751

    @posix
    @pytest.mark.parametrize(
        ("becomes", "code", "message"),
        [
            ("nothing", "conflict", _CONFLICT),
            ("directory", "unsafe_path", _UNSAFE),
            ("link", "unsafe_path", _UNSAFE),
            ("below a file", "io", _IO),
        ],
    )
    def test_what_replaced_the_file_between_the_read_and_the_mode(
        self,
        editor: _Editor,
        monkeypatch: pytest.MonkeyPatch,
        becomes: str,
        code: str,
        message: str,
    ) -> None:
        real = os.lstat
        target = editor.file("a.md")
        read = editor.module._read_stored_for_change

        def swapped(path: Path) -> bytes:
            data: bytes = read(path)
            if becomes == "below a file":

                def lstat(p: Any, *args: Any, **kwargs: Any) -> os.stat_result:
                    if os.fspath(p) == os.fspath(target):
                        raise NotADirectoryError(20, "Not a directory")
                    return real(p, *args, **kwargs)

                monkeypatch.setattr(os, "lstat", lstat)
                return data
            target.unlink()
            if becomes == "directory":
                target.mkdir()
            elif becomes == "link":
                symlink_or_skip(target, editor.folder / "elsewhere")
            return data

        monkeypatch.setattr(editor.module, "_read_stored_for_change", swapped)
        digest = _digest_of(editor)
        _refused(editor, code, message, lambda: editor.save("a.md", digest))


def _raises(exc: BaseException) -> Callable[..., None]:
    def act(*args: Any, **kwargs: Any) -> None:
        raise exc

    return act


class TestCreate:
    def test_folders_are_made(self, editor: _Editor) -> None:
        editor.save("x/y/new.md", None)
        assert editor.file("x/y/new.md").read_text(encoding="utf-8") == _EDITED

    def test_a_taken_name(self, editor: _Editor) -> None:
        _refused(editor, "exists", editor.exists, lambda: editor.save("a.md", None))

    def test_a_lookalike(self, editor: _Editor) -> None:
        # a case-insensitive file system (Windows) finds `a.md` under this name: taken, not alike
        message = editor.exists if editor.file("A.md").exists() else editor.lookalike
        _refused(editor, "exists", message, lambda: editor.save("A.md", None))

    def test_a_name_stored_under_another_spelling(
        self, editor: _Editor, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _case_insensitive(monkeypatch, editor.file("B.md"))
        _refused(editor, "exists", editor.exists, lambda: editor.save("B.md", None))

    @pytest.mark.parametrize(
        ("raised", "code"),
        [(FileExistsError("raced"), "exists"), (OSError("no links here"), "io")],
    )
    def test_a_failed_publish_removes_the_folders_it_made(
        self,
        editor: _Editor,
        monkeypatch: pytest.MonkeyPatch,
        raised: OSError,
        code: str,
    ) -> None:
        monkeypatch.setattr(os, "link", _raises(raised))
        message = editor.exists if code == "exists" else _IO
        _refused(editor, code, message, lambda: editor.save("x/y/new.md", None))
        assert not editor.file("x").exists()

    @pytest.mark.parametrize(
        ("raised", "code"),
        [(FileExistsError("raced"), "exists"), (OSError("disk full"), "io")],
    )
    def test_a_failed_folder_removes_the_ones_before_it(
        self,
        editor: _Editor,
        monkeypatch: pytest.MonkeyPatch,
        raised: OSError,
        code: str,
    ) -> None:
        real = os.mkdir

        def mkdir(path: Any, *args: Any) -> None:
            if Path(path).name == "y":
                raise raised
            real(path, *args)

        monkeypatch.setattr(os, "mkdir", mkdir)
        message = editor.exists if code == "exists" else _IO
        _refused(editor, code, message, lambda: editor.save("x/y/new.md", None))
        assert not editor.file("x").exists()

    def test_a_folder_that_was_there_stays(
        self, editor: _Editor, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        editor.file("x").mkdir()
        monkeypatch.setattr(os, "link", _raises(OSError("no links here")))
        _refused(editor, "io", _IO, lambda: editor.save("x/y/new.md", None))
        assert editor.file("x").is_dir() and not editor.file("x/y").exists()

    def test_a_folder_swapped_for_a_link_after_the_check(
        self, editor: _Editor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        real = editor.module._target

        def swap(*args: Any, **kwargs: Any) -> Path:
            found: Path = real(*args, **kwargs)
            symlink_or_skip(editor.file("x"), outside, target_is_directory=True)
            return found

        monkeypatch.setattr(editor.module, "_target", swap)
        _refused(editor, "unsafe_path", _UNSAFE, lambda: editor.save("x/new.md", None))
        assert list(outside.iterdir()) == []


class TestDelete:
    def test_the_file_goes(self, editor: _Editor) -> None:
        editor.delete("a.md", _digest_of(editor))
        assert not editor.file("a.md").exists()

    def test_a_missing_file(self, editor: _Editor) -> None:
        _refused(
            editor, "not_found", editor.not_found, lambda: editor.delete("b.md", "0")
        )

    @pytest.mark.parametrize("digest", ["0" * 64, 7, None])
    def test_a_wrong_digest_keeps_the_file(self, editor: _Editor, digest: Any) -> None:
        _refused(editor, "conflict", _CONFLICT, lambda: editor.delete("a.md", digest))
        assert editor.file("a.md").exists()

    def test_a_file_over_the_cap_is_kept(self, editor: _Editor) -> None:
        editor.file("b.md").write_bytes(b"x" * (editor.cap + 1))
        _refused(editor, "too_large", _TOO_LARGE, lambda: editor.delete("b.md", "0"))
        assert editor.file("b.md").exists()

    @pytest.mark.parametrize(
        ("raised", "code"),
        [(FileNotFoundError("gone"), "not_found"), (PermissionError("no"), "io")],
    )
    def test_a_failed_unlink(
        self,
        editor: _Editor,
        monkeypatch: pytest.MonkeyPatch,
        raised: OSError,
        code: str,
    ) -> None:
        digest = _digest_of(editor)
        with monkeypatch.context() as patched:
            patched.setattr(os, "unlink", _raises(raised))
            message = editor.not_found if code == "not_found" else _IO
            _refused(editor, code, message, lambda: editor.delete("a.md", digest))
