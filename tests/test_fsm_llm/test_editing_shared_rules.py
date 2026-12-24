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

from fsm_llm import fileio
from fsm_llm.core.definitions import FSMError
from fsm_llm_okf import editing as okf_editing
from fsm_llm_okf.constants import (
    OKF_MAX_FILE_BYTES,
)
from fsm_llm_okf.errors import OKFError
from fsm_llm_skills import editing as skills_editing
from fsm_llm_skills.constants import (
    SKILL_MAX_FILE_BYTES,
)
from fsm_llm_skills.errors import SkillError
from tests.conftest import symlink_or_skip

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


def _digest_of(editor: _Editor) -> str:
    digest: str = editor.read("a.md")["digest"]
    return digest


class TestStoredRead:
    def test_a_missing_file(self, editor: _Editor) -> None:
        _refused(editor, "not_found", editor.not_found, lambda: editor.read("b.md"))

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


def _raises(exc: BaseException) -> Callable[..., None]:
    def act(*args: Any, **kwargs: Any) -> None:
        raise exc

    return act


class TestCreate:
    def test_a_name_stored_under_another_spelling(
        self, editor: _Editor, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _case_insensitive(monkeypatch, editor.file("B.md"))
        _refused(editor, "exists", editor.exists, lambda: editor.save("B.md", None))


class TestReplace:
    @pytest.mark.parametrize(
        ("becomes", "code", "message"),
        [
            ("nothing", "conflict", _CONFLICT),
            ("directory", "unsafe_path", _UNSAFE),
            ("link", "unsafe_path", _UNSAFE),
        ],
    )
    def test_what_replaced_the_file_after_it_was_read_is_never_written_over(
        self,
        editor: _Editor,
        monkeypatch: pytest.MonkeyPatch,
        becomes: str,
        code: str,
        message: str,
    ) -> None:
        digest, target = _digest_of(editor), editor.file("a.md")
        elsewhere = editor.folder / "elsewhere"
        elsewhere.write_bytes(b"untouched")
        read = fileio._read_stored

        def swapped(*args: Any, **kwargs: Any) -> bytes:
            data = read(*args, **kwargs)
            target.unlink()
            if becomes == "directory":
                target.mkdir()
            elif becomes == "link":
                symlink_or_skip(target, elsewhere)
            return data

        monkeypatch.setattr(fileio, "_read_stored", swapped)
        _refused(editor, code, message, lambda: editor.save("a.md", digest))
        assert elsewhere.read_bytes() == b"untouched"


class TestDelete:
    @pytest.mark.parametrize(
        ("raised", "code"),
        [(FileNotFoundError("gone"), "not_found"), (PermissionError("no"), "io")],
    )
    def test_a_failed_unlink_is_a_refusal(
        self,
        editor: _Editor,
        monkeypatch: pytest.MonkeyPatch,
        raised: OSError,
        code: str,
    ) -> None:
        digest = _digest_of(editor)
        monkeypatch.setattr(os, "unlink", _raises(raised))
        message = editor.not_found if code == "not_found" else _IO
        _refused(editor, code, message, lambda: editor.delete("a.md", digest))

    def test_a_missing_file(self, editor: _Editor) -> None:
        _refused(
            editor, "not_found", editor.not_found, lambda: editor.delete("b.md", "0")
        )

    @pytest.mark.parametrize("digest", ["0" * 64, 7, None])
    def test_a_wrong_digest_keeps_the_file(self, editor: _Editor, digest: Any) -> None:
        _refused(editor, "conflict", _CONFLICT, lambda: editor.delete("a.md", digest))
        assert editor.file("a.md").exists()
