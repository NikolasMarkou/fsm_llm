"""A small human-named store of executable documents: ``<root>/executables/<name>.json``.

It shares the name rule, the confinement, the exclusive create, the object reader
and the ``LibraryError`` of ``fsm_library``; its residuals hold here too. The
documents are ENVELOPES a model may write. A directory registry loads a file as
OPERATOR origin and never applies V7, so a save is where the model-origin check
runs. A file edited by hand after the save is operator input at load.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Collection, Iterable, Mapping
from pathlib import Path
from typing import Any

from fsm_llm.text import safe_text

from .definitions.executable import adapter_label
from .fsm_library import (
    _DESCRIPTION_CHARS,
    LibraryError,
    SaveResult,
    _checked_text,
    _confined,
    _create,
    _entries,
    _mtime,
    _read_object,
    safe_name,
)
from .verify.check import check_executable

__all__ = [
    "executable_path",
    "executables_dir",
    "executables_path",
    "list_executables",
    "load_executable_doc",
    "refuse_reserved",
    "save_executable",
]

_SUBDIR = "executables"
_NOUN = "executable"


def executable_path(root: str | os.PathLike[str], name: str) -> Path:
    """The confined path ``<root>/executables/<safe_name(name)>.json`` (it need not exist).

    A symlink anywhere on it is ``LibraryError`` ``unsafe_path``.
    """
    return _confined(root, f"{_SUBDIR}/{safe_name(name)}.json")


def refuse_reserved(path: Path, reserved: Iterable[str]) -> None:
    """``LibraryError`` ``bad_name`` when the stem of ``path`` equals, in any letter
    case, an id of ``reserved`` (the built-ins a registry serves)."""
    if path.stem.casefold() in {r.casefold() for r in reserved}:
        raise LibraryError(
            f"{path.stem!r} is the id of a built-in executable: a file cannot replace it",
            code="bad_name",
        )


def executables_path(root: str | os.PathLike[str]) -> Path:
    """The confined ``<root>/executables`` path, whether or not it exists yet."""
    return _confined(root, _SUBDIR)


def executables_dir(root: str | os.PathLike[str]) -> Path | None:
    """The confined ``<root>/executables`` directory, or ``None`` when it does not exist.

    It is never created here. The one way a runner or a builder finds the files
    of a library.
    """
    folder = executables_path(root)
    return folder if folder.is_dir() else None


def load_executable_doc(root: str | os.PathLike[str], name: str) -> dict[str, Any]:
    """The stored document as a dict, not validated."""
    return _read_object(executable_path(root, name), _NOUN)


# A save is origin "model" and checked before the file exists; the id comes from the name, never the document, and a built-in id is refused.
def save_executable(
    root: str | os.PathLike[str],
    name: str,
    doc: Any,
    *,
    allow: Mapping[str, Collection[str]] | None,
    bases: Any = None,
    resolver: Callable[[str, str], bool] | None = None,
    reserved: Iterable[str] = (),
    overwrite: bool = False,
) -> SaveResult:
    """Check ``doc`` as a model's document and store it under ``name``.

    ``allow``, ``bases`` and ``resolver`` are those of
    ``load_executable(origin="model")`` (a preset needs ``bases``). The ``id`` is
    set to the name by code. A name equal in any letter case to an id in
    ``reserved`` is ``LibraryError`` ``bad_name``. Any error of
    ``check_executable`` is ``invalid`` and writes nothing; its warnings are
    ``SaveResult.warnings``.
    """
    path = executable_path(root, name)
    refuse_reserved(path, reserved)
    if not isinstance(doc, dict):
        raise LibraryError("the executable must be a JSON object", code="invalid")
    doc = {**doc, "id": path.stem}
    report = check_executable(doc, allow=allow, bases=bases, resolver=resolver)
    text = _checked_text("the executable", report.errors, doc)
    _create(path, text, overwrite, "an executable")
    return SaveResult(path, path.stem, report.warnings)


def _row(
    path: Path,
    bases: Any,
    resolver: Callable[[str, str], bool] | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": path.stem,
        "kind": "",
        "valid": False,
        "mtime": _mtime(path),
        "description": "",
    }
    try:
        data = _read_object(path, _NOUN)
    except LibraryError:
        return row
    row["kind"] = safe_text(adapter_label(data) or "", 40)
    if isinstance(data.get("description"), str):
        row["description"] = safe_text(data["description"], _DESCRIPTION_CHARS)
    report = check_executable(data, bases=bases, resolver=resolver, origin="operator")
    row["valid"] = report.is_valid
    return row


def list_executables(
    root: str | os.PathLike[str],
    *,
    bases: Any = None,
    resolver: Callable[[str, str], bool] | None = None,
) -> list[dict[str, Any]]:
    """The stored executables as ``{name, kind, valid, mtime, description}`` rows, by name.

    ``valid`` is "loads as an operator document" (no allow-list).
    """
    return [_row(p, bases, resolver) for p in _entries(root, _SUBDIR)]
