"""A small human-named store of executable documents: ``<root>/executables/<name>.json``.

Layer ``core`` (plan 276ef57a, D-037). It shares the name rule, the confinement,
the exclusive create and the object reader of ``core.fsm_library`` (the same ``LibraryError``).
The documents are ENVELOPES a model may write (a workflow, an agent preset). A directory registry
loads a file as OPERATOR origin and never applies V7, so a save is where the model-origin check runs.

Interface contract (``root`` is a path, resolved on each call; nothing is created before a save):
    - ``executable_path(root, name)`` -> the confined ``<root>/executables/<safe_name>.json``;
      a symlink anywhere on it is ``unsafe_path``.
    - ``save_executable(root, name, doc, *, allow, bases=None, resolver=None, reserved=(),
      overwrite=False, adapter=None)`` -> ``SaveResult``. ``allow``, ``bases`` and ``resolver`` are
      those of ``load_executable(origin="model")`` (a preset needs ``bases`` and e.g.
      ``namespace_resolver()``, which core cannot import); ``adapter`` is that of
      ``check_executable`` (V2 of a workflow: the registry's own refusals, so a saved document is one
      the registry loads; an entry point passes ``adapter_problems`` after importing the package that
      registers the kind). The ``id`` is set to the name by code. A name equal in any case to
      an id in ``reserved`` (the built-ins a registry serves) is ``bad_name``. Any error of
      ``check_executable`` is ``invalid`` and writes nothing; warnings are ``SaveResult.warnings``.
    - ``load_executable_doc(root, name)`` -> the stored object, not validated.
    - ``refuse_reserved(path, reserved)`` -> ``None``, or ``LibraryError`` ``bad_name`` when the stem of
      ``path`` equals in any case an id of ``reserved``: the one rule ``save_executable`` and a
      caller's early check share.
    - ``executables_dir(root)`` -> the confined ``<root>/executables`` directory, or ``None`` when
      it does not exist (it is never created); a symlink on the way is ``unsafe_path``. The one
      way a runner or a builder finds the files of a library.
    - ``executables_path(root)`` -> the same confined path whether or not it exists yet (the monitor
      names it as a registry source before the first save creates it).
    - ``list_executables(root, *, bases=None, resolver=None, adapter=None)`` -> ``[{name, kind,
      valid, mtime, description}]`` by name; ``valid`` is "loads as an operator document" (no
      allow-list; with ``adapter`` the registry's own structure check is part of it).
A file edited by hand after the save is operator input at load; the residuals of ``fsm_library`` hold.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Collection, Iterable, Mapping
from pathlib import Path
from typing import Any

from fsm_llm.text import safe_text

from .fsm_library import (
    _DESCRIPTION_CHARS,
    LibraryError,
    SaveResult,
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
    """The confined path ``<root>/executables/<safe_name(name)>.json`` (it need not exist)."""
    return _confined(root, f"{_SUBDIR}/{safe_name(name)}.json")


def refuse_reserved(path: Path, reserved: Iterable[str]) -> None:
    """``LibraryError`` ``bad_name`` for a stem that is the id of a built-in; see the module contract."""
    if path.stem.casefold() in {r.casefold() for r in reserved}:
        raise LibraryError(
            f"{path.stem!r} is the id of a built-in executable: a file cannot replace it",
            code="bad_name",
        )


def executables_path(root: str | os.PathLike[str]) -> Path:
    """The confined ``<root>/executables`` path (it need not exist); see the module contract."""
    return _confined(root, _SUBDIR)


def executables_dir(root: str | os.PathLike[str]) -> Path | None:
    """The confined ``<root>/executables`` directory, ``None`` when absent; see the module contract."""
    folder = executables_path(root)
    return folder if folder.is_dir() else None


def load_executable_doc(root: str | os.PathLike[str], name: str) -> dict[str, Any]:
    """The stored document as a dict (not validated); see the module contract."""
    return _read_object(executable_path(root, name), _NOUN)


# DECISION plan-2026-11-28T175224-276ef57a/D-037
# A save is origin "model" and runs the whole check BEFORE the file exists: the directory
# registry that later loads the file is operator origin (`engine/executables/directory.py`) and
# never applies V7. The id is taken from the NAME by code, never from the document (a document
# that named a built-in id or another file's id would shadow it), and a name that equals a
# built-in id in any case is refused. Do NOT save as operator origin, do NOT keep the model's
# `id`, do NOT compare names case-sensitively, do NOT skip `executable_path` (confinement).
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
    adapter: Callable[[Any], Iterable[str]] | None = None,
) -> SaveResult:
    """Check ``doc`` as a model's document and store it under ``name``; see the module contract."""
    path = executable_path(root, name)
    refuse_reserved(path, reserved)
    if not isinstance(doc, dict):
        raise LibraryError("the executable must be a JSON object", code="invalid")
    doc = {**doc, "id": path.stem}
    report = check_executable(
        doc, allow=allow, bases=bases, resolver=resolver, adapter=adapter
    )
    if errors := report.errors:
        raise LibraryError(
            f"the executable does not load: {safe_text(errors[0], 300)}"
            + (f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""),
            code="invalid",
            details={"errors": errors},
        )
    try:
        text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise LibraryError(
            f"the executable is not JSON: {exc}", code="invalid"
        ) from exc
    _create(path, text, overwrite, "an executable")
    return SaveResult(path, path.stem, report.warnings)


def _row(
    path: Path,
    bases: Any,
    resolver: Callable[[str, str], bool] | None,
    adapter: Callable[[Any], Iterable[str]] | None,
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
    if isinstance(data.get("kind"), str):
        row["kind"] = safe_text(data["kind"], 40)
    if isinstance(data.get("description"), str):
        row["description"] = safe_text(data["description"], _DESCRIPTION_CHARS)
    report = check_executable(
        data, bases=bases, resolver=resolver, origin="operator", adapter=adapter
    )
    row["valid"] = report.is_valid
    return row


def list_executables(
    root: str | os.PathLike[str],
    *,
    bases: Any = None,
    resolver: Callable[[str, str], bool] | None = None,
    adapter: Callable[[Any], Iterable[str]] | None = None,
) -> list[dict[str, Any]]:
    """The stored executables, sorted by name; see the module contract."""
    return [_row(p, bases, resolver, adapter) for p in _entries(root, _SUBDIR)]
