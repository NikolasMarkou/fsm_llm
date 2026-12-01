"""The plain-file store of design sessions: ``<root>/design/<name>.json``.

Layer ``core`` (plan 030aea07, step 22). It is the third folder of the library beside ``fsms/``
(``core.fsm_library``) and ``executables/`` (``core.executable_library``), shares their helpers (the
confinement, the exclusive create, the capped read) and knows nothing of what a design session is:
the file is one JSON object, its meaning is ``fsm_llm.agents.meta_design.store``.

Interface contract (``root`` is a path, expanded and resolved on each call; nothing is created until
the first save):
    - ``design_path(root, name)`` -> the confined path ``<root>/design/<safe_name(name)>.json``; a
      symlink anywhere on it is ``LibraryError`` ``unsafe_path``, a bad name ``bad_name``.
    - ``save_design(root, name, doc, *, overwrite=False)`` -> the path written. ``doc`` is a JSON
      object; text over ``MAX_DESIGN_BYTES`` is ``invalid`` (nothing written). ``overwrite=False``
      creates exclusively (an existing name is ``exists``, atomically), ``True`` replaces by a temp
      file in the same folder and ``os.replace`` (a reader sees the old file or the new one). The
      file is created with mode 0600 (owner only): it holds the user's own words (D-041).
    - ``load_design(root, name)`` -> the object as stored; ``not_found``, ``io`` or ``invalid`` (over
      ``MAX_DESIGN_BYTES``, not JSON, not an object, nested too deep, not a regular file).
    - ``list_designs(root)`` -> ``[(name, mtime, document_or_None)]`` of the ``MAX_DESIGNS_LISTED``
      NEWEST files (by modified time, then name), sorted by name; ``None`` for a file that cannot
      be read as an object. A symlink, a directory or a file that is no library name is skipped;
      ``[]`` for no folder.
    - ``LibraryError`` (``core.fsm_library``) carries the ``code`` of every refusal.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .fsm_library import (
    LibraryError,
    _confined,
    _create,
    _entries,
    _mtime,
    _read_object,
    safe_name,
)

__all__ = [
    "MAX_DESIGNS_LISTED",
    "MAX_DESIGN_BYTES",
    "design_path",
    "list_designs",
    "load_design",
    "save_design",
]

MAX_DESIGN_BYTES = 4 * 2**20  # twenty versions of drafts the builder reads, with room
MAX_DESIGNS_LISTED = 100
_SUBDIR = "design"
_DESIGN_MODE = 0o600
_NOUN = "design session"


def design_path(root: str | os.PathLike[str], name: str) -> Path:
    """The confined path ``<root>/design/<safe_name(name)>.json`` (it need not exist)."""
    return _confined(root, f"{_SUBDIR}/{safe_name(name)}.json")


def save_design(
    root: str | os.PathLike[str],
    name: str,
    doc: Any,
    *,
    overwrite: bool = False,
) -> Path:
    """Store ``doc`` under ``name``; see the module contract."""
    path = design_path(root, name)
    if not isinstance(doc, dict):
        raise LibraryError("a design session must be a JSON object", code="invalid")
    try:
        text = json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    except (TypeError, ValueError, RecursionError) as exc:
        raise LibraryError(
            f"the design session is not JSON: {type(exc).__name__}", code="invalid"
        ) from exc
    size = len(text.encode("utf-8"))
    if size > MAX_DESIGN_BYTES:
        raise LibraryError(
            f"the design session is {size} bytes; a file holds at most {MAX_DESIGN_BYTES}",
            code="invalid",
        )
    # DECISION plan-2026-11-30T235344-030aea07/D-041
    # A design file holds what the user typed (change requests, in full) and every draft, so it is
    # created owner-only (0600), not with the umask like a library entry. Do NOT drop the mode
    # "to match the other folders", and do NOT promise that a secret typed into a request is
    # filtered: nothing here can tell free text from a secret, the file is private instead.
    _create(path, text, overwrite, "a design session", _DESIGN_MODE)
    return path


def load_design(root: str | os.PathLike[str], name: str) -> dict[str, Any]:
    """The stored object as a dict (not interpreted); see the module contract."""
    return _read_object(design_path(root, name), _NOUN, MAX_DESIGN_BYTES)


def list_designs(
    root: str | os.PathLike[str],
) -> list[tuple[str, float, dict[str, Any] | None]]:
    """The stored design sessions, sorted by name; see the module contract."""
    rows: list[tuple[str, float, dict[str, Any] | None]] = []
    # the newest files are kept when there are more than the cap (a name order would drop the newest)
    stamped = [(path, _mtime(path)) for path in _entries(root, _SUBDIR)]
    stamped.sort(key=lambda item: (-item[1], item[0].name))
    newest = sorted(path for path, _ in stamped[:MAX_DESIGNS_LISTED])
    for path in newest:
        try:
            document: dict[str, Any] | None = _read_object(
                path, _NOUN, MAX_DESIGN_BYTES
            )
        except LibraryError:
            document = None
        rows.append((path.stem, _mtime(path), document))
    return rows
