"""The plain-file store of design sessions: ``<root>/design/<name>.json``.

The third folder of the library beside ``fsms/`` and ``executables/``. It shares
the helpers of ``fsm_library`` (confinement, exclusive create, capped read) and its
``LibraryError``, and knows nothing of what a design session is: the file is one
JSON object, and its meaning belongs to the meta-builder.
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
    """Store the JSON object ``doc`` under ``name`` and return the path written.

    Anything but a JSON object, or text over ``MAX_DESIGN_BYTES``, is
    ``LibraryError`` ``invalid`` (nothing written). ``overwrite=False`` creates
    exclusively (an existing name is ``exists``); ``True`` replaces atomically.
    The file is created owner-only (0600): it holds the user's own words.
    """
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
    # Owner-only (0600) on purpose; nothing here filters a secret typed into a request.
    _create(path, text, overwrite, "a design session", _DESIGN_MODE)
    return path


def load_design(root: str | os.PathLike[str], name: str) -> dict[str, Any]:
    """The stored object as a dict, not interpreted.

    Raises ``LibraryError``: ``not_found``, ``io`` or ``invalid`` (over
    ``MAX_DESIGN_BYTES``, not a JSON object, not a regular file).
    """
    return _read_object(design_path(root, name), _NOUN, MAX_DESIGN_BYTES)


def list_designs(
    root: str | os.PathLike[str],
) -> list[tuple[str, float, dict[str, Any] | None]]:
    """``(name, mtime, document_or_None)`` of the stored design sessions, by name.

    Only the ``MAX_DESIGNS_LISTED`` NEWEST files are listed. The document is
    ``None`` for a file that cannot be read as an object. ``[]`` for no folder.
    """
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
