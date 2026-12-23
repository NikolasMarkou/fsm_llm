"""Path confinement: `resolve_within`, the one shared containment check."""

from __future__ import annotations

import errno
import os
import sys
from pathlib import Path

# --------------------------------------------------------------
# Path Confinement
# --------------------------------------------------------------

#: ``OSError.winerror`` of a Windows symlink loop (no ``ELOOP`` there):
#: ERROR_CANT_RESOLVE_FILENAME. 1920 (ERROR_CANT_ACCESS_FILE) is NOT a loop code:
#: Windows also returns it for reparse points it cannot follow (WSL links, app
#: execution aliases, cloud placeholders), which CPython's own ``ntpath.realpath``
#: tolerates; add it only after a Windows run shows the loop raising it.
_WIN_LOOP_ERRORS = (1921,)


def resolve_within(root: Path, relative: str | os.PathLike[str]) -> Path | None:
    """Resolve *relative* under *root* and return it only if it stays inside.

    The one shared path confinement: never re-inline it.

    - ``root`` must be ALREADY resolved (absolute, no symlinks). An unresolved
      root fails closed: ``None`` comes back for every input.
    - ``relative`` is joined under ``root``. An absolute value replaces
      ``root`` in the join and is refused unless it lands inside ``root``.
    - Returns the fully resolved absolute path when it equals ``root`` or lies
      below it, else ``None``. The target need not exist and is not touched.
    - Raises ``ValueError`` for an embedded NUL byte in *relative* and
      ``RuntimeError`` or ``OSError`` for a symlink loop; other
      ``Path.resolve()`` errors propagate. The caller decides how to refuse.

    The order is load-bearing: resolve first, compare second, and compare path
    components. A lexical check before resolving (``startswith``, a ``..``
    scan, ``os.path.normpath``) passes a symlink created inside the root that
    points outside it, and ``/tmp/ws-evil`` is a string-prefix of ``/tmp/ws``.

    Not covered: a symlink swapped in between this call and the caller's open.
    """
    # Raised here on every platform: Windows with Python 3.13 or later no
    # longer raises it from resolve().
    if "\0" in os.fspath(relative):
        raise ValueError("embedded null byte")
    resolved = (root / relative).resolve()
    if sys.version_info >= (3, 13):
        # Python 3.13 made the non-strict resolve() above stop quietly at a
        # symlink loop and return the looped path; 3.11 and 3.12 raise
        # RuntimeError. A strict resolve of the result raises ELOOP again, so a
        # loop raises on every version. A missing target is fine and stays
        # allowed. Windows has no ELOOP: its loop is
        # ERROR_CANT_RESOLVE_FILENAME (1921), which the non-strict resolve()
        # swallows.
        try:
            resolved.resolve(strict=True)
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            if exc.errno == errno.ELOOP or winerror in _WIN_LOOP_ERRORS:
                raise
    if resolved == root or root in resolved.parents:
        return resolved
    return None
