"""What the handler path of the hook presets sent and returned, recorded before they ran as graphs.

- ``data() -> dict``: the parsed fixture (cached): ``{"_meta": ..., "rows": {row: {"requests", "outcome",
  "texts"?}}}``. ``requests`` are the ``{call, label, sha256}`` rows of ``pattern_runs``, ``outcome`` the
  record of ``pattern_runs._outcome`` (the tool parameters are the real values of the handler path), ``texts``
  the normalised full requests (absent for the two ``*_stream`` rows, which send the requests of their plain
  run: the old golden test pinned that equality).
- ``row(name) -> dict``: one row; a name the freeze never ran is a ``KeyError`` that says how to extend it.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "executables"
    / "preset_handler_rows.json"
)
REGENERATE = (
    "the fixture is frozen from the handler path at commit c691ce4c and has no command that rewrites it "
    "from this tree; a row the freeze never ran is a test asking for something new: extend the freeze "
    "from a git archive of c691ce4c (plan 791517ca, step3-freeze.py), do not edit the file"
)


@functools.cache
def data() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(PATH.read_text(encoding="utf-8"))
    return loaded


def row(name: str) -> dict[str, Any]:
    """The recorded handler row *name* (see the module text)."""
    try:
        found: dict[str, Any] = data()["rows"][name]
    except KeyError:
        raise KeyError(
            f"preset_handler_rows.json has no row {name!r}: {REGENERATE}"
        ) from None
    return found
