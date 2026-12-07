"""What the handler path of the hook presets sent and returned, recorded before they ran as graphs (plan 791517ca, step 3).

Until step 3 of plan 791517ca the presets ``verified_react`` and ``auto_memory`` extended the private handler
base ``react_base``: seven rows of ``pattern_request_bytes.json`` pinned the sha256 of every request they sent
and their outcome. Step 3 puts the five presets on the graph ``react`` (``extends: react``) and moves those rows
into the graph golden (``pattern_graph_request_bytes.json``, ``pattern_runs.PRESET_ROWS``). What the handler
path did on each row is kept here as DATA, so the graph run is compared with the real thing request by request
(``graph_differences.explain_run``) and not only with a hash.

The fixture ``tests/fixtures/executables/preset_handler_rows.json`` was written ONCE from a ``git archive`` of
commit c691ce4c (the parent of step 3, the last commit whose presets ran on the handler base) by the one-off
script ``step3-freeze.py`` of the plan directory. It has no command in this tree that rewrites it, and nothing
may edit it by hand to make a graph run pass: a difference is a graph that now behaves otherwise.

Interface contract:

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
#: the plain run each stream row sends the requests of
STREAM_OF = {
    "auto_memory_stream": "auto_memory",
    "verified_react_stream": "verified_react_retry",
}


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
