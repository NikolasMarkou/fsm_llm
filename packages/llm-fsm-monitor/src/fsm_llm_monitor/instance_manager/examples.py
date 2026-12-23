"""The example FSM presets: where they live and how an id is read.

``find_examples_dir`` reads ``parents[5]`` because this file is five directories below the
repository root: moving the file means changing the number. A wrong depth returns
``None``, not an error, and the dashboard then lists no presets. Imports no other module
of the package.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fsm_llm.fileio import read_bytes
from fsm_llm.security import resolve_within


def find_examples_dir() -> Path | None:
    """The ``examples/`` directory of a source checkout, ``None`` in a wheel install."""
    # parents[5] is the repo root: packages/llm-fsm-monitor/src/fsm_llm_monitor/instance_manager/examples.py
    base = Path(__file__).resolve().parents[5] / "examples"
    return base if base.exists() else None


def validate_preset_id(preset_id: str, base: Path) -> Path:
    """The file of a preset ID under *base*.

    ``ValueError`` for an ID that is invalid or escapes the base directory,
    ``FileNotFoundError`` when the path is not an existing ``.json`` file.
    """
    if ".." in preset_id or preset_id.startswith("/"):
        raise ValueError("Invalid preset ID")
    # The confinement test is the shared `security.resolve_within`; the lexical
    # pre-check above stays, as it also refuses `sub/../x.json`, which would
    # land inside.
    try:
        confined = resolve_within(base.resolve(), preset_id)
    except (OSError, RuntimeError, ValueError) as e:
        # an embedded NUL byte, or a symlink loop or unreadable link on the way
        # (`OSError`, `RuntimeError` on Python 3.11 and 3.12): an invalid id, not a 500
        raise ValueError("Invalid preset ID") from e
    if confined is None:
        raise ValueError("Invalid preset ID")
    file_path = base / preset_id
    # a directory, the empty id (the base itself) and a non-JSON file are no preset
    # (`_scan_fsm_presets` lists `*/*/*.json`): a 404, not a failed read
    try:
        is_json_file = file_path.suffix == ".json" and file_path.is_file()
    except OSError:  # a name longer than the filesystem allows: no such file, not a 500
        is_json_file = False
    if not is_json_file:
        raise FileNotFoundError(f"Preset not found: {preset_id}")
    return file_path


def read_json_file(path: Path) -> Any:
    """Parse a JSON file as UTF-8, whatever the locale (the one reader of the
    monitor's presets)."""
    raw = read_bytes(path, None, regular_only=True, follow_symlinks=True)
    return json.loads(raw.decode("utf-8"))


def load_preset_json(preset_id: str) -> dict[str, Any]:
    """Read an example FSM preset by ID.

    ``FileNotFoundError`` (no examples directory, or no such preset),
    ``ValueError`` (an ID that escapes the examples directory) or the JSON and
    OS errors of reading the file.
    """
    base = find_examples_dir()
    if base is None:
        raise FileNotFoundError("Examples directory not found")
    result: dict[str, Any] = read_json_file(validate_preset_id(preset_id, base))
    return result
