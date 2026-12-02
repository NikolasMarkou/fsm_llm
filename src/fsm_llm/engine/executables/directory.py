"""One directory of executable documents loaded beside a set of built-ins (the ``--executables DIR`` flag).

Interface contract: ``load_directory_registry(directory, builtins, *, prog, lazy=(), skip_kinds=()) -> ExecutableRegistry``.
*directory* is one directory or a sequence of them (the first one wins an id they share); each must
be an existing directory (``FileNotFoundError`` otherwise, one line for the CLI); *lazy* are
directories that may not exist yet (a library's ``executables`` before its first save): they come
after *directory* and contribute nothing until they exist, then at every ``reload()``;
*builtins* are registered FIRST, so a file whose id collides with one is refused and never replaces
it. The file rules are the registry's (sorted ``*.json`` in any case of the suffix, a BOM accepted, a
symbolic link or a file over ``MAX_DOCUMENT_BYTES`` skipped). Each unreadable or invalid file and each
collision is ONE stderr line ``<prog>: warning: <label>: <why>``, capped and control-stripped, and the
load goes on; a file that fails and whose ``kind`` is in *skip_kinds* (a kind this command cannot serve
and never offers, e.g. a saved ``workflow`` for ``fsm-llm-meta``) is left out with no line. A file here loads as OPERATOR origin (the registry default), never as a model document:
nothing in it passes the V7 allow-list, so the directory is as trusted as the command line.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path

from fsm_llm.cli_support import report_error
from fsm_llm.frontmatter import read_bytes
from fsm_llm.text import capped_line

from .protocol import Executable
from .registry import MAX_DOCUMENT_BYTES, ExecutableRegistry


def load_directory_registry(
    directory: Path | Sequence[Path],
    builtins: Iterable[Executable],
    *,
    prog: str,
    lazy: Sequence[Path] = (),
    skip_kinds: Collection[str] = (),
) -> ExecutableRegistry:
    """The registry of *builtins* plus the documents of *directory* (see the module docstring)."""
    directories = [directory] if isinstance(directory, Path) else list(directory)
    for each in directories:
        if not each.is_dir():
            raise FileNotFoundError(f"--executables {each}: not an existing directory")
    registry = ExecutableRegistry([*directories, *lazy])
    for executable in builtins:
        registry.register(executable)
    report = registry.reload()
    for label, reasons in report.failed.items():
        if skip_kinds and _kind_of(label) in skip_kinds:
            continue
        for reason in reasons:
            report_error(prog, f"warning: {label}: {capped_line(reason, 300)}")
    for collision in report.collisions:
        report_error(prog, f"warning: {capped_line(collision, 300)}")
    return registry


def _kind_of(label: str) -> str | None:
    """The ``kind`` a failed file's document declares, ``None`` when it cannot be read as one."""
    try:
        path = Path(label)
        if path.is_symlink() or not path.is_file():
            return None  # skipped by the registry, never read here
        # bounded: a file that grew after the listing is not read whole
        raw = read_bytes(path, MAX_DOCUMENT_BYTES)
        if len(raw) > MAX_DOCUMENT_BYTES:
            return None
        data = json.loads(raw.decode("utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    kind = data.get("kind") if isinstance(data, dict) else None
    return kind if isinstance(kind, str) else None
