"""One directory of executable documents loaded beside a set of built-ins (the ``--executables DIR`` flag).

Interface contract: ``load_directory_registry(directory, builtins, *, prog, lazy=()) -> ExecutableRegistry``.
*directory* is one directory or a sequence of them (the first one wins an id they share); each must
be an existing directory (``FileNotFoundError`` otherwise, one line for the CLI); *lazy* are
directories that may not exist yet (a library's ``executables`` before its first save): they come
after *directory* and contribute nothing until they exist, then at every ``reload()``;
*builtins* are registered FIRST, so a file whose id collides with one is refused and never replaces
it. The file rules are the registry's (sorted ``*.json`` in any case of the suffix, a BOM accepted, a
symbolic link or a file over ``MAX_DOCUMENT_BYTES`` skipped). Each unreadable or invalid file and each
collision is ONE stderr line ``<prog>: warning: <label>: <why>``, capped and control-stripped, and the
load goes on. A file here loads as OPERATOR origin (the registry default), never as a model document:
nothing in it passes the V7 allow-list, so the directory is as trusted as the command line.

``with_directories(base, directories, library, *, prog) -> ExecutableRegistry`` is the assembly
``fsm-llm`` and ``fsm-llm-run`` share: *base* plus the documents of *directories* and then of
``<library>/executables``, by the rules above; *base* itself when there is no directory to read
(no *directories*, and no *library* or one with no ``executables``). A symlinked ``executables``
is ``LibraryError``; nothing is created.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from fsm_llm.cli_support import report_error
from fsm_llm.core.executable_library import executables_dir
from fsm_llm.text import capped_line

from .protocol import Executable
from .registry import ExecutableRegistry


def load_directory_registry(
    directory: Path | Sequence[Path],
    builtins: Iterable[Executable],
    *,
    prog: str,
    lazy: Sequence[Path] = (),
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
        for reason in reasons:
            report_error(prog, f"warning: {label}: {capped_line(reason, 300)}")
    for collision in report.collisions:
        report_error(prog, f"warning: {capped_line(collision, 300)}")
    return registry


def with_directories(
    base: ExecutableRegistry,
    directories: Sequence[Path],
    library: Path | None,
    *,
    prog: str,
) -> ExecutableRegistry:
    """*base* plus the documents of *directories* and of *library* (see the module docstring)."""
    folders = list(directories)
    saved = executables_dir(library) if library is not None else None
    if saved is not None:
        folders.append(saved)
    if not folders:
        return base
    return load_directory_registry(folders, base.list(), prog=prog)
