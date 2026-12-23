"""A directory of executable documents loaded beside built-ins (``--executables DIR``).

A file here loads as OPERATOR origin, never as a model document: nothing in it passes
the V7 allow-list, so the directory is as trusted as the command line.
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
    """The registry of *builtins* plus the documents of *directory*.

    *directory* is one existing directory or several (``FileNotFoundError`` otherwise;
    the first wins an id they share). *lazy* directories may not exist yet and
    contribute once they do, at a ``reload()``. *builtins* are registered FIRST, so a
    file never replaces one. Each bad file and each collision is ONE stderr line and the
    load goes on.
    """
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
    """*base* plus the documents of *directories* and then of ``<library>/executables``.

    *base* itself when there is no directory to read. A symlinked ``executables`` is
    ``LibraryError``; nothing is created.
    """
    folders = list(directories)
    saved = executables_dir(library) if library is not None else None
    if saved is not None:
        folders.append(saved)
    if not folders:
        return base
    return load_directory_registry(folders, base.list(), prog=prog)
