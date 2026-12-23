"""The one construction of the monitor's executable registry.

``fsm-llm-monitor`` (``__main__``) and an ``InstanceManager`` with a library and no
attached registry both call ``build_executable_registry``, so the registry that serves the
agent rows and the library routes is built one way.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from fsm_llm.core.executable_library import executables_path
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.directory import load_directory_registry
from fsm_llm.meta.builders.executables import default_registry


def build_executable_registry(
    executables: Sequence[Path] = (),
    library: Path | None = None,
    *,
    prog: str = "fsm-llm-monitor",
) -> ExecutableRegistry:
    """The built-ins, then the ``executables`` directories, then ``<library>/executables``.

    A missing directory is ``FileNotFoundError``. The library's directory is read lazily,
    so a first save may still create it; a symlinked one is ``LibraryError``. Warnings of
    unreadable files go to stderr through ``prog``.
    """
    if not executables and library is None:
        return default_registry()
    return load_directory_registry(
        list(executables),
        default_registry().list(),
        prog=prog,
        lazy=[executables_path(library)] if library is not None else [],
    )
