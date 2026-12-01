"""The one construction of the monitor's executable registry (plan bae35b90 step 8, D-008).

``build_executable_registry`` is what ``fsm-llm-monitor`` (``__main__``) and an ``InstanceManager`` with a
library and no attached registry both call, so the registry that serves the agent rows, the library routes
and the library workflow launch is built one way.

Interface contract: ``build_executable_registry(executables=(), library=None, *, prog="fsm-llm-monitor")``
takes the ``--executables`` directories (existing ones: a missing one is ``FileNotFoundError``) and the
library root (its ``executables`` directory is read lazily, a first save may still create it; a symlinked
one is ``LibraryError``) and returns an ``ExecutableRegistry`` of the built-ins, then those directories,
then the library's. With neither it is the plain default registry. Warnings of unreadable files go to
stderr through ``prog``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from fsm_llm.agents.meta_builders.executables import default_registry
from fsm_llm.core.executable_library import executables_path
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.directory import load_directory_registry


def build_executable_registry(
    executables: Sequence[Path] = (),
    library: Path | None = None,
    *,
    prog: str = "fsm-llm-monitor",
) -> ExecutableRegistry:
    """The built-ins plus ``executables`` plus ``<library>/executables`` (see the module contract)."""
    if not executables and library is None:
        return default_registry()
    return load_directory_registry(
        list(executables),
        default_registry().list(),
        prog=prog,
        lazy=[executables_path(library)] if library is not None else [],
    )
