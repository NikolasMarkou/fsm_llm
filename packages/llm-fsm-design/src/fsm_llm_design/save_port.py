"""The save seam of a design session: ``SavePort`` and ``LibrarySavePort``.

A session never writes an artifact by itself and no model has a path: ``DesignSession.save`` hands
the current draft to one injected ``SavePort``. The default port writes into a library directory as
``fsm-llm-meta --library`` does: an FSM through ``save_fsm``, a workflow or agent through
``save_executable`` at origin ``model`` with the allow-list and bases of
``checks.save_policy`` (the construction the draft checker uses, so a draft the session calls valid
is one the save accepts) and the built-in ids reserved.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from fsm_llm.core.executable_library import save_executable
from fsm_llm.core.fsm_library import save_fsm
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.engine.executables import ExecutableRegistry, default_registry
from fsm_llm.meta.builders.executables import save_policy

from .checks import KINDS

__all__ = ["LibrarySavePort", "SavePort", "SaveResult", "library_folder"]


@dataclass(frozen=True)
class SaveResult:
    """What a save wrote: the file, the library name (the file stem), the kind saved and the
    non-fatal findings of the library's own check, one text each."""

    path: Path
    name: str
    kind: str
    warnings: tuple[str, ...] = ()


class SavePort(Protocol):
    """The seam a design session saves a draft through.

    ``overwrite`` False creates the file exclusively (an existing name is a ``LibraryError``
    with code ``exists``); True replaces it. ``save`` raises ``LibraryError`` when the library
    refuses, and nothing is written then.
    """

    def save(
        self, kind: str, name: str, document: Any, *, overwrite: bool
    ) -> SaveResult: ...


def library_folder(kind: str) -> str:
    """The library folder ``kind`` is stored in; ``ValueError`` for an unknown kind."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    return "fsms" if kind == "fsm" else "executables"


class LibrarySavePort:
    """Save into a library directory the way ``fsm-llm-meta --library`` does.

    ``registry`` and ``only`` are those of ``save_policy``; ``reserved`` are the ids a file
    may not take (``None``: those of the default registry); ``inputs`` are the host keys of an
    FSM. With ``roles`` an FSM is saved
    with ``save_fsm(catalog=roles)``, so a role naming a connection, tool or approval the
    facts lack is a ``LibraryError`` and nothing is written.
    """

    def __init__(
        self,
        library_dir: str | os.PathLike[str],
        *,
        registry: ExecutableRegistry | None = None,
        only: Iterable[str] = (),
        reserved: Iterable[str] | None = None,
        roles: RoleFacts | None = None,
        inputs: Iterable[str] = (),
    ) -> None:
        self._inputs = tuple(inputs)
        self._roles = roles
        self._root = library_dir
        self._registry = registry
        self._only = tuple(only)
        self._reserved = None if reserved is None else tuple(reserved)

    def save(
        self, kind: str, name: str, document: Any, *, overwrite: bool
    ) -> SaveResult:
        """Write ``document`` as ``name``; ``LibraryError`` when the library refuses."""
        library_folder(kind)
        if kind == "fsm":
            saved = save_fsm(
                self._root,
                name,
                document,
                overwrite=overwrite,
                inputs=self._inputs,
                catalog=self._roles,
            )
        else:
            reserved = (
                self._reserved
                if self._reserved is not None
                else tuple(e.id for e in default_registry().list())
            )
            saved = save_executable(
                self._root,
                name,
                document,
                reserved=reserved,
                overwrite=overwrite,
                **save_policy(kind, self._registry, self._only),
            )
        return SaveResult(saved.path, saved.name, kind, tuple(saved.warnings))
