"""
The save seam of a design session: ``SavePort`` and ``LibrarySavePort`` (plan 030aea07, step 11).

A session never writes a file by itself and no model has a path: ``DesignSession.save`` hands the
current draft to one injected ``SavePort`` and nothing else in the package writes. The default port
writes into a library directory exactly as ``fsm-llm-meta --library`` does (``meta_cli._save``): an FSM
through ``save_fsm``, a workflow or agent through ``save_executable`` at origin ``model`` with the
allow-list, bases, resolver and adapter of ``checks.save_policy`` (the same construction the draft
checker uses, so a draft the session calls valid is one the save accepts) and the built-in ids reserved.

Interface contract
------------------
``SaveResult(path, name, kind, warnings=())``
  frozen. ``path`` is the file written, ``name`` the library name (the file stem), ``kind`` the kind
  saved (``fsm``, ``workflow`` or ``agent``) and ``warnings`` the non-fatal findings of the library's
  own check, one text each.
``SavePort``
  ``save(kind, name, document, *, overwrite) -> SaveResult``. ``overwrite`` False creates the file
  exclusively (an existing name is a ``LibraryError`` with code ``exists``, atomically); True replaces
  it. Raises ``fsm_llm.core.fsm_library.LibraryError`` when the library refuses (a bad name, a
  built-in id, an existing name, a document the library will not store, an I/O failure); nothing is
  written then.
``LibrarySavePort(library_dir, *, registry=None, only=(), adapter=None, reserved=None, roles=None)``
  the port over ``<library_dir>/fsms`` and ``<library_dir>/executables``. ``registry`` is the one
  the build used (``None``: the built-ins), ``only`` the ``--allow-executable`` list of a workflow,
  ``adapter`` the structure check of ``check_executable`` (``None``: what a save passes), ``reserved``
  the built-in ids a file may not take (``None``: those of the default registry). ``roles`` is the
  operator's names-only ``RoleFacts``: an FSM is saved with ``save_fsm(catalog=roles)``, so a role
  that names a connection, tool or approval the facts lack is a ``LibraryError`` (``invalid``) and
  nothing is written; ``None`` judges nothing about the host (plan 32019baf step 31).
``library_folder(kind) -> str``
  ``fsms`` for an FSM, ``executables`` for a workflow or an agent: the folder a name lives in, so
  ``fsms/pizza`` and ``executables/pizza`` are two different files.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from fsm_llm.agents.meta_builders.executables import default_registry
from fsm_llm.core.executable_library import save_executable
from fsm_llm.core.fsm_library import save_fsm
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.engine.executables import ExecutableRegistry

from .checks import KINDS, save_policy

__all__ = ["LibrarySavePort", "SavePort", "SaveResult", "library_folder"]


@dataclass(frozen=True)
class SaveResult:
    """What a save wrote; see the module contract."""

    path: Path
    name: str
    kind: str
    warnings: tuple[str, ...] = ()


class SavePort(Protocol):
    """The seam a design session saves a draft through; see the module contract."""

    def save(
        self, kind: str, name: str, document: Any, *, overwrite: bool
    ) -> SaveResult: ...


def library_folder(kind: str) -> str:
    """The library folder ``kind`` is stored in; ``ValueError`` for an unknown kind."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    return "fsms" if kind == "fsm" else "executables"


class LibrarySavePort:
    """Save into a library directory the way ``fsm-llm-meta --library`` does."""

    def __init__(
        self,
        library_dir: str | os.PathLike[str],
        *,
        registry: ExecutableRegistry | None = None,
        only: Iterable[str] = (),
        adapter: Callable[[Any], Iterable[str]] | None = None,
        reserved: Iterable[str] | None = None,
        roles: RoleFacts | None = None,
    ) -> None:
        self._roles = roles
        self._root = library_dir
        self._registry = registry
        self._only = tuple(only)
        self._adapter = adapter
        self._reserved = None if reserved is None else tuple(reserved)

    def save(
        self, kind: str, name: str, document: Any, *, overwrite: bool
    ) -> SaveResult:
        """Write ``document`` as ``name``; see the module contract."""
        library_folder(kind)
        if kind == "fsm":
            saved = save_fsm(
                self._root, name, document, overwrite=overwrite, catalog=self._roles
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
                **save_policy(kind, self._registry, self._only, self._adapter),
            )
        return SaveResult(saved.path, saved.name, kind, tuple(saved.warnings))
