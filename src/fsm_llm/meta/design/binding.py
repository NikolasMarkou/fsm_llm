"""What a design session is bound to in its library: ``LibraryBinding``.

The one owner of the name the draft was loaded from, the name it was last saved under, the library
files the session may replace and the digest each had when the session loaded or saved it. The
session mixins read and move these only through the methods here, so every reset and restore is
one call.

Interface contract
------------------
``LibraryBinding(overwrite_names=())``
  ``overwrite_names`` are library names the operator lets a save replace. A file is told apart by
  folder and name (``library_folder(kind)``), so ``fsms/x`` and ``executables/x`` are two files. The
  library ``root`` is an argument of the calls that read it, ``None`` when there is none. No method
  writes a file or raises for a library entry that cannot be read.
``loaded_name``, ``last_saved``
  the two names, ``None`` when there is none; read-only.
``owned_rows()``
  ``(folder, name, digest)`` of every recorded digest, sorted: what a design file stores.
``opened(kind, name, document)``
  ``document`` was loaded from ``name``: it becomes the loaded name, the earlier saved name is
  forgotten and the file is owned at the digest of ``document``.
``saved(root, kind, name, saved_as)``
  a save asked for under ``name`` landed as ``saved_as``: the file is owned at the digest it has
  now and ``saved_as`` becomes the last saved name.
``may_replace(kind, name)``
  true when the session owns the file or the operator named it.
``changed_since(root, kind, name)``
  true when the session owns the file, the operator did not name it and it no longer has the
  recorded digest.
``restore(root, saved) -> (changed, unvouched)``
  replaces the whole binding with that of a ``SavedDesign``. ``changed`` are the ``(folder, name)``
  of recorded files that are not as recorded any more, ``unvouched`` the loaded or last saved names
  that were dropped because the library has the entry and no owned row backs them.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .save_port import library_folder
from .store import SavedDesign, digest_of, entry_digest

__all__ = ["LibraryBinding"]

_Key = tuple[str, str]


class LibraryBinding:
    """The names and library files a design session owns; see the module contract."""

    def __init__(self, overwrite_names: Iterable[str] = ()) -> None:
        self._overwrite_names = frozenset(overwrite_names)
        self._loaded_name: str | None = None
        self._last_saved: str | None = None
        # the (folder, name) files this session loaded or created: the only ones a save replaces
        self._owned: set[_Key] = set()
        # the digest each owned library file had when this session loaded or saved it
        self._digests: dict[_Key, str] = {}

    @property
    def loaded_name(self) -> str | None:
        return self._loaded_name

    @property
    def last_saved(self) -> str | None:
        return self._last_saved

    def owned_rows(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(
            (folder, name, digest)
            for (folder, name), digest in sorted(self._digests.items())
        )

    def opened(self, kind: str, name: str, document: Any) -> None:
        self._loaded_name = name
        # a new draft lineage: a bare /save goes to the name just loaded, not to the name saved
        # before (the owned rows stay, so an explicit /save of that name still works)
        self._last_saved = None
        key = (library_folder(kind), name)
        self._owned.add(key)
        self._digests[key] = digest_of(document)

    def saved(self, root: Path | None, kind: str, name: str, saved_as: str) -> None:
        folder = library_folder(kind)
        self._owned.add((folder, name))
        digest = entry_digest(root, folder, saved_as) if root is not None else None
        if digest is not None:
            self._digests[(folder, saved_as)] = digest
        else:
            self._digests.pop((folder, saved_as), None)
        self._last_saved = saved_as

    def may_replace(self, kind: str, name: str) -> bool:
        return (library_folder(kind), name) in self._owned or (
            name in self._overwrite_names
        )

    def changed_since(self, root: Path | None, kind: str, name: str) -> bool:
        # DECISION plan-2026-11-30T235344-030aea07/D-040
        # Ownership is not by name alone: the digest recorded at ``load`` and after each ``save`` is
        # compared at the NEXT save too, in a live session as at a resume (D-035), so a library entry
        # somebody else changed meanwhile is never replaced unseen. ``overwrite`` and
        # ``overwrite_names`` (the operator's own flags) still replace. Do NOT drop the check
        # "because the session owns the name", and do NOT compare modified times.
        if name in self._overwrite_names:
            return False
        key = (library_folder(kind), name)
        recorded = self._digests.get(key)
        if key not in self._owned or recorded is None or root is None:
            return False
        now = entry_digest(root, key[0], name)
        return now is not None and now != recorded

    def restore(
        self, root: Path | None, saved: SavedDesign
    ) -> tuple[list[_Key], list[str]]:
        self._loaded_name = saved.loaded_name
        self._last_saved = saved.last_saved
        changed = self._own_again(root, saved)
        # a name whose library entry changed is no longer the name of THIS draft: /save asks for
        # one (an entry is told apart by folder and name: ``fsms/x`` and ``executables/x`` differ)
        folder = library_folder(saved.kind)
        if (folder, self._loaded_name) in changed:
            self._loaded_name = None
        if (folder, self._last_saved) in changed:
            self._last_saved = None
        unvouched: list[str] = []
        self._loaded_name = self._vouched(root, folder, self._loaded_name, unvouched)
        self._last_saved = self._vouched(root, folder, self._last_saved, unvouched)
        return changed, unvouched

    def _own_again(self, root: Path | None, saved: SavedDesign) -> list[_Key]:
        """Own the library entries the file recorded that are still as they were; the
        ``(folder, name)`` of the ones that changed (a missing one is none: a save creates it)."""
        # DECISION plan-2026-11-30T235344-030aea07/D-035
        # A library entry is owned again after a resume ONLY when it still has the digest the
        # session recorded when it loaded or saved it (so edit, keep, quit, resume and /save back
        # works), and an entry that changed meanwhile is NOT owned: ``/save`` of that name is
        # refused as for any file this session did not create, the name is dropped as the name
        # of this draft (the page prefills an overwrite for a loaded name), and the reply says so.
        # Do NOT restore ownership by name alone (it would replace somebody's change without a
        # word), do NOT refuse the resume because an entry changed (the file is the source of the
        # draft), and do NOT compare by modified time (a copy or a restore moves it).
        self._owned = set()
        self._digests = {}
        changed: list[_Key] = []
        for row in saved.owned:
            now = entry_digest(root, row.folder, row.name) if root is not None else None
            if now == row.digest:
                self._owned.add((row.folder, row.name))
                self._digests[(row.folder, row.name)] = now
            elif now is not None:
                changed.append((row.folder, row.name))
        return changed

    def _vouched(
        self, root: Path | None, folder: str, name: str | None, dropped: list[str]
    ) -> str | None:
        """``name``, or ``None`` (and ``name`` added once to ``dropped``) when the library has that
        entry and no owned row backs it (the rows are cut at 8, or the file was written by hand):
        the entry was never shown to be the one this session loaded or saved, so ``/save`` must not
        default to replacing it and the page must not prefill an overwrite for it. A name with no
        file is kept (a save creates it)."""
        if (
            name is None
            or root is None
            or (folder, name) in self._owned
            or entry_digest(root, folder, name) is None
        ):
            return name
        if name not in dropped:
            dropped.append(name)
        return None
