"""
Durable design sessions (plan 030aea07, step 22): ``DurableMixin``.

A design session lives in memory. With a library attached it can be KEPT: the versions, the cursor
(so undo and redo survive a restart), the request lines, the kind and the library entries it owns are
written to ``<library>/design/<name>.json`` (``store`` is the format, ``core.design_library`` the
confined atomic file work) and reopened later with ``resume``. The file is separate from the artifact:
``save`` still writes the FSM or executable to the library, and a design file never replaces it.

Interface contract
------------------
``save_session(name=None, *, overwrite=False) -> DesignReply``
  Keeps this session under ``name`` (default: the name already kept, else the loaded name, else the
  last name ``save`` used) and, from then on, writes the file again after every change of the history
  or of the names this session owns (an accepted version, an undo, a redo, a goto, a load, a save)
  inside the reply of that change. NOTHING is written before this command (D-034): a session that was
  never kept leaves the library as it found it. The file is created exclusively; an existing name is
  replaced only when this session created or resumed it, or with ``overwrite`` (the ``--overwrite`` of
  the command line); any other existing name is a plain ``refused`` reply. ``refused`` too for no
  draft, no library, no name and a name the library refuses.
``session_name`` (property)
  the name the session is kept under, ``None`` when it is not kept; also ``design.session_name``.
``resume(name) -> DesignReply`` and ``open_design(saved) -> DesignReply``
  ``resume`` reads ``store.find_design`` and opens it; the split is for the monitor, which looks first so
  a refusal can be an HTTP status. The file's versions replace the whole history (an earlier draft is
  dropped, as ``load`` drops it), the cursor goes back to where it was, the kind, the loaded name and
  the last saved name come back, and the session is kept under that name again. The documents are
  judged AGAIN by the checker (a stored verdict is never read; none is stored), request lines and texts
  were cleaned by the decode, and a file the checker cannot read at all is a ``refused`` reply with the
  history untouched. A library entry the session owned (it loaded or saved it) is owned again only when
  it still has the digest recorded; a changed one is named in the reply and a later ``/save`` of that
  name is refused as for any entry this session did not create (D-035). The loaded and last saved
  names come back only when the library has no such entry or an owned row backs it (a file written by
  hand, or one whose rows were cut, gets them dropped with a reply line). A version's stored spec
  comes back only when it compiles to its stored document (D-040). No model call.
``saved_sessions() -> list[dict]``
  ``store.list_saved_sessions`` of the library; ``[]`` with none.
A failure to write the file after a change is ONE plain line added to that change's reply (again only
when its words changed), never an error: the change stands and the next change tries again.
"""

from __future__ import annotations

import time
from typing import Any

from fsm_llm.core.design_library import save_design
from fsm_llm.core.fsm_library import LibraryError, safe_name

from .checks import DraftCheck, plain
from .decompile import spec_matches
from .history import DraftVersion
from .reply import DesignReply, ReplyKind
from .save_port import library_folder
from .session_library import LibraryMixin
from .session_surface import NO_DRAFT, _SessionSurface, count
from .store import (
    SavedDesign,
    digest_of,
    encode_design,
    entry_digest,
    find_design,
    list_saved_sessions,
)

__all__ = ["DurableMixin"]

_REASON_CHARS = 300
_CHANGED_SHOWN = 3


class DurableMixin(_SessionSurface):
    """``save_session``, ``resume`` and the automatic write of ``DesignSession``."""

    @property
    def session_name(self) -> str | None:
        """The name the session is kept under, ``None`` when it is not kept."""
        return self._design_name

    # ------------------------------------------------------------------ keep

    def save_session(
        self, name: str | None = None, *, overwrite: bool = False
    ) -> DesignReply:
        """Keep the session under ``name``; see the module contract."""
        # DECISION plan-2026-11-30T235344-030aea07/D-034
        # NOTHING is written to the design folder until the user gives this command: a session
        # that never asked leaves the library as it found it (criterion 7 of the plan, the rule of
        # ``save``), and the name is chosen by a person, so no automatic name can replace the saved
        # session of an earlier chat on the same artifact. After it, every change is written
        # inside its own reply. Do NOT write the file from ``start``, ``load`` or the first
        # version "because a library is attached", do NOT derive a name from the loaded artifact
        # and write under it unasked, and do NOT replace a file this session did not create or
        # resume without ``overwrite``.
        if self._history.current is None:
            return self._reply(NO_DRAFT, ReplyKind.REFUSED)
        if self._library_dir is None:
            return self._reply(
                "There is no library to keep a design session in: start the session "
                "with a library.",
                ReplyKind.REFUSED,
            )
        wanted = name or self._design_name or self._loaded_name or self._last_saved
        if not wanted:
            return self._reply(
                "Say a name to keep this session under: /save-session NAME.",
                ReplyKind.REFUSED,
            )
        try:
            stem = safe_name(wanted)
        except LibraryError as e:
            return self._reply(
                f"Cannot keep the session as {plain(wanted, 64)!r}: "
                f"{plain(str(e), _REASON_CHARS)}",
                ReplyKind.REFUSED,
            )
        try:
            self._write_design(stem, replace=overwrite or stem in self._design_owned)
        except LibraryError as e:
            return self._reply(self._not_kept(stem, e), ReplyKind.REFUSED)
        except Exception as e:  # a file that cannot be written never breaks the chat
            return self._reply(
                f"The session {stem!r} was not kept ({type(e).__name__}); nothing was written.",
                ReplyKind.REFUSED,
            )
        self._design_name = stem
        self._design_owned.add(stem)
        versions = len(self._history)
        return self._reply(
            f"Kept the design session as {stem!r} ({count(versions, 'version')}). Every change "
            "is written to it from now on; /resume or --resume reopens it. "
            "/save still writes the artifact to the library: the session file is separate.",
            ReplyKind.COMMAND,
        )

    @staticmethod
    def _not_kept(stem: str, error: LibraryError) -> str:
        if error.code == "exists":
            return (
                f"A saved design session named {stem!r} already exists and this session did not "
                f"create or resume it, so it is not replaced. Reopen it with /resume {stem}, "
                "or pick another name: /save-session OTHER-NAME."
            )
        return f"The session {stem!r} was not kept ({error.code}): {_said(error)}"

    def _design_key(self) -> tuple[Any, ...]:
        """What the file holds: it must be written again when this changes."""
        return (
            self._history.revision,
            self._loaded_name,
            self._last_saved,
            tuple(sorted(self._owned_digest.items())),
        )

    def _write_design(self, stem: str, *, replace: bool) -> None:
        """Write the file now (``LibraryError`` when the library refuses)."""
        current = self._history.current
        assert current is not None and self._library_dir is not None
        key = self._design_key()
        document = encode_design(
            kind=current.kind,
            versions=self._history.versions,
            current=current.number,
            loaded_name=self._loaded_name,
            last_saved=self._last_saved,
            owned=[
                (folder, name, digest)
                for (folder, name), digest in sorted(self._owned_digest.items())
            ],
            saved_at=time.time(),
        )
        save_design(self._library_dir, stem, document, overwrite=replace)
        self._design_written = key

    def _keep(self, text: str) -> str:
        """``text`` of a reply, after the file was written again when the session moved; a failure
        is one line added to it (and not repeated while its words are the same)."""
        stem = self._design_name
        if (
            stem is None
            or self._library_dir is None
            or self._history.current is None
            or self._design_key() == self._design_written
        ):
            return text
        try:
            self._write_design(stem, replace=True)
        except Exception as e:
            why = _said(e) if isinstance(e, LibraryError) else type(e).__name__
            note = f"The session {stem!r} could not be written ({why}); the next change tries again."
            if note == self._design_notice:
                return text
            self._design_notice = note
            return f"{text}\n{note}"
        self._design_notice = ""
        return text

    def _own_entry(self, folder: str, name: str, document: Any = None) -> None:
        """Record that this session owns a library file and the digest it has now (of ``document``
        when the caller has it, else read back)."""
        root = self._library_dir
        digest = (
            digest_of(document)
            if document is not None
            else (entry_digest(root, folder, name) if root is not None else None)
        )
        if digest is not None:
            self._owned_digest[(folder, name)] = digest
        else:
            self._owned_digest.pop((folder, name), None)

    # ------------------------------------------------------------------ resume

    def resume(self, name: str) -> DesignReply:
        """Reopen the session kept as ``name``; see the module contract."""
        root = self._library_dir
        if root is None:
            return self._reply(
                "There is no library to resume from: start the session with a library.",
                ReplyKind.REFUSED,
            )
        try:
            saved = find_design(root, name, cap=self._history.cap)
        except LibraryError as e:
            return self._refused_resume(name, e)
        return self.open_design(saved)

    def _refused_resume(self, name: object, error: LibraryError) -> DesignReply:
        return self._reply(
            f"Cannot resume {plain(str(name), 64)!r} ({error.code}): {_said(error)}",
            ReplyKind.REFUSED,
        )

    def open_design(self, saved: SavedDesign) -> DesignReply:
        """Open a ``SavedDesign`` ``find_design`` found; see the module contract."""
        # DECISION plan-2026-11-30T235344-030aea07/D-036
        # A design file is data from disk: every version is judged AGAIN here and the stored file
        # carries no verdict; the request lines and texts were cleaned by ``store.decode_design`` and
        # the requirements are cut again by ``_carry_lines``, because ``<requirement>`` sits outside
        # the data fences of a later prompt. The history is replaced only after EVERY version was
        # rebuilt and judged. Do NOT trust ``is_valid`` or a warning count from the file, do NOT
        # hand a stored line to a prompt as it was read, and do NOT restore the file's ownership of
        # a library entry that changed since (``/save`` would replace someone else's change).
        try:
            versions = [self._version_of(saved, row) for row in saved.versions]
        except Exception as e:  # a document the checker cannot read: nothing changes
            return self._reply(
                f"Cannot resume {plain(saved.name, 64)!r}: a version could not be read "
                f"({type(e).__name__}).",
                ReplyKind.REFUSED,
            )
        earlier = self._history.current is not None
        self._history.restore([v for v, _ in versions], saved.current)
        for version, check in versions:
            self._remember_check(version, check)
        self._run = None
        self._ideas = None
        self._loaded_name = saved.loaded_name
        self._last_saved = saved.last_saved
        changed = self._own_again(saved)
        # a name whose library entry changed is no longer the name of THIS draft: /save asks for
        # one (an entry is told apart by folder and name: ``fsms/x`` and ``executables/x`` differ)
        folder = library_folder(saved.kind)
        if (folder, self._loaded_name) in changed:
            self._loaded_name = None
        if (folder, self._last_saved) in changed:
            self._last_saved = None
        unvouched = self._drop_unvouched(saved.kind)
        self._design_name = saved.name
        self._design_owned.add(saved.name)
        self._design_written = self._design_key()
        self._design_notice = ""
        return self._reply(
            self._opened_text(saved, earlier, changed, unvouched), ReplyKind.COMMAND
        )

    def _version_of(
        self, saved: SavedDesign, row: Any
    ) -> tuple[DraftVersion, DraftCheck]:
        # DECISION plan-2026-11-30T235344-030aea07/D-040
        # The stored spec is kept ONLY when it compiles back to the stored artifact: the next edit,
        # /ask and /suggest more start from the spec, while /show, /check and the page show the
        # artifact, so a file whose spec differs would edit a draft nobody was shown (and a
        # read-only document would look editable). A pair that does not match loses the spec and
        # the edit decompiles the artifact. Do NOT trust a stored spec because the artifact was
        # judged, and do NOT keep it "when it is close": the one rule is the round trip.
        check = self._judge(saved.kind, row.artifact)
        spec = row.spec
        if spec is not None and not spec_matches(
            saved.kind, spec, row.artifact, registry=self._registry, roles=self._roles
        ):
            spec = None
        version = DraftVersion(
            number=row.number,
            kind=saved.kind,
            artifact=row.artifact,
            spec=spec,
            requirements=self._carry_lines(row.requirements),
            change=row.change,
            source=row.source,
            warnings=[plain(f.message) for f in check.warnings],
            is_valid=check.is_valid,
            created=row.created,
        )
        return version, check

    def _own_again(self, saved: SavedDesign) -> list[tuple[str, str]]:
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
        self._owned_digest = {}
        changed: list[tuple[str, str]] = []
        root = self._library_dir
        for row in saved.owned:
            now = entry_digest(root, row.folder, row.name) if root is not None else None
            if now == row.digest:
                self._owned.add((row.folder, row.name))
                self._owned_digest[(row.folder, row.name)] = now
            elif now is not None:
                changed.append((row.folder, row.name))
        return changed

    def _drop_unvouched(self, kind: str) -> list[str]:
        """Drop ``loaded_name`` and ``last_saved`` when the library has that entry and no owned row
        of the file backs it (the rows are cut at 8, or the file was written by hand): the entry
        was never shown to be the one this session loaded or saved, so ``/save`` must not default
        to replacing it and the page must not prefill an overwrite for it. A name with no file is
        kept (a save creates it). Returns the names dropped."""
        root, folder = self._library_dir, library_folder(kind)
        dropped: list[str] = []
        for attr in ("_loaded_name", "_last_saved"):
            name: str | None = getattr(self, attr)
            if (
                name is None
                or root is None
                or (folder, name) in self._owned
                or entry_digest(root, folder, name) is None
            ):
                continue
            setattr(self, attr, None)
            if name not in dropped:
                dropped.append(name)
        return dropped

    def _opened_text(
        self,
        saved: SavedDesign,
        earlier: bool,
        changed: list[tuple[str, str]],
        unvouched: list[str],
    ) -> str:
        current = self._history.current
        assert current is not None
        last = self._history.versions[-1].number
        lines = [
            f"Resumed the design session {saved.name!r}: {_a(saved.kind)} with "
            f"{count(len(saved.versions), 'version')}, at version {current.number}."
        ]
        if last != current.number:
            lines.append("/redo goes forward to the newer versions.")
        if earlier:
            lines.append("The earlier draft and its versions were dropped.")
        lines.append(LibraryMixin._verdict(self._check_of(current)))
        for name in list(dict.fromkeys(name for _, name in changed))[:_CHANGED_SHOWN]:
            lines.append(
                f"The library entry {plain(name, 64)!r} changed since this session was kept, so "
                f"it is no longer this draft's name and /save {plain(name, 64)} will not replace "
                "it: pick another name."
            )
        for name in unvouched[:_CHANGED_SHOWN]:
            lines.append(
                f"The library entry {plain(name, 64)!r} exists, but this session file does not "
                "record it as one this session loaded or saved, so it is no longer this draft's "
                f"name and /save {plain(name, 64)} will not replace it: pick another name."
            )
        editable, why = self._editable_of(current)
        if editable:
            lines.append("Say what to change, or /show, /check, /try, /save.")
        else:
            lines.append(
                f"It is read-only here: {why}\n"
                "/show, /check, /diff, /try and /save (under a new name) still work."
            )
        return "\n".join(lines)

    def saved_sessions(self) -> list[dict[str, Any]]:
        """The design sessions kept in the library; ``[]`` with no library."""
        root = self._library_dir
        return list_saved_sessions(root) if root is not None else []


def _said(error: LibraryError) -> str:
    """What a library error says to a person: its words, defanged and cut. An I/O failure says only
    its code and the OS reason (the library builds that text without the path, and a path or a temp
    name never reaches a reply or the page: D-041)."""
    return plain(str(error), _REASON_CHARS)


def _a(kind: str) -> str:
    return f"an {kind}" if kind in ("fsm", "agent") else f"a {kind}"
