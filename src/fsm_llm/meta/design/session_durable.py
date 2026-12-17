"""Durable design sessions: ``DurableMixin``.

A design session lives in memory. With a library attached it can be KEPT: the versions, the cursor
(so undo and redo survive a restart), the request lines, the kind and the library entries it owns
are written to ``<library>/design/<name>.json`` (``store`` is the format, ``core.design_library``
the confined atomic file work) and reopened with ``resume``. The file is separate from the
artifact: ``save`` still writes the FSM or executable, and a design file never replaces it.

Interface contract
------------------
``save_session(name=None, *, overwrite=False) -> DesignReply``
  keeps the session under ``name`` (default: the name already kept, else the loaded name, else the
  last name ``save`` used) and from then on writes the file again, inside the reply of the change,
  after every change of the history or of the names the session owns. NOTHING is written before
  this command: a session that was never kept leaves the library as it found it. The file is
  created exclusively; an existing name is replaced only when this session created or resumed it,
  or with ``overwrite``. Any other existing name, no draft, no library, no name and a name the
  library refuses are ``refused``.
``session_name`` (property)
  the name the session is kept under, ``None`` when it is not kept.
``resume(name)`` and ``open_design(saved) -> DesignReply``
  ``resume`` reads ``store.find_design`` and opens it; the split lets the monitor look first, so a
  refusal can be an HTTP status. The file's versions replace the whole history, the cursor goes
  back to where it was, the kind and the loaded and last saved names come back and the session is
  kept under that name again. A design file is data from disk: the documents are judged AGAIN by
  the checker (no verdict is stored or read), lines and texts are cleaned by the decode, and a file
  the checker cannot read is ``refused`` with the history untouched. A library entry the session
  owned is owned again only when it still has the recorded digest; a changed one is named in the
  reply and a later save of that name is refused. The loaded and last saved names come back only
  when the library has no such entry or an owned row backs them. A version's stored spec comes back
  only when it compiles to its stored document. No model call.
``saved_sessions() -> list[dict]``
  ``store.list_saved_sessions`` of the library; ``[]`` with none.

A failure to write the file after a change is ONE plain line added to that change's reply (again
only when its words changed), never an error: the change stands and the next change tries again.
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
from .session_library import LibraryMixin
from .session_surface import NO_DRAFT, _SessionSurface, count
from .store import (
    SavedDesign,
    encode_design,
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
        bound = self._binding
        wanted = name or self._design_name or bound.loaded_name or bound.last_saved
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
            self._binding.loaded_name,
            self._binding.last_saved,
            self._binding.owned_rows(),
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
            loaded_name=self._binding.loaded_name,
            last_saved=self._binding.last_saved,
            owned=self._binding.owned_rows(),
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
        changed, unvouched = self._binding.restore(self._library_dir, saved)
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
        # The stored spec is kept ONLY when it compiles back to the stored artifact: the next edit
        # starts from the spec, while /show, /check and the page show the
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
    its code and the OS reason, so a path or a temp name never reaches a reply or the page.
    """
    return plain(str(error), _REASON_CHARS)


def _a(kind: str) -> str:
    return f"an {kind}" if kind in ("fsm", "agent") else f"a {kind}"
