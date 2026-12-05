"""
``save`` of a design session (plan 030aea07, step 11): ``SaveMixin``.

The ONE place a design session writes a file, on a user command and through an injected ``SavePort``
(``save_port.py``): the model has no tool and no path, nothing else in the package writes, and a
session that never calls ``save`` leaves the library as it found it.

Interface contract
------------------
``save(name=None, *, allow_invalid=False, overwrite=False) -> DesignReply``
  Saves the current draft. ``name`` defaults to the name this session saved since the draft was
  last loaded, else the name it loaded (a ``load`` forgets the earlier saved name: a bare ``save``
  after ``load("beta")`` writes ``beta``, and an earlier name is saved again only when it is
  given); with neither the reply is ``refused`` and asks for one. The port is ``save_port`` when
  given, else a ``LibrarySavePort`` over ``library_dir`` (with the session's registry,
  ``--allow-executable`` list and adapter), else the reply says there is no library.

  The OVERWRITE RULE (D-010 of plan 030aea07): an existing file is replaced only when this session
  loaded that name or created it by an earlier save, or the name was given as ``overwrite_names`` (the
  ``--overwrite`` of the command line); the file is told apart by folder and name, so ``fsms/x`` and
  ``executables/x`` are two files. Any other existing name is refused (the create is exclusive: the
  refusal is the library's, atomic) and the reply tells the user to pick another name; ``overwrite=True``
  (the ``--overwrite`` of the command line, given per call because the name is only known at the command)
  replaces any existing file of that folder and name. A save of a
  draft the library refuses (a bad name, a built-in id, a document that does not load, an I/O error)
  is ``refused`` with the library's words, defanged; nothing is written then. With
  ``allow_invalid`` a draft with check errors is saved only when the library accepts it (the library
  refuses only what does not load), and the reply says it still has errors. Success is ``command`` with the path (as a posix path) and the
  library's warnings; it makes the name the session's own and the default of the next save.

  The ERRORS RULE (D-020 of plan 030aea07, D-010 stands): a draft whose check has errors
  (``DraftCheck.is_valid`` false) is NOT saved unless ``allow_invalid=True`` (the CLI ``/save!``, the
  monitor "save anyway"): the reply is ``refused``, names the error count, says to fix it first or save
  it anyway, and nothing is written and nothing in the session changes. A broken draft must not
  replace a good saved entry by accident. Warnings never block. With ``allow_invalid=True`` the draft
  goes to the port as above and the reply says ``The draft still has N errors``.

  No model call. The session never saves by itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fsm_llm.core.fsm_library import LibraryError, safe_name

from .checks import plain
from .reply import DesignReply, ReplyKind
from .save_port import LibrarySavePort, SavePort, library_folder
from .session_surface import NO_DRAFT, _SessionSurface, count
from .store import entry_digest

__all__ = ["SaveMixin"]

_WARNINGS_SHOWN = 3
_MESSAGE_CHARS = 300


class SaveMixin(_SessionSurface):
    """``save`` of ``DesignSession``."""

    def save(
        self,
        name: str | None = None,
        *,
        allow_invalid: bool = False,
        overwrite: bool = False,
    ) -> DesignReply:
        """Save the current draft under ``name``; see the module contract."""
        current = self._history.current
        if current is None:
            return self._reply(NO_DRAFT, ReplyKind.REFUSED)
        checked = self._check_of(current)
        if not allow_invalid and not checked.is_valid:
            return self._reply(
                f"The draft has {count(len(checked.errors), 'error')} and is not saved: "
                "fix it first (try /fix all) or save it anyway with /save!.",
                ReplyKind.REFUSED,
                reason="invalid",
            )
        wanted = name if name is not None else self._last_saved or self._loaded_name
        if not wanted:
            return self._reply(
                "Say a name to save under: /save NAME.", ReplyKind.REFUSED
            )
        port = self._save_port()
        if port is None:
            return self._reply(
                "There is no library to save into: start the session with a library.",
                ReplyKind.REFUSED,
            )
        try:
            stem = safe_name(wanted)
        except LibraryError as e:
            return self._reply(
                f"Cannot save as {plain(wanted, 64)!r}: {plain(str(e), _MESSAGE_CHARS)}",
                ReplyKind.REFUSED,
            )
        key = (library_folder(current.kind), stem)
        replace = overwrite or key in self._owned or stem in self._overwrite_names
        if not overwrite and stem not in self._overwrite_names:
            changed = self._changed_since(key)
            if changed:
                return self._reply(changed, ReplyKind.REFUSED, reason="changed")
        try:
            saved = port.save(current.kind, stem, current.artifact, overwrite=replace)
        except LibraryError as e:
            return self._reply(
                self._refusal(stem, e),
                ReplyKind.REFUSED,
                reason="exists" if e.code == "exists" else "",
            )
        except (
            Exception
        ) as e:  # a port that fails in an unforeseen way never breaks the chat
            return self._reply(
                f"The save of {stem!r} failed ({type(e).__name__}); nothing was written.",
                ReplyKind.REFUSED,
            )
        self._owned.add(key)
        self._own_entry(key[0], saved.name)
        self._last_saved = saved.name
        return self._reply(self._told(saved, current.kind), ReplyKind.COMMAND)

    def _changed_since(self, key: tuple[str, str]) -> str:
        """The refusal text when the library file ``key`` is one this session owns but it no longer
        has the digest the session recorded (somebody else changed it), else ``""``."""
        # DECISION plan-2026-11-30T235344-030aea07/D-040
        # Ownership is not by name alone: the digest recorded at ``load`` and after each ``save`` is
        # compared at the NEXT save too, in a live session as at a resume (D-035), so a library entry
        # somebody else changed meanwhile is never replaced unseen. ``overwrite`` and
        # ``overwrite_names`` (the operator's own flags) still replace. Do NOT drop the check
        # "because the session owns the name", and do NOT compare modified times.
        recorded = self._owned_digest.get(key)
        root = self._library_dir
        if key not in self._owned or recorded is None or root is None:
            return ""
        now = entry_digest(root, key[0], key[1])
        if now is None or now == recorded:
            return ""
        shown = plain(key[1], 64)
        return (
            f"The library entry {shown!r} was changed after this session loaded or saved it, "
            "so it is not replaced. Pick another name (/save OTHER-NAME), or /load it again to "
            "see the change."
        )

    def _save_port(self) -> SavePort | None:
        if self.save_port is not None:
            return self.save_port
        if self._library_dir is None:
            return None
        self.save_port = LibrarySavePort(
            self._library_dir,
            registry=self._registry,
            only=self._only,
            adapter=self._adapter,
            roles=self._roles,
        )
        return self.save_port

    @staticmethod
    def _refusal(stem: str, error: LibraryError) -> str:
        said = plain(str(error), _MESSAGE_CHARS)
        if error.code == "exists":
            return (
                f"{stem!r} already exists in the library and this session did not load or "
                f"create it, so it is not replaced. Pick another name: /save OTHER-NAME."
            )
        return f"The library did not save {stem!r} ({error.code}): {said}"

    def _told(self, saved: Any, kind: str) -> str:
        where = Path(saved.path).as_posix()
        lines = [f"Saved the {kind} as {saved.name!r} ({where})."]
        warnings = [plain(w, _MESSAGE_CHARS) for w in saved.warnings]
        if warnings:
            lines.append(f"The library noted {count(len(warnings), 'warning')}:")
            lines += [f"- {w}" for w in warnings[:_WARNINGS_SHOWN]]
            if len(warnings) > _WARNINGS_SHOWN:
                lines.append(f"and {len(warnings) - _WARNINGS_SHOWN} more")
        current = self._history.current
        if current is not None and not self._check_of(current).is_valid:
            errors = len(self._check_of(current).errors)
            lines.append(
                f"The draft still has {count(errors, 'error')} (/check lists them)."
            )
        return "\n".join(lines)
