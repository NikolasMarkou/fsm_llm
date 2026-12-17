"""Load, list and hand-edit of a design session: ``LibraryMixin``.

``load`` opens a SAVED artifact of the library as version 1, ``library_entries`` lists what can be
opened and ``adopt_document`` takes a hand-edited document as a new version. A document from a file
is untrusted text: it reaches a model only through the fenced, defanged paths a model-written spec
takes and reaches the user only through ``plain`` and ``show_draft``; this module echoes a name only
after the library accepted it.

Interface contract
------------------
``load(name, kind=None) -> DesignReply``
  needs ``library_dir``. ``kind`` is ``fsm``, ``workflow`` or ``agent``; ``None`` looks in the FSM
  and the executables folder, and a name found in both is refused with the kinds listed. A name the
  library refuses is a ``refused`` reply with the library's words, defanged, and so is an
  executable that is neither a workflow nor a ``pattern`` (an agent preset). The document becomes
  version 1 (source ``load``, a requirement line code writes), replacing any earlier draft and its
  versions, and the session now owns that file for a later ``save``. ``editable`` and
  ``editable_reason`` come from ``decompile``: a document the builder cannot write again is
  READ-ONLY, so a change or a fix is refused with the reason and no model call, while show, diff,
  check, versions, try and save still work. No model call.
``find_saved(root, name, kind=None) -> SavedDocument`` and ``LibraryMixin.open_saved(saved)``
  the two halves of ``load``, public so the monitor can turn a refusal into an HTTP status before
  it opens anything: ``find_saved`` raises ``SavedRefusal`` (a ``LibraryError`` with the library's
  ``code``; ``str(e)`` is plain text) and reads only through the confined library readers.
``library_entries() -> list[dict]``
  ``{name, kind, valid, editable, editable_reason}`` for the picker: FSMs, workflows and agents of
  the library (other executables and unreadable files are skipped), sorted by folder then name, at
  most ``MAX_LIBRARY_ENTRIES``; ``[]`` with no library or an unreadable one. ``valid`` is the
  library's own verdict, ``editable`` the decompile round trip. No model call, never raises.
``library_rows(root, bases)``, ``read_row(root, kind, name)`` and ``editable_fields(kind, document,
*, registry, roles)``
  the one listing of a library for a picker, shared by ``library_entries`` and the monitor's
  ``GET /api/library``: which rows there are and of which kind, how a row's document is read and
  what a row says about editing it. Each caller shapes its own rows.
``adopt_document(document) -> DesignReply``
  the user's hand edit of the current draft becomes a new version (source ``adopt``) and the next
  change starts from it. It is checked, not refused for errors: a draft with errors is adopted
  flagged invalid so it can be fixed. ``refused`` for what cannot be read as a draft: not an object,
  not JSON, over ``MAX_ADOPT_CHARS``, of another kind than the draft or of no kind a session edits.
  An equal document is ``no_change``. No model call.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

from fsm_llm.core.definitions.executable import ENVELOPE_1X_REFUSAL, adapter_label
from fsm_llm.core.executable_library import list_executables, load_executable_doc
from fsm_llm.core.fsm_library import (
    MAX_FSM_BYTES,
    LibraryError,
    list_fsms,
    load_fsm,
    safe_name,
)
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.meta.constants import MetaDefaults
from fsm_llm.meta.output import format_artifact_json

from .checks import KINDS, DraftCheck, plain, save_policy
from .decompile import decompile
from .reply import DesignReply, ReplyKind
from .save_port import library_folder
from .session_surface import NO_DRAFT, _SessionSurface, canon, count

__all__ = [
    "MAX_ADOPT_CHARS",
    "MAX_LIBRARY_ENTRIES",
    "LibraryMixin",
    "SavedDocument",
    "find_saved",
]

MAX_LIBRARY_ENTRIES = 100
MAX_ADOPT_CHARS = MAX_FSM_BYTES  # what the library itself will store and read back
ADOPT_CHANGE = "Edited by hand."
_REASON_CHARS = 300
# the envelope labels a design session may edit, as the session's kind
_EXECUTABLE_KINDS = {"fsm": "workflow", "pattern": "agent"}
_NOT_FOUND = "not_found"
_OLD_WORKFLOW = (
    "that is a workflow of the removed form: convert it with "
    "fsm-llm-validate --fsm <file> --upgrade"
)


def _executable_kind(document: dict[str, Any]) -> str | None:
    """The session kind of an executable envelope, ``None`` for any other kind of document: a
    workflow is a graph body that holds a ``call`` state, an agent a ``pattern``."""
    kind = _EXECUTABLE_KINDS.get(adapter_label(document) or "")
    if kind != "workflow":
        return kind
    body = document.get("body")
    fsm = body.get("fsm") if isinstance(body, dict) else None
    states = fsm.get("states") if isinstance(fsm, dict) else None
    if not isinstance(states, dict):
        return None
    calls = any(isinstance(s, dict) and s.get("call") for s in states.values())
    return kind if calls else None


def _document_kind(document: dict[str, Any]) -> str | None:
    """The session kind of a document: an envelope by its label, else an FSM definition."""
    if adapter_label(document) is None:
        return "fsm"
    return _executable_kind(document)


def library_rows(
    root: str | Path, bases: Callable[[], Callable[[str], Any]]
) -> Iterator[tuple[str | None, dict[str, Any]]]:
    """``(kind, row)`` for the FSMs and then the executables of the library ``root``, each ``row``
    as its core store listed it.

    ``kind`` is ``fsm``, or for an executable the session kind of its envelope label (``workflow``
    or ``agent``) and ``None`` for a label a design session never edits. Lazy: the executables are
    listed, and ``bases`` is called for their ``bases=``, only when the iteration reaches them.
    Raises what the two listings and ``bases`` raise.
    """
    for row in list_fsms(root):
        yield "fsm", row
    for row in list_executables(root, bases=bases()):
        yield _EXECUTABLE_KINDS.get(row.get("kind", "")), row


def read_row(root: str | Path, kind: str, name: str) -> dict[str, Any]:
    """The saved document of a listed row, from the folder ``kind`` names; ``LibraryError`` when
    it cannot be read."""
    return load_fsm(root, name) if kind == "fsm" else load_executable_doc(root, name)


def editable_fields(
    kind: str,
    document: dict[str, Any],
    *,
    registry: ExecutableRegistry | None,
    roles: RoleFacts | None,
) -> dict[str, Any]:
    """``editable`` and ``editable_reason`` of a saved document, in that order: the decompile
    round trip with the session's ``roles`` facts, the reason defanged. No model call."""
    read = decompile(kind, document, registry=registry, roles=roles)
    return {
        "editable": read.editable,
        "editable_reason": plain(read.editable_reason, _REASON_CHARS),
    }


class SavedDocument(NamedTuple):
    """A saved artifact the library holds: its library ``name`` (the file stem), its session
    ``kind`` (``fsm``, ``workflow`` or ``agent``) and the document as stored."""

    name: str
    kind: str
    document: dict[str, Any]


class SavedRefusal(LibraryError):
    """``find_saved`` could not give a document. ``code`` is the library's (``bad_name``,
    ``not_found``, ``invalid``, ``unsafe_path``, ``io``), ``name`` the name to show and ``sentence``
    says that ``str(self)`` is already the whole plain sentence (no name or code to add)."""

    def __init__(
        self, message: str, *, code: str, name: str = "", sentence: bool = False
    ) -> None:
        super().__init__(message, code=code)
        self.name = name
        self.sentence = sentence


def find_saved(root: str | Path, name: str, kind: str | None = None) -> SavedDocument:
    """The saved FSM, workflow or agent called ``name`` in the library ``root``.

    ``kind`` is ``fsm``, ``workflow``, ``agent`` or ``None`` (look in the FSM folder and in the
    executables folder). Reads only through the confined library readers (``load_fsm`` and
    ``load_executable_doc``), never a path from the caller; no model call. Raises ``SavedRefusal``
    (a ``LibraryError``): ``bad_name``, ``not_found``, ``invalid`` (a file over the library cap or
    not a JSON object, an executable that is neither a workflow nor an agent preset, one of another
    kind than asked for, or a name that exists as two kinds: say which) or ``io``. The ``kind``
    value itself is not checked here (a caller does, as ``load`` does).
    """
    try:
        stem = safe_name(name)
    except LibraryError as e:
        raise SavedRefusal(str(e), code=e.code, name=str(name)) from e
    found: list[SavedDocument] = []
    problems: list[tuple[str, str]] = []
    if kind in (None, "fsm"):
        try:
            found.append(SavedDocument(stem, "fsm", load_fsm(root, stem)))
        except LibraryError as e:
            problems.append((e.code, str(e)))
    if kind in (None, "workflow", "agent"):
        try:
            document = load_executable_doc(root, stem)
        except LibraryError as e:
            problems.append((e.code, str(e)))
        else:
            saved_kind = _executable_kind(document)
            if saved_kind is None:
                problems.append(
                    (
                        "invalid",
                        _OLD_WORKFLOW
                        if adapter_label(document) == "workflow"
                        else "that executable is not a workflow or an agent; "
                        "a design session edits an FSM, a workflow or an agent",
                    )
                )
            elif kind not in (None, saved_kind):
                problems.append(
                    (
                        "invalid",
                        f"that executable is a {saved_kind}, not what you asked for ({kind})",
                    )
                )
            else:
                found.append(SavedDocument(stem, saved_kind, document))
    if len(found) > 1:
        kinds = " and ".join(f.kind for f in found)
        raise SavedRefusal(
            f"The library has more than one {plain(stem, 64)!r} ({kinds}): say which "
            "kind to open.",
            code="invalid",
            name=stem,
            sentence=True,
        )
    if found:
        return found[0]
    code, why = next(((c, m) for c, m in problems if c != _NOT_FOUND), (_NOT_FOUND, ""))
    if code == _NOT_FOUND:
        where = "the library" if kind is None else f"the {kind}s of the library"
        raise SavedRefusal(
            f"There is no {plain(stem, 64)!r} in {where}.",
            code=_NOT_FOUND,
            name=stem,
            sentence=True,
        )
    raise SavedRefusal(why, code=code, name=stem)


class LibraryMixin(_SessionSurface):
    """``load``, ``library_entries`` and ``adopt_document`` of ``DesignSession``."""

    # ------------------------------------------------------------------ load

    def load(self, name: str, kind: str | None = None) -> DesignReply:
        """Open a saved artifact as version 1; see the module contract."""
        root = self._library_dir
        if root is None:
            return self._reply(
                "There is no library to load from: start the session with a library.",
                ReplyKind.REFUSED,
            )
        if kind is not None and kind not in KINDS:
            return self._reply(
                f"The kind is one of {', '.join(KINDS)}, not {plain(str(kind), 30)!r}.",
                ReplyKind.REFUSED,
            )
        try:
            saved = find_saved(root, name, kind)
        except SavedRefusal as e:
            if e.sentence:
                return self._reply(str(e), ReplyKind.REFUSED)
            return self._refused_load(e.name, e.code, str(e))
        return self.open_saved(saved)

    def open_saved(self, saved: SavedDocument) -> DesignReply:
        """Open a document ``find_saved`` found as version 1 (what ``load`` does after its lookup;
        the monitor looks first so a refusal can be an HTTP status, then opens)."""
        return self._open(saved.name, saved.kind, saved.document)

    def _refused_load(self, name: object, code: str, message: str) -> DesignReply:
        return self._reply(
            f"Cannot load {plain(str(name), 64)!r} ({code}): {plain(message, _REASON_CHARS)}",
            ReplyKind.REFUSED,
        )

    def _open(self, stem: str, kind: str, document: dict[str, Any]) -> DesignReply:
        check = self._judge(kind, document)
        earlier = self._history.current is not None
        self._history.reset()
        self._run = None
        version = self._history.append(
            kind=kind,
            artifact=document,
            spec=None,
            requirements=(MetaDefaults.ADOPT_REQUIREMENT,),
            change=f"Loaded {stem}",
            source="load",
            warnings=[f.message for f in check.warnings],
            is_valid=check.is_valid,
        )
        self._remember_check(version, check)
        self._loaded_name = stem
        # a new draft lineage: a bare /save goes to the name just loaded, not to the name saved
        # before (the owned rows stay, so an explicit /save of that name still works)
        self._last_saved = None
        folder = library_folder(kind)
        self._owned.add((folder, stem))
        self._own_entry(folder, stem, document)
        kept_as, self._design_name = self._design_name, None
        editable, why = self._editable_of(version)
        lines = [f"Loaded the {kind} {stem!r} as version 1."]
        if earlier:
            lines.append("The earlier draft and its versions were dropped.")
        if kept_as:
            lines.append(
                f"The saved session {kept_as!r} keeps the earlier versions; "
                "/save-session NAME keeps this one."
            )
        lines.append(self._verdict(check))
        if editable:
            lines.append("Say what to change, or /show, /check, /try, /save.")
        else:
            lines.append(
                f"It is read-only here: {why}\n"
                "/show, /check, /diff, /try and /save (under a new name) still work."
            )
        return self._reply("\n".join(lines), ReplyKind.COMMAND)

    @staticmethod
    def _verdict(check: DraftCheck) -> str:
        state = "valid" if check.is_valid else "not valid"
        lines = [
            f"The check says it is {state}: {count(len(check.errors), 'error')}, "
            f"{count(len(check.warnings), 'warning')}."
        ]
        # a 1.x artifact: the line that names the command is said at once, not only by /check
        old = plain(ENVELOPE_1X_REFUSAL)
        lines += [old for f in check.errors if f.message == old]
        return "\n".join(lines)

    # ------------------------------------------------------------------ the picker

    def library_entries(self) -> list[dict[str, Any]]:
        """What the library holds that a session can open; see the module contract."""
        root = self._library_dir
        if root is None:
            return []
        rows: list[dict[str, Any]] = []
        try:
            for kind, row in library_rows(
                root,
                lambda: save_policy("workflow", self._registry, self._only)["bases"],
            ):
                if len(rows) >= MAX_LIBRARY_ENTRIES:
                    break
                if kind is None:
                    continue
                entry = self._entry(row["name"], kind, bool(row["valid"]))
                if entry is not None:
                    rows.append(entry)
        except Exception:  # an unreadable library lists nothing, never breaks the page
            return rows
        return rows

    def _entry(self, name: str, kind: str, valid: bool) -> dict[str, Any] | None:
        """One picker row, ``None`` for a file that cannot be read as a JSON object."""
        try:
            document = read_row(self._library_dir or "", kind, name)
        except LibraryError:
            return None
        if kind != "fsm" and _executable_kind(document) != kind:
            return None
        return {
            "name": plain(name, 64),
            "kind": kind,
            "valid": valid,
            **editable_fields(
                kind, document, registry=self._registry, roles=self._roles
            ),
        }

    # ------------------------------------------------------------------ hand edit

    def adopt_document(self, document: Any) -> DesignReply:
        """The user's hand edit becomes a new version; see the module contract."""
        current = self._history.current
        if current is None:
            return self._reply(NO_DRAFT, ReplyKind.REFUSED)
        if not isinstance(document, dict):
            return self._reply(
                "The edited document must be a JSON object.", ReplyKind.REFUSED
            )
        found = _document_kind(document)
        if found is None:
            return self._reply(
                "The edited document is of a kind a design session does not edit "
                "(an FSM, a workflow or an agent).",
                ReplyKind.REFUSED,
            )
        if found != current.kind:
            return self._reply(
                f"The edited document is a {found} and the draft is a {current.kind}: "
                "an edit cannot change the kind.",
                ReplyKind.REFUSED,
            )
        try:
            size = len(format_artifact_json(document))
        except (TypeError, ValueError, RecursionError):
            return self._reply(
                "The edited document is not plain JSON data.", ReplyKind.REFUSED
            )
        if size > MAX_ADOPT_CHARS:
            return self._reply(
                f"The edited document is {size} characters; a draft is at most "
                f"{MAX_ADOPT_CHARS}.",
                ReplyKind.REFUSED,
            )
        if canon(document) == canon(current.artifact):
            return self._no_change()
        check = self._judge(current.kind, document)
        version = self._history.append(
            kind=current.kind,
            artifact=document,
            spec=None,
            requirements=current.requirements,
            change=ADOPT_CHANGE,
            source="adopt",
            warnings=[f.message for f in check.warnings],
            is_valid=check.is_valid,
        )
        self._remember_check(version, check)
        text = f"Version {version.number} is the draft now (your hand edit).\n"
        text += self._verdict(check)
        if not check.is_valid:
            editable, why = self._editable_of(version)
            if editable:
                text += "\n/fix all asks the builder to repair the errors."
            else:  # the builder reads its own spec: a draft it cannot read cannot be repaired by it
                text += (
                    f"\nThe builder cannot edit this draft ({plain(why, _REASON_CHARS)}), so "
                    "/fix all cannot repair it: correct the JSON by hand and apply it again, "
                    "or go back to an earlier version."
                )
        return self._reply(text, ReplyKind.EDIT)
