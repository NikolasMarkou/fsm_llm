"""
Load, list and hand-edit of a design session (plan 030aea07, step 11): ``LibraryMixin``.

``load`` opens a SAVED artifact of the library as version 1, ``library_entries`` lists what can be
opened, and ``adopt_document`` takes a document the user edited by hand as a new version. A document
from a file is untrusted text (hand-written files exist, and a model wrote the others): it reaches a
model only through the same fenced, defanged paths a model-written spec takes (the op lane's spec
text, the refine fence) and reaches the user only through ``plain``/``show_draft``; this module echoes
a name only after the library accepted it.

Interface contract
------------------
``load(name, kind=None) -> DesignReply``
  needs ``library_dir``. ``kind`` is ``fsm``, ``workflow`` or ``agent``; ``None`` looks in the FSM
  folder and in the executables folder. A name found in both is refused with the kinds listed (say
  which); a name the library refuses (``bad_name``, ``unsafe_path``, ``not_found``, ``invalid`` for a file
  over the library cap or not a JSON object, ``io``) is a ``refused`` reply with the library's words,
  defanged. An executable whose kind is neither ``workflow`` nor ``pattern`` (an agent preset) is
  refused: a design session edits an FSM, a workflow or an agent. The document becomes version 1
  (source ``load``, the requirement line code writes, never a user's words), replacing any earlier
  draft and its versions, and the session now owns that file for a later ``save``. ``editable`` and
  ``editable_reason`` of the design object come from ``decompile``: a document the builder cannot
  write again (hand-written gate logic, a ``call`` or ``completion`` state, a field the builder never
  writes, a document over ``REFINE_ARTIFACT_CHARS``) is READ-ONLY: a change or a fix is refused with
  the reason and no model call, while show, diff, check, versions, try and save still work. No model
  call.
``library_entries() -> list[dict]``
  ``{name, kind, valid, editable, editable_reason}`` for the picker: FSMs, workflows and agents of
  the library (other executables and unreadable files are skipped), sorted by folder then name, at
  most ``MAX_LIBRARY_ENTRIES``; ``[]`` with no library or an unreadable one. ``valid`` is the
  library's own verdict, ``editable`` the decompile round trip. No model call, never raises.
``adopt_document(document) -> DesignReply``
  the user's hand edit of the current draft (the monitor's Edit JSON) becomes a new version (source
  ``adopt``, change ``Edited by hand.``) and re-seeds the agent. It is checked, not refused for errors:
  a draft with check errors is adopted flagged invalid so it can be fixed. A document that cannot be
  read as a draft is ``refused`` with the reason: not an object, not JSON, over ``MAX_ADOPT_CHARS``,
  of another kind than the draft, or of no kind a session edits. An equal document is ``no_change``.
  The next change starts from the adopted document. No model call.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.exceptions import MetaBuilderError
from fsm_llm.agents.meta_output import format_artifact_json
from fsm_llm.core.executable_library import list_executables, load_executable_doc
from fsm_llm.core.fsm_library import (
    MAX_FSM_BYTES,
    LibraryError,
    list_fsms,
    load_fsm,
    safe_name,
)

from .checks import KINDS, DraftCheck, plain, save_policy
from .decompile import decompile
from .reply import DesignReply, ReplyKind
from .save_port import library_folder
from .session_surface import NO_DRAFT, _SessionSurface, canon, count

__all__ = ["MAX_ADOPT_CHARS", "MAX_LIBRARY_ENTRIES", "LibraryMixin"]

MAX_LIBRARY_ENTRIES = 100
MAX_ADOPT_CHARS = MAX_FSM_BYTES  # what the library itself will store and read back
ADOPT_CHANGE = "Edited by hand."
_REASON_CHARS = 300
# the envelope kinds a design session edits, as the session's kind
_EXECUTABLE_KINDS = {"workflow": "workflow", "pattern": "agent"}
_NOT_FOUND = "not_found"


def _executable_kind(document: dict[str, Any]) -> str | None:
    """The session kind of an executable envelope, ``None`` for any other kind of document."""
    kind = document.get("kind")
    return _EXECUTABLE_KINDS.get(kind) if isinstance(kind, str) else None


def _document_kind(document: dict[str, Any]) -> str | None:
    """The session kind of a document: an envelope by its ``kind``, else an FSM definition."""
    if "kind" in document:
        return _executable_kind(document)
    return "fsm"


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
            stem = safe_name(name)
        except LibraryError as e:
            return self._refused_load(name, e.code, str(e))
        found: list[tuple[str, dict[str, Any]]] = []
        problems: list[tuple[str, str]] = []
        if kind in (None, "fsm"):
            try:
                found.append(("fsm", load_fsm(root, stem)))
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
                            "that executable is not a workflow or an agent; "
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
                    found.append((saved_kind, document))
        if len(found) > 1:
            kinds = " and ".join(k for k, _ in found)
            return self._reply(
                f"The library has more than one {plain(stem, 64)!r} ({kinds}): say which "
                "kind to open.",
                ReplyKind.REFUSED,
            )
        if not found:
            code, why = next(
                ((c, m) for c, m in problems if c != _NOT_FOUND),
                (_NOT_FOUND, ""),
            )
            if code == _NOT_FOUND:
                where = "the library" if kind is None else f"the {kind}s of the library"
                return self._reply(
                    f"There is no {plain(stem, 64)!r} in {where}.", ReplyKind.REFUSED
                )
            return self._refused_load(stem, code, why)
        return self._open(stem, *found[0])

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
        self._owned.add((library_folder(kind), stem))
        editable, why = self._editable_of(version)
        lines = [f"Loaded the {kind} {stem!r} as version 1."]
        if earlier:
            lines.append("The earlier draft and its versions were dropped.")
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
        return (
            f"The check says it is {state}: {count(len(check.errors), 'error')}, "
            f"{count(len(check.warnings), 'warning')}."
        )

    # ------------------------------------------------------------------ the picker

    def library_entries(self) -> list[dict[str, Any]]:
        """What the library holds that a session can open; see the module contract."""
        root = self._library_dir
        if root is None:
            return []
        rows: list[dict[str, Any]] = []
        try:
            for row in list_fsms(root):
                if len(rows) >= MAX_LIBRARY_ENTRIES:
                    break
                entry = self._entry(row["name"], "fsm", bool(row["valid"]))
                if entry is not None:
                    rows.append(entry)
            policy = save_policy("workflow", self._registry, self._only, self._adapter)
            for row in list_executables(
                root,
                bases=policy["bases"],
                resolver=policy["resolver"],
                adapter=policy["adapter"],
            ):
                if len(rows) >= MAX_LIBRARY_ENTRIES:
                    break
                found = _EXECUTABLE_KINDS.get(row["kind"])
                if found is None:
                    continue
                entry = self._entry(row["name"], found, bool(row["valid"]))
                if entry is not None:
                    rows.append(entry)
        except Exception:  # an unreadable library lists nothing, never breaks the page
            return rows
        return rows

    def _entry(self, name: str, kind: str, valid: bool) -> dict[str, Any] | None:
        """One picker row, ``None`` for a file that cannot be read as a JSON object."""
        root = self._library_dir or ""
        try:
            document = (
                load_fsm(root, name)
                if kind == "fsm"
                else load_executable_doc(root, name)
            )
        except LibraryError:
            return None
        read = decompile(kind, document, registry=self._registry)
        return {
            "name": plain(name, 64),
            "kind": kind,
            "valid": valid,
            "editable": read.editable,
            "editable_reason": plain(read.editable_reason, _REASON_CHARS),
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
        try:  # the agent keeps what a later result read shows; a document over its cap still counts
            self._agent.adopt(
                document,
                artifact_type=current.kind,
                requirements=version.requirements,
                warnings=version.warnings,
                is_valid=version.is_valid,
            )
        except MetaBuilderError:
            pass
        text = f"Version {version.number} is the draft now (your hand edit).\n"
        text += self._verdict(check)
        if not check.is_valid:
            text += "\n/fix all asks the builder to repair the errors."
        return self._reply(text, ReplyKind.EDIT)
