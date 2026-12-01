"""
The file of a durable design session (plan 030aea07, step 22): what is stored and how it is read back.

A design session file is ``<library>/design/<name>.json`` (``core.design_library`` does the confined,
atomic file work). This module is the FORMAT: ``encode_design`` turns the state of a session into the
JSON object, ``decode_design`` turns an object from a file into plain records, and ``find_design`` and
``list_saved_sessions`` read the folder. It stores only what the library would also hold or what the
session already keeps in memory: the versions (document, the builder's own spec text, the request lines,
the change text, where it came from, when), the cursor, the kind, the name this session loaded or last
saved the artifact under and the library entries it owns with a digest of each. It never stores a model
setting, a model name, a key, a check verdict or a try report: the verdict of every version is computed
again by code when a session is resumed.

The file is DATA FROM DISK, as a library document is: ``decode_design`` is strict and fails closed. Every
text is control-stripped and defanged (``safe_text``) and cut, the request lines (which sit outside the
data fences of a later prompt) included, a spec is kept only when it is JSON of an object and is then
written again by ``spec_text`` (so a line of it can never be a prompt marker), a name must pass
``safe_name``, and a count, a number, a source or a type that is not what the format says refuses the whole
file with one plain sentence (``LibraryError`` ``invalid``). Nothing is repaired silently except what is
only a convenience (a spec or an owned entry that cannot be kept is dropped).

Interface contract
------------------
``DESIGN_FORMAT`` (``"fsm-llm/design-session"``) and ``FORMAT_VERSION`` (1): a file with another tag or
another version is refused, never guessed at.
``encode_design(*, kind, versions, current, loaded_name, last_saved, owned, saved_at) -> dict``
  the JSON object; ``versions`` are ``DraftVersion`` records, ``owned`` ``(folder, name, digest)`` rows
  (at most 8 are written, those of ``loaded_name`` and ``last_saved`` first).
``decode_design(document, *, name, cap=HISTORY_CAP) -> SavedDesign``
  ``LibraryError`` (``invalid``) with a plain sentence for any file the format does not allow; at most
  ``cap`` versions. ``SavedDesign`` is frozen data: ``name``, ``kind``, ``saved_at``, ``loaded_name``,
  ``last_saved``, ``owned`` (``SavedOwned`` rows), ``current`` and ``versions`` (``SavedVersion`` rows
  holding the artifact as a dict, the spec text or ``None``, the cleaned request lines).
``find_design(root, name, *, cap=HISTORY_CAP) -> SavedDesign``
  ``bad_name``, ``unsafe_path``, ``not_found``, ``io`` or ``invalid`` from the confined reader, then the
  decode. No model call.
``list_saved_sessions(root) -> list[dict]``
  ``{name, kind, versions, saved_at}`` of every file that decodes, newest first (``saved_at`` is
  ``YYYY-MM-DDTHH:MM:SSZ``, the file's own time else its modified time); ``[]`` for a library with no
  design folder or an unreadable one. Never raises for a bad file.
``entry_digest(root, folder, name) -> str | None``
  the digest of the library file ``folder``/``name`` (``fsms`` or ``executables``) as a reader sees it,
  ``None`` when it is missing or unreadable: the proof, at resume, that a library entry is still the one
  the session loaded or saved.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, NamedTuple

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.core.design_library import list_designs, load_design
from fsm_llm.core.executable_library import load_executable_doc
from fsm_llm.core.fsm_library import LibraryError, load_fsm, safe_name
from fsm_llm.text import safe_text

from .checks import KINDS, plain
from .decompile import spec_text
from .history import HISTORY_CAP, SOURCES, DraftVersion
from .session_surface import canon

__all__ = [
    "DESIGN_FORMAT",
    "FORMAT_VERSION",
    "SavedDesign",
    "SavedOwned",
    "SavedVersion",
    "decode_design",
    "encode_design",
    "entry_digest",
    "find_design",
    "list_saved_sessions",
]

DESIGN_FORMAT = "fsm-llm/design-session"
FORMAT_VERSION = 1
MAX_LINES = 8  # the first request and the last KEPT_CHANGES changes a version carries
_LINE_CHARS = 600
_MAX_OWNED = 8
_FOLDERS = ("fsms", "executables")
_HEX = frozenset("0123456789abcdef")
_LAST_SECOND = 253402300799  # the end of the year 9999: a later time cannot be shown


class SavedVersion(NamedTuple):
    """One stored version, still unjudged: the checker has not read it."""

    number: int
    source: str
    change: str
    created: float
    requirements: tuple[str, ...]
    spec: str | None
    artifact: dict[str, Any]


class SavedOwned(NamedTuple):
    """A library file (``folder`` ``fsms`` or ``executables``, ``name``) the session loaded or saved,
    and the ``digest`` the file had then."""

    folder: str
    name: str
    digest: str


@dataclass(frozen=True)
class SavedDesign:
    """A design session file read back; see the module contract."""

    name: str
    kind: str
    saved_at: float
    loaded_name: str | None
    last_saved: str | None
    owned: tuple[SavedOwned, ...]
    current: int
    versions: tuple[SavedVersion, ...]


def _fail(reason: str) -> LibraryError:
    return LibraryError(f"that design session cannot be read: {reason}", code="invalid")


def digest_of(document: Any) -> str:
    """The digest of a document as the canonical JSON the session compares drafts by."""
    return hashlib.sha256(canon(document).encode("utf-8")).hexdigest()


def entry_digest(root: str | os.PathLike[str], folder: str, name: str) -> str | None:
    """The digest of a library file as a reader sees it; ``None`` when it cannot be read."""
    try:
        if folder == "fsms":
            return digest_of(load_fsm(root, name))
        if folder == "executables":
            return digest_of(load_executable_doc(root, name))
    except LibraryError:
        pass
    return None


def encode_design(
    *,
    kind: str,
    versions: Iterable[DraftVersion],
    current: int,
    loaded_name: str | None,
    last_saved: str | None,
    owned: Iterable[tuple[str, str, str]],
    saved_at: float,
) -> dict[str, Any]:
    """The JSON object of a session's durable state; see the module contract. The rows of
    ``loaded_name`` and ``last_saved`` come first, so the cut at ``_MAX_OWNED`` never drops the
    entry a later save would default to (D-040)."""
    rows = list(owned)
    named = {loaded_name, last_saved} - {None}
    rows = [r for r in rows if r[1] in named] + [r for r in rows if r[1] not in named]
    return {
        "format": DESIGN_FORMAT,
        "format_version": FORMAT_VERSION,
        "kind": kind,
        "saved_at": saved_at,
        "loaded_name": loaded_name,
        "last_saved": last_saved,
        "owned": [
            {"folder": f, "name": n, "digest": d} for f, n, d in rows[:_MAX_OWNED]
        ],
        "current": current,
        "versions": [
            {
                "number": v.number,
                "source": v.source,
                "change": v.change,
                "created": v.created,
                "requirements": list(v.requirements),
                "spec": v.spec,
                "artifact": v.artifact,
            }
            for v in versions
        ],
    }


def _whole(value: object, what: str, low: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise _fail(f"{what} must be a whole number of at least {low}")
    return value


def _seconds(value: object) -> float:
    """A time in seconds since the epoch; anything that is not a finite, shown-able number is 0."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    ok = math.isfinite(value) and 0 <= value <= _LAST_SECOND
    return float(value) if ok else 0.0


def _name_or_none(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return safe_name(value)
    except LibraryError:
        return None


def _spec(value: object) -> str | None:
    """The spec text a version keeps: JSON of an object, written again by ``spec_text``; else none."""
    if not isinstance(value, str) or len(value) > MetaDefaults.REFINE_ARTIFACT_CHARS:
        return None
    try:
        parsed = json.loads(value)
    except (ValueError, RecursionError):
        return None
    return spec_text(parsed) if isinstance(parsed, dict) else None


def _version(raw: object, expected: int | None) -> SavedVersion:
    if not isinstance(raw, Mapping):
        raise _fail("a version is not an object")
    number = _whole(raw.get("number"), "a version number")
    if expected is not None and number != expected:
        raise _fail("the version numbers are not consecutive")
    source = raw.get("source")
    if source not in SOURCES:
        raise _fail(f"a version has the source {plain(str(source), 30)!r}")
    artifact = raw.get("artifact")
    if not isinstance(artifact, dict):
        raise _fail("a version has no document")
    lines = raw.get("requirements", [])
    if (
        not isinstance(lines, list)
        or len(lines) > MAX_LINES
        or not all(isinstance(x, str) for x in lines)
    ):
        raise _fail("a version's request lines are not a short list of texts")
    change = raw.get("change", "")
    if not isinstance(change, str):
        raise _fail("a version's change is not text")
    return SavedVersion(
        number=number,
        source=str(source),
        change=safe_text(change, MetaDefaults.REFINE_CHANGE_CHARS),
        created=_seconds(raw.get("created")),
        requirements=tuple(line for x in lines if (line := safe_text(x, _LINE_CHARS))),
        spec=_spec(raw.get("spec")),
        artifact=artifact,
    )


def _owned(raw: object) -> tuple[SavedOwned, ...]:
    rows: list[SavedOwned] = []
    for item in raw[:_MAX_OWNED] if isinstance(raw, list) else ():
        if not isinstance(item, Mapping):
            continue
        name, digest = _name_or_none(item.get("name")), item.get("digest")
        if (
            item.get("folder") in _FOLDERS
            and name
            and isinstance(digest, str)
            and len(digest) == 64
            and set(digest) <= _HEX
        ):
            rows.append(SavedOwned(str(item["folder"]), name, digest))
    return tuple(rows)


def decode_design(
    document: object, *, name: str, cap: int = HISTORY_CAP
) -> SavedDesign:
    """The records of a design session file; see the module contract."""
    try:
        return _decode(document, name, cap)
    except RecursionError:
        raise _fail("it is nested too deep") from None


def _decode(document: object, name: str, cap: int) -> SavedDesign:
    # DECISION plan-2026-11-30T235344-030aea07/D-037
    # The file is read as data from disk and FAILS CLOSED: one wrong type, count, number, source or
    # tag refuses the whole file with one plain sentence, and what is kept is cleaned (every text
    # through ``safe_text``, the request lines included because they sit outside the data fences
    # of a later prompt, a spec only as JSON of an object written again by ``spec_text``, a name only
    # through ``safe_name``). A file of another ``format`` or ``format_version`` is refused, never
    # guessed at or upgraded. No verdict, model name or key is stored or read. Do NOT accept an
    # unknown source or kind "to keep the user's work", do NOT keep a spec that is not JSON, do NOT
    # trust a stored ``is_valid``, and do NOT lift the 4 MB file cap or the version cap here.
    if not isinstance(document, Mapping):
        raise _fail("it is not a JSON object")
    tag = document.get("format")
    if tag != DESIGN_FORMAT:
        shown = plain(tag, 40) if isinstance(tag, str) else "none"
        raise _fail(f"it is not a design session file (its format tag is {shown!r})")
    seen = document.get("format_version")
    if seen != FORMAT_VERSION or isinstance(seen, bool):
        raise _fail(
            f"it is format version {plain(str(seen), 20)}; "
            f"this build reads version {FORMAT_VERSION}"
        )
    kind = document.get("kind")
    if kind not in KINDS:
        raise _fail(
            f"its kind is {plain(str(kind), 30)!r}, not one of {', '.join(KINDS)}"
        )
    raw = document.get("versions")
    if not isinstance(raw, list) or not raw:
        raise _fail("it holds no versions")
    if len(raw) > cap:
        raise _fail(f"it holds {len(raw)} versions and a session keeps at most {cap}")
    versions: list[SavedVersion] = []
    for item in raw:
        versions.append(_version(item, versions[-1].number + 1 if versions else None))
    current = _whole(document.get("current"), "the current version")
    if current not in {v.number for v in versions}:
        raise _fail("the current version is not one of its versions")
    return SavedDesign(
        name=name,
        kind=str(kind),
        saved_at=_seconds(document.get("saved_at")),
        loaded_name=_name_or_none(document.get("loaded_name")),
        last_saved=_name_or_none(document.get("last_saved")),
        owned=_owned(document.get("owned")),
        current=current,
        versions=tuple(versions),
    )


def find_design(
    root: str | os.PathLike[str], name: str, *, cap: int = HISTORY_CAP
) -> SavedDesign:
    """The saved session called ``name`` in the library ``root``; see the module contract."""
    stem = safe_name(name)
    return decode_design(load_design(root, stem), name=stem, cap=cap)


def _when(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def list_saved_sessions(root: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """The saved sessions of a library, newest first; see the module contract."""
    try:
        files = list_designs(root)
    except LibraryError:
        return []
    rows: list[tuple[float, dict[str, Any]]] = []
    for name, modified, document in files:
        try:
            saved = decode_design(document, name=name)
        except LibraryError:
            continue
        stamp = saved.saved_at or modified
        rows.append(
            (
                stamp,
                {
                    "name": name,
                    "kind": saved.kind,
                    "versions": len(saved.versions),
                    "saved_at": _when(stamp),
                },
            )
        )
    return [row for _, row in sorted(rows, key=lambda r: (-r[0], r[1]["name"]))]
