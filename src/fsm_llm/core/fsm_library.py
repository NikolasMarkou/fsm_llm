"""A small human-named store of FSM definitions: ``<root>/fsms/<name>.json``.

Layer ``core`` (plan 276ef57a, step 4). The CLI (``fsm-llm --library``), the meta-builder and
the monitor share it. It is not the synthesis ``FSMLibrary`` (digest-named, model-written
procedures, a subpackage the others must not import): this one holds FSMs a person named.

Interface contract (every function takes ``root`` as a path; it is expanded and resolved on
each call, and nothing is created until the first save):
    - ``safe_name(name)`` -> the library name. Surrounding space is cut, letters are lowercased
      and runs of whitespace become ``-``; the result must fully match ``[a-z0-9][a-z0-9_-]{0,63}``,
      else ``LibraryError(code="bad_name")``. Nothing else is rewritten: a path separator, a dot,
      ``..``, a NUL, a drive letter, punctuation, a non-ASCII letter or a longer name is refused.
    - ``fsm_path(root, name)`` -> the resolved path, confined to the root. A symlink anywhere on
      it (``fsms/`` or the file) is ``unsafe_path`` (the resolved path must equal the plain one).
    - ``save_fsm(root, name, data, *, overwrite=False, inputs=(), catalog=None)`` ->
      ``SaveResult(path, name, warnings)``. ``inputs`` are the context key names the driver
      provides (``check_fsm``). Refused with ``invalid`` (nothing written) only when the loader
      or ``FSMValidator`` finds an error; every other finding of ``check_fsm`` comes back in
      ``warnings``, because the flow analysis flags hand-written FSMs that run. ``catalog`` is
      the one of ``check_fsm`` (a ``RoleCatalog``, a ``core.verify.roles.RoleFacts`` or any
      object with ``facts()``; plan 32019baf step 22): given one, a role the catalog cannot back
      (a connection, tool or approval it does not have, a flagged tool with no approval) is an
      error and the save is refused with ``invalid``, nothing written; its warnings come back in
      ``warnings``. ``None`` (the default) judges nothing about the host and saves exactly as
      before. A MALFORMED ``catalog`` is a host bug and raises ``ValueError`` before anything
      is written. ``overwrite=False`` creates exclusively: of several concurrent creators
      exactly one wins and the rest get ``exists``.
    - ``list_fsms(root)`` -> ``[{name, states, valid, mtime, description}]`` sorted by name,
      ``[]`` for a root with no ``fsms/``. ``valid`` is "loads and passes the validator". A file
      that is not a JSON object is listed with ``valid: False`` and ``states: 0``; a symlink, a
      directory or a file whose stem is no library name is skipped.
    - ``load_fsm(root, name)`` -> the JSON object as stored (not validated); ``not_found``,
      or ``invalid`` for a file that is not a JSON object or is over ``MAX_FSM_BYTES``.
    - ``LibraryError(message, *, code, details=None)``: ``code`` is one of ``LIBRARY_CODES``.
Residual: a symlink swapped in between the check and the open still wins (a hostile local
process is out of scope, as for ``resolve_within``); the directory entry is not fsynced; a
create needs a file system with hard links (else ``io``).
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fsm_llm.core.definitions import FSMError
from fsm_llm.security import resolve_within
from fsm_llm.text import safe_text

from .verify.check import check_fsm

LIBRARY_CODES = ("bad_name", "exists", "not_found", "invalid", "io", "unsafe_path")
MAX_FSM_BYTES = 2 * 2**20  # a larger file is not an FSM of ours
_SUBDIR = "fsms"
_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_DESCRIPTION_CHARS = 200


class LibraryFailure(FSMError):
    """Root of the two library errors: ``LibraryError`` below (the library of FSMs and executables
    a person named, with a ``code``) and ``fsm_llm.synthesis.LibraryError`` (the procedure library
    of the synthesizer, no code). They are different classes with different payloads and the same
    short name: catch this root to catch both on purpose, and never one for the other."""


class LibraryError(LibraryFailure, ValueError):
    """A library call refused or failed; ``code`` is one of ``LIBRARY_CODES``."""

    def __init__(
        self, message: str, *, code: str = "io", details: dict[str, Any] | None = None
    ):
        if code not in LIBRARY_CODES:
            raise ValueError(f"unknown library error code: {code!r}")
        super().__init__(message, details)
        self.code = code


@dataclass(frozen=True)
class SaveResult:
    """What ``save_fsm`` stored: the file ``path``, the library ``name`` and ``warnings``
    (the non-fatal findings of ``check_fsm``, one message each)."""

    path: Path
    name: str
    warnings: list[str]


def safe_name(name: str) -> str:
    """The library name for ``name`` (see the module contract); ``LibraryError`` ``bad_name``."""
    text = re.sub(r"\s+", "-", name.strip().lower()) if isinstance(name, str) else ""
    if not _NAME_RE.fullmatch(text):
        raise LibraryError(
            "a library name is 1 to 64 letters, digits, '-' or '_' and starts with a "
            "letter or digit",
            code="bad_name",
        )
    return text


_RESOLVE_ATTEMPTS = 20
_RESOLVE_PAUSE_SECONDS = 0.025


def _confined(root: str | os.PathLike[str], rel: str) -> Path:
    base = Path(os.path.expanduser(os.fspath(root))).resolve()
    wanted = base / rel
    for attempt in range(_RESOLVE_ATTEMPTS):
        last = attempt + 1 == _RESOLVE_ATTEMPTS
        try:
            found = resolve_within(base, rel)
        except PermissionError as exc:
            # Windows refuses to resolve a name while another thread is creating or
            # replacing that very file (a sharing violation, gone in milliseconds): it is
            # not a link or an escape, so wait and ask again, then call it an I/O failure.
            if last:
                raise LibraryError(
                    f"cannot resolve {rel}: {type(exc).__name__}", code="io"
                ) from exc
            time.sleep(_RESOLVE_PAUSE_SECONDS)
            continue
        except (OSError, RuntimeError, ValueError) as exc:
            raise LibraryError(
                f"cannot resolve {rel}: {type(exc).__name__}", code="unsafe_path"
            ) from exc
        # The plain path must be the resolved one: a symlink in the chain, even one that
        # stays inside the root, makes them differ. On Windows the answer for a file that
        # another thread is creating right now can differ for a moment too (the CI log
        # showed the refusal with no exception behind it), so a mismatch is asked again
        # there; a real link stays different and is refused after the last try. POSIX has
        # no such transient: a mismatch is a link and is refused at once, with no sleep.
        if found == wanted:
            return found
        if last or sys.platform != "win32":
            break
        time.sleep(_RESOLVE_PAUSE_SECONDS)
    raise LibraryError(
        f"the library refuses a link or escape: {rel}", code="unsafe_path"
    )


def fsm_path(root: str | os.PathLike[str], name: str) -> Path:
    """The confined path ``<root>/fsms/<safe_name(name)>.json`` (it need not exist)."""
    return _confined(root, f"{_SUBDIR}/{safe_name(name)}.json")


# What an OS error says WITHOUT the path: ``str(exc)`` of an ``OSError`` holds the absolute path of
# the file (a temp name beside it for a write), which a reply must not carry (plan 030aea07, S-4).
def _why(exc: OSError) -> str:
    return exc.strerror or type(exc).__name__


# DECISION plan-2026-11-30T235344-030aea07/D-041
# A stored file is opened with O_NONBLOCK and O_NOFOLLOW and read only when ``fstat`` says it is a
# REGULAR file: ``open(path, "rb")`` on a FIFO named ``X.json`` blocks until a writer comes, so
# one hostile name would hold a worker thread of the monitor for good (``resume_name`` start routes
# share the default executor). Do NOT go back to a plain ``open`` and do NOT test ``is_file()``
# first (a check, then a use: the fstat of the opened descriptor is the one that cannot race).
_READ_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_BINARY", 0)
)


def _read_object(
    path: Path, noun: str = "FSM", limit: int = MAX_FSM_BYTES
) -> dict[str, Any]:
    """The JSON object in ``path``: ``not_found``, ``io`` or ``invalid`` (``noun`` is the
    thing stored, for the messages: ``core.executable_library`` and ``core.design_library``
    share this; ``limit`` is the size in bytes past which a file is ``invalid``). A file that is
    not a regular file (a FIFO, a device, a directory) is ``invalid`` and is never read."""
    try:
        fd = os.open(path, _READ_FLAGS)
    except FileNotFoundError as exc:
        raise LibraryError(f"no {noun} named {path.stem}", code="not_found") from exc
    except OSError as exc:
        raise LibraryError(f"cannot read {path.name}: {_why(exc)}", code="io") from exc
    try:
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise LibraryError(f"{path.name} is not a regular file", code="invalid")
            raw = f.read(limit + 1)
    except OSError as exc:
        raise LibraryError(f"cannot read {path.name}: {_why(exc)}", code="io") from exc
    if len(raw) > limit:
        raise LibraryError(
            f"{path.name} is larger than {limit // 2**20} MB", code="invalid"
        )
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):  # bad JSON or UTF-8, or too deep a nest
        data = None
    if not isinstance(data, dict):
        raise LibraryError(f"{path.name} is not a JSON object", code="invalid")
    return data


def load_fsm(root: str | os.PathLike[str], name: str) -> dict[str, Any]:
    """The stored definition as a dict (not validated); see the module contract."""
    return _read_object(fsm_path(root, name))


# DECISION plan-2026-11-28T175224-276ef57a/D-018
# A create publishes with `os.link` (it fails when the name exists, so exactly one of several
# concurrent creators wins), NOT `os.replace` after an `exists()` check (a race: the last
# writer silently replaced the first) and NOT `tempfile.mkstemp` (it forces mode 0600; the
# file follows the umask like any file the user writes). Only `overwrite=True` replaces.
def _create(
    path: Path, text: str, overwrite: bool, what: str = "an FSM", mode: int = 0o666
) -> None:
    """Write ``text`` to a temp file beside ``path``, fsync it and publish it: ``os.replace``
    when ``overwrite``, else ``os.link`` (it fails when ``path`` exists, so exactly one
    concurrent creator wins). The temp file is made with ``mode`` and the umask (default 0o666: the
    umask decides; a design session file passes 0o600). ``what`` is the thing stored with its
    article, for the ``exists`` message."""
    tmp = path.parent / f".{path.stem}.{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(tmp, flags, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if overwrite:
            # Windows only: while another writer's os.replace holds the same target, this one
            # raises PermissionError (WinError 5); retry with a short backoff (about 0.3 s in
            # all). POSIX never retries: there PermissionError is a real permission problem.
            # A local copy of the loop of the three save sites on purpose (plan d7719b03,
            # D-010: no shared atomic-save helper); the failure still ends as ``io`` below.
            delays = iter(
                (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.05, 0.05, 0.05, 0.05, 0.05)
            )
            while True:
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    delay = next(delays, None) if sys.platform == "win32" else None
                    if delay is None:
                        raise
                    time.sleep(delay)
        else:
            os.link(tmp, path)
    except FileExistsError as exc:
        raise LibraryError(f"{what} named {path.stem} exists", code="exists") from exc
    except OSError as exc:
        raise LibraryError(f"cannot write {path.name}: {_why(exc)}", code="io") from exc
    finally:
        tmp.unlink(missing_ok=True)


def save_fsm(
    root: str | os.PathLike[str],
    name: str,
    data: Any,
    *,
    overwrite: bool = False,
    inputs: Iterable[str] = (),
    catalog: Any = None,
) -> SaveResult:
    """Validate ``data`` and store it under ``name``; see the module contract."""
    path = fsm_path(root, name)
    report = check_fsm(data, inputs=inputs, catalog=catalog)
    # DECISION plan-2026-11-28T175224-276ef57a/D-018
    # Refuse ONLY what the loader or the validator calls an error; the flow errors and every
    # warning of `check_fsm` are returned as `warnings`. Do NOT refuse on `report.is_valid`:
    # the flow analysis flags 10 of the 14 shipped example FSMs (handler-written keys,
    # designed classifier ties), and a hand-written FSM that runs must be storable.
    # A ``role-*`` catalog error (only with ``catalog=``) is no flow code, so it is in
    # ``load_errors`` too: an FSM the host cannot serve is not stored for that host.
    if hard := report.load_errors:
        raise LibraryError(
            f"the FSM does not load: {safe_text(hard[0], 300)}"
            + (f" (and {len(hard) - 1} more)" if len(hard) > 1 else ""),
            code="invalid",
            details={"errors": hard},
        )
    try:
        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise LibraryError(f"the FSM is not JSON: {exc}", code="invalid") from exc
    _create(path, text, overwrite)
    warnings = [m for m in report.errors if m not in hard] + report.warnings
    return SaveResult(path, path.stem, warnings)


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:  # removed since the listing
        return 0.0


def _row(path: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": path.stem,
        "states": 0,
        "valid": False,
        "mtime": _mtime(path),
        "description": "",
    }
    try:
        data = _read_object(path)
    except LibraryError:
        return row
    states = data.get("states")
    row["states"] = len(states) if isinstance(states, dict) else 0
    row["valid"] = not check_fsm(data).load_errors
    if isinstance(data.get("description"), str):
        row["description"] = safe_text(data["description"], _DESCRIPTION_CHARS)
    return row


def _entries(root: str | os.PathLike[str], subdir: str) -> list[Path]:
    """The library files of ``<root>/<subdir>`` sorted by name: regular ``.json`` files with a
    library-name stem (a symlink, a directory or any other file is skipped); ``[]`` when the
    folder is absent. Shared with ``core.executable_library``."""
    folder = _confined(root, subdir)
    try:
        entries = sorted(folder.iterdir())
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise LibraryError(f"cannot list the library: {_why(exc)}", code="io") from exc
    return [
        p
        for p in entries
        if p.suffix == ".json"
        and _NAME_RE.fullmatch(p.stem)
        and not p.is_symlink()
        and p.is_file()
    ]


def list_fsms(root: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """The stored FSMs, sorted by name; see the module contract."""
    return [_row(p) for p in _entries(root, _SUBDIR)]
