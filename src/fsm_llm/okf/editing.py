"""
Byte-faithful editing of one OKF concept file, for an editor such as the monitor.

A caller names a bundle folder (under a root it controls) and a concept id, never a
file path. Bundles: ``bundle_path``, ``list_bundles``, ``create_bundle``. One
concept: ``read_concept_file`` (the stored bytes as text, their digest and whether
they may be edited), ``check_concept_text`` (the issues of an edited text),
``save_concept_file`` and ``delete_concept_file`` (both carry the digest of what
was read).

SECURITY: every target passes ``security.resolve_within`` and must EQUAL its
lexical path (no symbolic link anywhere below the root, through the writer's
``_target_problem``); a read opens with ``O_NOFOLLOW`` and refuses what is not a
regular file; a save writes only a text that ``parse_concept_text`` accepts with no
error and that the loader would load (the id rule, the depth, the byte cap, strict
UTF-8, not a reserved name, no lookalike of an existing name). A refusal raises
``OKFError`` with ``details["code"]`` in ``constants.FILE_EDIT_CODES`` and a fixed
message that never names a path, and leaves the disk as it was.
"""

from __future__ import annotations

import errno
import hashlib
import os
import stat
import threading
from itertools import islice
from pathlib import Path
from typing import Any

from fsm_llm import frontmatter as _fm
from fsm_llm.constants import (
    FILE_EDIT_CODES,
    OKF_MAX_BUNDLES_LISTED,
    OKF_MAX_DEPTH,
    OKF_MAX_FILE_BYTES,
    OKF_MAX_FILES,
)
from fsm_llm.core.definitions import OKFError
from fsm_llm.core.fsm_library import LibraryError, safe_name
from fsm_llm.security import resolve_within
from fsm_llm.text import strip_unsafe_text

from .links import _id_key, _id_problem, _is_reserved
from .models import OKFIssue
from .parser import parse_concept_text
from .writer import _atomic_write, _target_problem

_MESSAGES = {
    "bad_name": "the name or id is not allowed",
    "invalid": "the text does not load as an OKF concept",
    "unsafe_path": "the target is a link, a special file or not where it should be",
    "reserved": "index and log are reserved by the format and cannot be edited here",
    "too_large": "the file is over the size limit",
    "not_text": "the text is not valid UTF-8",
    "exists": "a file or folder with that name, or a lookalike of it, exists",
    "not_found": "no such bundle or concept",
    "conflict": "the file changed since it was read",
    "io": "the file system refused the operation",
}
_NOT_REGULAR = (errno.ELOOP, errno.EINVAL, errno.ENXIO, errno.EISDIR, errno.ENOTDIR)
_CREATE_MODE = 0o666  # the umask decides, as for any file the user writes

# DECISION plan-2026-12-03T061049-f6945fe6/D-004
# ONE module lock holds the digest check AND the write or unlink of every save and
# delete. Do NOT check under one hold and act under another (the recurring monitor
# defect), and do NOT add an overwrite flag: a create is exclusive and a replace or a
# delete needs the digest of what was read. Another process can still write between
# the check and the replace: the named residual.
_LOCK = threading.Lock()


def _refuse(code: str, message: str | None = None, **extra: Any) -> OKFError:
    if code not in FILE_EDIT_CODES:
        raise ValueError(f"unknown edit code: {code!r}")
    return OKFError(message or _MESSAGES[code], details={"code": code, **extra})


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _root_dir(root: str | os.PathLike[str]) -> Path:
    """The resolved root: ``not_found`` when it is missing or not a directory."""
    try:
        base = Path(os.fspath(root)).resolve()
        if base.is_dir():
            return base
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise _refuse("io") from exc
    raise _refuse("not_found")


def _bundle_dir(bundle: str | os.PathLike[str]) -> Path:
    """*bundle* as an absolute directory path with no symbolic link in it."""
    try:
        lexical = Path(os.path.abspath(os.fspath(bundle)))
        if lexical.resolve() != lexical:
            raise _refuse("unsafe_path")
        info = os.lstat(lexical)
    except FileNotFoundError as exc:
        raise _refuse("not_found") from exc
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise _refuse("io") from exc
    if not stat.S_ISDIR(info.st_mode):
        raise _refuse("not_found")
    return lexical


def _id_refusal(concept_id: object, *, allow_reserved: bool) -> OKFError | None:
    """The refusal of *concept_id* as an editable target, or ``None``."""
    reason = _id_problem(concept_id, allow_reserved=True)
    if reason is not None:
        return _refuse("bad_name", f"the concept id {reason}")
    parts = str(concept_id).split("/")
    if len(parts) - 1 > OKF_MAX_DEPTH:  # the loader does not enter deeper folders
        return _refuse("bad_name", "the concept id is nested too deeply")
    if not allow_reserved and _is_reserved(parts[-1]):
        return _refuse("reserved")
    return None


def _spelled_otherwise(path: Path) -> bool:
    """True when the existing *path* is stored under another spelling: a
    case-insensitive file system (Windows, macOS) finds ``alpha.md`` for
    ``Alpha.md``, and ``Path`` equality on Windows ignores case, so the lexical
    checks do not see it. A local copy of the skills helper (okf and skills never
    import each other)."""
    try:
        with os.scandir(path.parent) as entries:
            return not any(entry.name == path.name for entry in entries)
    except OSError:
        return False


def _target(
    base: Path,
    concept_id: str,
    *,
    allow_reserved: bool,
    other_spelling: str = "not_found",
) -> Path:
    """The checked ``<base>/<id>.md`` (it need not exist). An existing segment
    stored under another spelling is refused with *other_spelling*."""
    if (refusal := _id_refusal(concept_id, allow_reserved=allow_reserved)) is not None:
        raise refusal
    rel = f"{concept_id}.md"
    if (problem := _target_problem(base, rel)) is not None:
        raise _refuse("unsafe_path", f"the target {problem}")
    step = base
    for part in rel.split("/"):
        step = step / part
        if not os.path.lexists(step):
            break
        if _spelled_otherwise(step):
            raise _refuse(other_spelling)
    return base.joinpath(*rel.split("/"))


def _read_stored(path: Path) -> bytes:
    """The stored bytes of a regular file: ``not_found``, ``unsafe_path``,
    ``too_large`` or ``io``."""
    try:
        data = _fm.read_bytes(path, OKF_MAX_FILE_BYTES, regular_only=True)
    except FileNotFoundError as exc:
        raise _refuse("not_found") from exc
    except OSError as exc:
        code = "unsafe_path" if exc.errno in _NOT_REGULAR else "io"
        raise _refuse(code) from exc
    if len(data) > OKF_MAX_FILE_BYTES:
        raise _refuse("too_large")
    return data


def bundle_path(root: str | os.PathLike[str], name: str) -> Path:
    """The path of bundle *name* under *root* (it need not exist).

    Interface contract: *name* must already be its own
    ``core.fsm_library.safe_name`` (1 to 64 lower-case letters, digits, ``-`` or
    ``_``, no normalisation), else ``bad_name``; ``<root>/<name>`` may not be or
    pass through a symbolic link (``unsafe_path``). *root* must be a directory
    (``not_found``); it is resolved, so the returned path has no link in it and
    is what ``read_concept_file`` and the others take."""
    try:
        ok = isinstance(name, str) and safe_name(name) == name
    except LibraryError:
        ok = False
    if not ok:
        raise _refuse("bad_name")
    base = _root_dir(root)
    lexical = base / name
    try:
        found = resolve_within(base, name)
    except (OSError, RuntimeError, ValueError) as exc:
        raise _refuse("unsafe_path") from exc
    if found != lexical:
        raise _refuse("unsafe_path")
    return lexical


def list_bundles(
    root: str | os.PathLike[str], *, limit: int = OKF_MAX_BUNDLES_LISTED
) -> tuple[list[str], int]:
    """``(names, skipped)``: the bundle folders directly under *root*, sorted.

    Interface contract: a bundle is a real directory (not a symbolic link) whose
    name is its own safe name; dot entries and files are ignored; a symlinked
    directory, an unsafe name and every folder past *limit* are counted in
    ``skipped``. At most ``OKF_MAX_FILES`` entries of *root* are read. A missing
    root is ``not_found``, an unreadable one ``io``."""
    base = _root_dir(root)
    try:
        with os.scandir(base) as scan:
            entries = sorted(islice(scan, OKF_MAX_FILES), key=lambda e: e.name)
    except OSError as exc:
        raise _refuse("io") from exc
    names: list[str] = []
    skipped = 0
    for entry in entries:
        if entry.name.startswith("."):
            continue
        try:
            if entry.is_symlink():
                skipped += entry.is_dir()
                continue
            if not entry.is_dir(follow_symlinks=False):
                continue
            ok = safe_name(entry.name) == entry.name
        except LibraryError:
            ok = False
        except OSError:
            skipped += 1
            continue
        if not ok or len(names) >= limit:
            skipped += 1
            continue
        names.append(entry.name)
    return names, skipped


def create_bundle(root: str | os.PathLike[str], name: str) -> Path:
    """Create the empty bundle folder *name* under an existing *root* (one
    ``os.mkdir``, the umask applies) and return its path; ``exists`` when the
    name is taken by anything, the refusals of ``bundle_path`` otherwise."""
    path = bundle_path(root, name)
    with _LOCK:
        try:
            os.mkdir(path)
        except FileExistsError as exc:
            raise _refuse("exists") from exc
        except OSError as exc:
            raise _refuse("io") from exc
    return path


# DECISION plan-2026-12-03T061049-f6945fe6/D-002
# The editor's text is the STORED BYTES: do NOT read through `body_page`, `read_body`
# or `strip_unsafe_text`, do NOT normalise line ends or drop a BOM, and do NOT save
# through `write_bundle` or `_render_concept` (they re-dump the frontmatter). A save
# writes exactly `text.encode("utf-8")`, so an open then a save with no edit leaves
# the file byte-identical.
def read_concept_file(
    bundle: str | os.PathLike[str], concept_id: str
) -> dict[str, Any]:
    """The stored file of *concept_id* in *bundle*.

    Interface contract: returns ``{"text", "digest", "editable", "reason"}``:
    ``digest`` is the sha256 hex of the stored bytes (pass it back to save or
    delete), ``text`` those bytes decoded as strict UTF-8, ``editable`` True and
    ``reason`` ``None``; a reserved ``index`` or ``log`` file is read with
    ``editable`` False and reason ``reserved``, a file that is not UTF-8 with
    reason ``not UTF-8 text`` and ``text`` decoded with replacement characters
    for display only (a save of it is refused), a read-only file or folder with
    ``the file is read-only`` or ``the folder is read-only``. *bundle* is a
    directory path with no symbolic link in it (``bundle_path``). Refusals:
    ``bad_name``,
    ``unsafe_path`` (a link, a FIFO, a device, a directory), ``not_found``,
    ``too_large`` (over ``OKF_MAX_FILE_BYTES``), ``io``."""
    target = _target(_bundle_dir(bundle), concept_id, allow_reserved=True)
    data = _read_stored(target)
    reserved = _is_reserved(concept_id.split("/")[-1])
    reason = "reserved" if reserved else _write_blocked(target)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text, reason = data.decode("utf-8", "replace"), "not UTF-8 text"
    return {
        "text": text,
        "digest": _digest(data),
        "editable": reason is None,
        "reason": reason,
    }


def check_concept_text(concept_id: str, text: str) -> list[OKFIssue]:
    """The issues of *text* saved as *concept_id*; pure, no file system.

    Interface contract: never raises. The writer-side errors come first
    (``id-unsafe``, ``id-reserved``, ``file-too-large`` over ``OKF_MAX_FILE_BYTES``
    UTF-8 bytes, ``not-utf8`` for a lone surrogate), then the issues of
    ``parse_concept_text`` (the loader's own parse), then one ``control-chars``
    info when the text holds control or format characters other than line ends,
    tabs and a leading BOM (kept as written: they are flagged, never removed). A
    text over the byte cap is not parsed. A save is refused when any issue is an
    error."""
    issues: list[OKFIssue] = []
    cid = concept_id if isinstance(concept_id, str) else None

    def error(code: str, message: str) -> None:
        issues.append(OKFIssue(severity="error", code=code, message=message, id=cid))

    if not isinstance(text, str):
        error("not-text", "the text is not a string")
        return issues
    refusal = _id_refusal(concept_id, allow_reserved=False)
    if refusal is not None:
        reserved = refusal.details["code"] == "reserved"
        error("id-reserved" if reserved else "id-unsafe", str(refusal))
    size = len(text.encode("utf-8", "surrogatepass"))
    if size > OKF_MAX_FILE_BYTES:
        error("file-too-large", f"the text is {size} bytes, over {OKF_MAX_FILE_BYTES}")
        return issues
    if _fm.SURROGATE_RE.search(text):
        error("not-utf8", "the text holds a lone surrogate, which is not UTF-8")
    issues.extend(parse_concept_text(cid or "concept", text)[1])
    plain = text.removeprefix("\ufeff").replace("\r\n", "\n")
    if strip_unsafe_text(plain, multiline=True) != plain:
        issues.append(
            OKFIssue(
                severity="info",
                code="control-chars",
                message="the text holds control or format characters (kept as written)",
                id=cid,
            )
        )
    return issues


_ISSUE_CODES = {
    "id-unsafe": "bad_name",
    "id-reserved": "reserved",
    "file-too-large": "too_large",
    "not-utf8": "not_text",
    "not-text": "not_text",
}


def _checked_bytes(concept_id: str, text: str) -> bytes:
    """The bytes to write, or the refusal of the first error of the check."""
    errors = [i for i in check_concept_text(concept_id, text) if i.severity == "error"]
    if errors:
        code = _ISSUE_CODES.get(errors[0].code, "invalid")
        raise _refuse(code, issues=[i.model_dump() for i in errors])
    return text.encode("utf-8")


def _refuse_lookalike(base: Path, concept_id: str) -> None:
    """``exists`` when the first missing part of the path has a lookalike entry
    (``_id_key``: NFC, case folded, joiners removed) in its folder."""
    here = base
    for part in f"{concept_id}.md".split("/"):
        try:
            names = os.listdir(here)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise _refuse("io") from exc
        if part not in names:
            key = _id_key(part)
            if any(_id_key(name) == key for name in names):
                raise _refuse("exists")
            return
        here = here / part


def _make_parents(base: Path, target: Path) -> list[Path]:
    """Create the missing folders above *target*, top first; return them."""
    missing = []
    for parent in target.parents:
        if parent == base:
            break
        if os.path.islink(parent):  # a folder swapped for a link since `_target`
            raise _refuse("unsafe_path")
        if not os.path.lexists(parent):
            missing.append(parent)
    made: list[Path] = []
    try:
        for folder in reversed(missing):
            os.mkdir(folder)
            made.append(folder)
    except OSError:
        _remove_folders(made)
        raise
    return made


def _remove_folders(made: list[Path]) -> None:
    for folder in reversed(made):
        try:
            os.rmdir(folder)
        except OSError:
            break


def save_concept_file(
    bundle: str | os.PathLike[str],
    concept_id: str,
    text: str,
    *,
    expected_digest: str | None,
) -> str:
    """Write *text* as the file of *concept_id* in *bundle*; return its new digest.

    Interface contract: the file holds exactly ``text.encode("utf-8")``.
    ``expected_digest=None`` creates: exclusive (``os.link``), the umask decides
    the mode, missing folders are made (and removed again on a failure); an
    existing name, or a lookalike of an existing name in its folder, is
    ``exists``. A digest replaces: the stored file must be a regular UTF-8 file
    whose bytes hash to it (else ``conflict``, or ``not_text``) and that this
    process may write (else ``io``), and it keeps its permission bits. Under one
    module lock with the check. Refusals, the disk unchanged: the errors of ``check_concept_text`` (``bad_name``, ``reserved``,
    ``too_large``, ``not_text``, ``invalid`` with ``details["issues"]``),
    ``unsafe_path`` (a link anywhere below the bundle, a FIFO, a directory or a
    file where a folder goes), ``not_found`` (no bundle), ``conflict``, ``exists``,
    ``io`` (the temp file is removed). Residuals: another process writing between
    the check and the replace wins; a bundle at its load caps (``OKF_MAX_FILES``,
    ``OKF_MAX_TOTAL_BYTES``) may not load a new file."""
    base = _bundle_dir(bundle)
    if (refusal := _id_refusal(concept_id, allow_reserved=False)) is not None:
        raise refusal
    data = _checked_bytes(concept_id, text)
    with _LOCK:
        target = _target(
            base,
            concept_id,
            allow_reserved=False,
            other_spelling="exists" if expected_digest is None else "not_found",
        )
        if expected_digest is None:
            if os.path.lexists(target):
                raise _refuse("exists")
            _refuse_lookalike(base, concept_id)
            mode = _CREATE_MODE
        else:
            stored = _read_stored_for_change(target)
            if not isinstance(expected_digest, str) or (
                _digest(stored) != expected_digest
            ):
                raise _refuse("conflict")
            try:
                stored.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise _refuse("not_text") from exc
            mode = _kept_mode(target)
            if (blocked := _write_blocked(target)) is not None:
                raise _refuse("io", blocked)  # never renamed over a read-only file
        made: list[Path] = []
        try:
            made = _make_parents(base, target)
            _atomic_write(target, data, exclusive=expected_digest is None, mode=mode)
        except FileExistsError as exc:
            _remove_folders(made)
            raise _refuse("exists") from exc
        except OSError as exc:
            _remove_folders(made)
            raise _refuse("io") from exc
    return _digest(data)


def _read_stored_for_change(target: Path) -> bytes:
    """The stored bytes before a replace or delete: a file that vanished since it
    was read is a ``conflict``."""
    try:
        return _read_stored(target)
    except OKFError as exc:
        if exc.details.get("code") == "not_found":
            raise _refuse("conflict") from exc
        raise


def _write_blocked(target: Path) -> str | None:
    """Why the stored file *target* cannot be replaced in place, or ``None``: the
    rename needs the folder's write bit, and the file's own must count too."""
    if not os.access(target.parent, os.W_OK):
        return "the folder is read-only"
    return None if os.access(target, os.W_OK) else "the file is read-only"


def _kept_mode(target: Path) -> int:
    try:
        info = os.lstat(target)
    except FileNotFoundError as exc:
        raise _refuse("conflict") from exc
    except OSError as exc:
        raise _refuse("io") from exc
    if not stat.S_ISREG(info.st_mode):
        raise _refuse("unsafe_path")
    return stat.S_IMODE(info.st_mode)


def delete_concept_file(
    bundle: str | os.PathLike[str], concept_id: str, *, expected_digest: str
) -> None:
    """Delete the file of *concept_id* in *bundle* (one ``os.unlink``).

    Interface contract: the stored file must be a regular file whose bytes hash to
    *expected_digest* (``conflict`` otherwise, the file kept); never a directory or
    a link (``unsafe_path``), never ``index`` or ``log`` (``reserved``); a missing
    file is ``not_found``. Under one module lock with the check. Folders left
    empty are kept."""
    base = _bundle_dir(bundle)
    with _LOCK:
        target = _target(base, concept_id, allow_reserved=False)
        stored = _read_stored(target)
        if not isinstance(expected_digest, str) or _digest(stored) != expected_digest:
            raise _refuse("conflict")
        try:
            os.unlink(target)
        except FileNotFoundError as exc:
            raise _refuse("not_found") from exc
        except OSError as exc:
            raise _refuse("io") from exc
