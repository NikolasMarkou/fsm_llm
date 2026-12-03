"""
Byte-faithful editing of one file of an Agent Skill, for an editor such as the monitor.

A caller names a skill FOLDER directly under a root it controls and a path relative
to that folder (``SKILL.md`` or a resource such as ``scripts/extract.py``), never a
file path. Skills: ``skill_path``, ``create_skill``. One file: ``read_skill_file``
(the stored bytes as text, their digest and whether they may be edited),
``check_skill_file`` (the issues of an edited text), ``save_skill_file`` and
``delete_skill_file`` (both carry the digest of what was read).

SECURITY: nothing here runs, imports or shells out anything a skill folder holds
(the text is only read, checked and written). Every target passes
``security.resolve_within`` and must EQUAL its lexical path (no symbolic link below
the root, the skill folder included); a read opens with ``O_NOFOLLOW`` and refuses
what is not a regular file; a save writes only a text the loader would list: a
``SKILL.md`` that ``parse_skill_text`` accepts with no error and whose ``name`` is
its folder, a resource that is text (UTF-8, no NUL) on a path the loader lists. A
refusal raises ``SkillError`` with ``details["code"]`` in
``constants.FILE_EDIT_CODES`` and a fixed message that never names a path, and
leaves the disk as it was.
"""

from __future__ import annotations

# DECISION plan-2026-12-03T061049-f6945fe6/D-001
# Agent Skills support is no longer read-only: THIS module is the one writer of skill
# files (the monitor calls it). Do NOT add a second writer elsewhere, do NOT add a YAML
# dumper or a form editor (the text is written as typed, D-002), and do NOT import,
# run or shell out anything a skill folder holds (D-025 of plan 4c2042f3 binds this
# module too; the AST pin of tests/test_fsm_llm_agents/test_agent_skills.py scans it).
import errno
import hashlib
import os
import stat
import sys
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

from fsm_llm.constants import (
    FILE_EDIT_CODES,
    SKILL_MAX_DEPTH,
    SKILL_MAX_FILE_BYTES,
    SKILL_NAME_MAX_CHARS,
)
from fsm_llm.core.definitions import SkillError
from fsm_llm.frontmatter import SURROGATE_RE, read_bytes
from fsm_llm.security import resolve_within
from fsm_llm.text import strip_unsafe_text

from .catalog import (
    _NAME_RE,
    _SKILL_MD,
    _SKIPPED_NAMES,
    SkillIssue,
    SkillLimits,
    _candidates,
    _confined,
    _path_parts,
    _read_file,
    parse_skill_text,
)

__all__ = [
    "check_skill_file",
    "create_skill",
    "delete_skill_file",
    "read_skill_file",
    "save_skill_file",
    "skill_path",
]

_MESSAGES = {
    "bad_name": "the folder name or path is not allowed",
    "invalid": "the text does not load as this skill's SKILL.md",
    "unsafe_path": "the target is a link, a special file or not where it should be",
    "reserved": "names that differ from SKILL.md only by case are reserved",
    "too_large": "the file is over the size limit",
    "not_text": "the text is not UTF-8 text without NUL bytes",
    "exists": "a file or folder with that name exists, or an earlier skill folder declares the name",
    "not_found": "no such skill or file",
    "conflict": "the file changed since it was read",
    "io": "the file system refused the operation",
}
_NOT_REGULAR = (errno.ELOOP, errno.EINVAL, errno.ENXIO, errno.EISDIR, errno.ENOTDIR)
_ERROR_INVALID_NAME = 123  # the Windows error of a name with a reserved character
_CREATE_MODE = 0o666  # the umask decides, as for any file the user writes
_MAX_BYTES = SKILL_MAX_FILE_BYTES  # the default ``SkillLimits().max_file_bytes``
# view-only reasons of ``read_skill_file`` (D-016: a folder the loader follows is shown)
_LINKED = "the skill folder is a symbolic link"
_ROOT_SKILL = "the root folder is itself one skill"
_NOT_A_NAME = "the folder name is not a skill name"
_NO_SKILL = "the folder holds no SKILL.md, so it is no skill"
_TEMPLATE = (
    "---\n"
    "name: {folder}\n"
    "description: Describe what this skill does and when to use it.\n"
    "---\n"
    "\n"
    "# {folder}\n"
    "\n"
    "Write the instructions of this skill here.\n"
)
_LOCK = threading.Lock()  # one hold per check and act (D-004, at ``save_skill_file``)


def _refuse(code: str, message: str | None = None, **extra: Any) -> SkillError:
    if code not in FILE_EDIT_CODES:
        raise ValueError(f"unknown edit code: {code!r}")
    return SkillError(message or _MESSAGES[code], details={"code": code, **extra})


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_skill_name(folder: object) -> bool:
    return (
        isinstance(folder, str)
        and len(folder) <= SKILL_NAME_MAX_CHARS
        and _NAME_RE.fullmatch(folder) is not None
    )


def _root_dir(root: str | os.PathLike[str]) -> Path:
    """The resolved root: ``not_found`` when it is missing or not a directory."""
    try:
        base = Path(os.fspath(root)).resolve()
        if base.is_dir():
            return base
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise _refuse("io") from exc
    raise _refuse("not_found")


def _parts(path: object) -> tuple[str, ...]:
    """The segments of a path the loader lists (``SKILL.md`` or a resource)."""
    parts = _path_parts(path)
    if parts is None or any(part in _SKIPPED_NAMES for part in parts):
        raise _refuse("bad_name", "the path is not one the skill loader lists")
    if len(parts) - 1 > SKILL_MAX_DEPTH:
        raise _refuse("bad_name", "the path is nested too deeply")
    if parts[0].casefold() == "skill.md" and (len(parts) > 1 or parts[0] != _SKILL_MD):
        raise _refuse("reserved")  # a folder of that name would hide SKILL.md for good
    return parts


def _spelled_otherwise(path: Path) -> bool:
    """True when the existing *path* is stored under another spelling: a
    case-insensitive file system (Windows, macOS) finds ``readme.md`` for
    ``README.MD``, and ``Path`` equality on Windows ignores case, so the lexical
    checks do not see it. The loader lists the stored name, so that is the one name."""
    try:
        with os.scandir(path.parent) as entries:
            return not any(entry.name == path.name for entry in entries)
    except OSError:
        return False


def _invalid_name(exc: OSError) -> bool:
    """A name the file system cannot hold (Windows ``ERROR_INVALID_NAME``: ``<``,
    ``>``, ``:``, ``"``, ``|``, ``?``, ``*``): nothing of that name exists."""
    return getattr(exc, "winerror", None) == _ERROR_INVALID_NAME


def _target(
    directory: Path, parts: tuple[str, ...], *, other_spelling: str = "not_found"
) -> Path:
    """The checked ``<directory>/<parts>`` (it need not exist). An existing segment
    stored under another spelling is refused with *other_spelling*."""
    target = _confined(directory, parts)
    if target is None:
        raise _refuse("unsafe_path")
    step = directory
    for part in parts:
        step = step / part
        if not os.path.lexists(step):
            break
        if _spelled_otherwise(step):
            raise _refuse(other_spelling)
    try:
        for ancestor in target.parents:
            if ancestor == directory:
                break
            if os.path.lexists(ancestor) and not ancestor.is_dir():
                raise _refuse("unsafe_path")
        if target.is_dir():
            raise _refuse("unsafe_path")
    except OSError as exc:
        raise _refuse("io") from exc
    return target


def _read_stored(path: Path) -> bytes:
    """The stored bytes of a regular file: ``not_found``, ``unsafe_path``,
    ``too_large`` or ``io``."""
    try:
        data = read_bytes(path, _MAX_BYTES, regular_only=True)
    except FileNotFoundError as exc:
        raise _refuse("not_found") from exc
    except OSError as exc:
        raise _refuse("unsafe_path" if exc.errno in _NOT_REGULAR else "io") from exc
    if len(data) > _MAX_BYTES:
        raise _refuse("too_large")
    return data


def skill_path(root: str | os.PathLike[str], folder: str) -> Path:
    """The path of the editable skill folder *folder* under *root* (it need not exist).

    Interface contract: *folder* must be a skill name (``[a-z0-9]`` words joined by
    single hyphens, at most ``SKILL_NAME_MAX_CHARS``), else ``bad_name``; *root*
    must be a directory (``not_found``) that is not itself one skill (a root holding
    ``SKILL.md``: ``unsafe_path``); ``<root>/<folder>`` may not be a symbolic link
    (``unsafe_path``). The root is resolved, so the returned path has no link in it."""
    if not _is_skill_name(folder):
        raise _refuse("bad_name")
    base = _root_dir(root)
    if os.path.lexists(base / _SKILL_MD):
        raise _refuse("unsafe_path", "the root folder is itself one skill")
    lexical = base / folder
    try:
        found = resolve_within(base, folder)
    except (OSError, RuntimeError, ValueError) as exc:
        raise _refuse("unsafe_path") from exc
    if found != lexical:
        raise _refuse("unsafe_path")
    return lexical


def _claimed_earlier(base: Path, folder: str) -> bool:
    """True when a skill folder the loader reads before *folder* declares the name
    *folder*: the loader's duplicate rule would then skip this one. The loader's own
    ``_candidates``, ``_read_file`` and parse; a folder it cannot load claims nothing."""
    mine = base / folder
    for name, skill_dir in _candidates(base, SkillLimits(), []):
        if name >= folder:
            break
        if skill_dir == mine:  # a link to this folder loads it under the link's name
            continue
        try:
            data = _read_file(skill_dir, (_SKILL_MD,), _MAX_BYTES)
        except SkillError:
            continue
        skill, _ = parse_skill_text(data.decode("utf-8", "replace"), name)
        if skill is not None and skill.name == folder:
            return True
    return False


def create_skill(root: str | os.PathLike[str], folder: str) -> Path:
    """Create the skill folder *folder* under an existing *root* with a template
    ``SKILL.md`` (``name`` is the folder, a placeholder description) and return its
    path.

    Interface contract: one exclusive ``os.mkdir`` (the umask applies), then an
    exclusive create of ``SKILL.md``; the template loads with no error (a name
    holding ``claude`` or ``anthropic`` gets the loader's ``name-reserved``
    warning). ``exists`` when the name is taken by anything, or an earlier folder
    declares it; a failed file create removes the folder it made (``io``). The
    refusals of ``skill_path`` otherwise."""
    path = skill_path(root, folder)
    data = _TEMPLATE.format(folder=folder).encode("utf-8")
    with _LOCK:
        if _claimed_earlier(path.parent, folder):
            raise _refuse("exists")
        try:
            os.mkdir(path)
        except FileExistsError as exc:
            raise _refuse("exists") from exc
        except OSError as exc:
            raise _refuse("io") from exc
        try:
            _atomic_write(path / _SKILL_MD, data, exclusive=True, mode=_CREATE_MODE)
        except OSError as exc:
            with suppress(OSError):
                os.rmdir(path)
            raise _refuse("io") from exc
    return path


def _readable_dir(
    root: str | os.PathLike[str], folder: object
) -> tuple[Path, str | None]:
    """``(skill directory, view-only reason or None)`` as the loader finds it: a
    root holding ``SKILL.md`` is one skill (named by the root), a symlinked folder
    directly under the root is followed once (D-016: shown, never written)."""
    base = _root_dir(root)
    if os.path.lexists(base / _SKILL_MD):
        if folder != base.name:
            raise _refuse("not_found")
        return base, _ROOT_SKILL
    parts = _path_parts(folder)
    if parts is None or len(parts) != 1:
        raise _refuse("bad_name")
    lexical = base / parts[0]
    try:
        info = os.lstat(lexical)
        if stat.S_ISLNK(info.st_mode):
            resolved = lexical.resolve(strict=True)
            if resolved.is_dir():
                return resolved, _LINKED
            raise _refuse("not_found")
    except FileNotFoundError as exc:
        raise _refuse("not_found") from exc
    except OSError as exc:
        raise _refuse("not_found" if _invalid_name(exc) else "io") from exc
    except RuntimeError as exc:
        raise _refuse("io") from exc
    if not stat.S_ISDIR(info.st_mode) or _spelled_otherwise(lexical):
        raise _refuse("not_found")
    return lexical, None if _is_skill_name(folder) else _NOT_A_NAME


def _holds_skill_md(directory: Path) -> bool:
    """Whether *directory* holds a regular ``SKILL.md`` (a folder the loader reads)."""
    try:
        return stat.S_ISREG(os.lstat(directory / _SKILL_MD).st_mode)
    except OSError:
        return False


def _refuse_no_skill(directory: Path, parts: tuple[str, ...]) -> None:
    """``not_found`` for a resource of a folder that is no skill (D-016)."""
    if parts != (_SKILL_MD,) and not _holds_skill_md(directory):
        raise _refuse("not_found", _NO_SKILL)


def _write_blocked(target: Path) -> str | None:
    """Why the stored file *target* cannot be replaced in place, or ``None``: the
    rename needs the folder's write bit, and the file's own must count too."""
    if not os.access(target.parent, os.W_OK):
        return "the folder is read-only"
    return None if os.access(target, os.W_OK) else "the file is read-only"


def read_skill_file(
    root: str | os.PathLike[str], folder: str, path: str
) -> dict[str, Any]:
    """The stored file *path* (``SKILL.md`` or a resource) of skill *folder*.

    Interface contract: returns ``{"text", "digest", "editable", "reason"}``:
    ``digest`` is the sha256 hex of the stored bytes (pass it back to save or
    delete), ``text`` those bytes decoded as strict UTF-8, ``editable`` True and
    ``reason`` ``None``. View only, with the reason: a folder the loader follows but
    this module never writes (a symbolic link, the root that is one skill, a folder
    name that is not a skill name), a file or folder that is read-only, a file that
    is not UTF-8 (``text`` decoded with replacement characters, for display only), a
    resource holding a NUL byte. A resource of a folder holding no regular
    ``SKILL.md`` is ``not_found`` (no skill: the loader does not read it).
    Refusals: ``bad_name`` (a path the loader does not list: a dot segment, a
    backslash, ``..``, ``node_modules``, deeper than ``SKILL_MAX_DEPTH`` folders),
    ``reserved`` (a case variant of ``SKILL.md``), ``unsafe_path`` (a link inside
    the skill, a FIFO, a device, a directory), ``not_found``, ``too_large`` (over
    ``SKILL_MAX_FILE_BYTES``), ``io``."""
    directory, reason = _readable_dir(root, folder)
    parts = _parts(path)
    _refuse_no_skill(directory, parts)
    target = _target(directory, parts)
    data = _read_stored(target)
    reason = reason or _write_blocked(target)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text, reason = data.decode("utf-8", "replace"), reason or "not UTF-8 text"
    if parts != (_SKILL_MD,) and b"\0" in data:
        reason = reason or "binary (holds a NUL byte)"
    return {
        "text": text,
        "digest": _digest(data),
        "editable": reason is None,
        "reason": reason,
    }


def check_skill_file(
    folder: str,
    path: str,
    text: str,
    *,
    root: str | os.PathLike[str] | None = None,
) -> list[SkillIssue]:
    """The issues of *text* saved as *path* of skill *folder*; pure, no file system
    unless *root* is given.

    Interface contract: never raises. The writer-side errors come first
    (``folder-unsafe``, ``path-unsafe``, ``path-reserved``, ``file-too-large`` over
    ``SKILL_MAX_FILE_BYTES`` UTF-8 bytes, ``not-utf8`` for a lone surrogate,
    ``not-text`` for a NUL in a resource). For ``SKILL.md`` the issues of
    ``parse_skill_text`` follow (the loader's own parse); its ``name-missing`` and
    ``name-dir-mismatch`` warnings are errors here, because a saved ``SKILL.md``
    must declare its folder name. With *root*, a ``SKILL.md`` whose folder name an
    earlier folder of the loader declares gets the error ``name-claimed`` (the
    loader would skip this one as a duplicate). Then one ``control-chars`` info
    when the text holds control or format characters other than line ends, tabs
    and a leading BOM (kept as written). A text over the byte cap is not parsed.
    A save is refused when any issue is an error."""
    issues: list[SkillIssue] = []
    where = (
        f"{folder}/{path}"
        if isinstance(folder, str) and isinstance(path, str)
        else None
    )

    def error(code: str, message: str) -> None:
        issues.append(
            SkillIssue(severity="error", code=code, message=message, path=where)
        )

    if not isinstance(text, str):
        error("not-text", "the text is not a string")
        return issues
    if not _is_skill_name(folder):
        error("folder-unsafe", "the folder name is not a skill name")
    try:
        parts: tuple[str, ...] | None = _parts(path)
    except SkillError as refused:
        parts = None
        reserved = refused.details["code"] == "reserved"
        error("path-reserved" if reserved else "path-unsafe", str(refused))
    size = len(text.encode("utf-8", "surrogatepass"))
    if size > _MAX_BYTES:
        error("file-too-large", f"the text is {size} bytes, over {_MAX_BYTES}")
        return issues
    if SURROGATE_RE.search(text):
        error("not-utf8", "the text holds a lone surrogate, which is not UTF-8")
    if parts == (_SKILL_MD,):
        name = folder if isinstance(folder, str) else "skill"
        for issue in parse_skill_text(text, name)[1]:
            if issue.code in ("name-missing", "name-dir-mismatch"):
                issue = issue.model_copy(update={"severity": "error"})
            issues.append(issue)
        if root is not None and _is_skill_name(folder) and _claimed(root, folder):
            issues.append(_claim_issue(folder))
    elif "\0" in text:
        error("not-text", "the file holds a NUL byte; the skill reader refuses it")
    plain = text.removeprefix("\ufeff").replace("\r\n", "\n")
    if strip_unsafe_text(plain, multiline=True) != plain:
        issues.append(
            SkillIssue(
                severity="info",
                code="control-chars",
                message="the text holds control or format characters (kept as written)",
                path=where,
            )
        )
    return issues


def _claim_issue(folder: str) -> SkillIssue:
    return SkillIssue(
        severity="error",
        code="name-claimed",
        message="a skill folder the loader reads earlier declares this name",
        path=f"{folder}/{_SKILL_MD}",
    )


def _claimed(root: str | os.PathLike[str], folder: str) -> bool:
    try:
        return _claimed_earlier(_root_dir(root), folder)
    except (SkillError, OSError):
        return False


_ISSUE_CODES = {
    "folder-unsafe": "bad_name",
    "path-unsafe": "bad_name",
    "path-reserved": "reserved",
    "file-too-large": "too_large",
    "not-utf8": "not_text",
    "not-text": "not_text",
}


def _checked_bytes(folder: str, path: str, text: str) -> bytes:
    """The bytes to write, or the refusal of the first error of the check."""
    found = check_skill_file(folder, path, text)
    errors = [issue for issue in found if issue.severity == "error"]
    if errors:
        code = _ISSUE_CODES.get(errors[0].code, "invalid")
        raise _refuse(code, issues=[issue.model_dump() for issue in errors])
    return text.encode("utf-8")


def _editable_dir(root: str | os.PathLike[str], folder: str) -> Path:
    """The existing, real skill folder *folder* (``not_found`` when absent)."""
    path = skill_path(root, folder)
    try:
        info = os.lstat(path)
    except FileNotFoundError as exc:
        raise _refuse("not_found") from exc
    except OSError as exc:
        raise _refuse("io") from exc
    if not stat.S_ISDIR(info.st_mode) or _spelled_otherwise(path):
        raise _refuse("not_found")
    return path


# DECISION plan-2026-12-03T061049-f6945fe6/D-002
# The editor's text is the STORED BYTES: do NOT read through `read_body`,
# `read_resource` or `strip_unsafe_text` (they normalise and strip), do NOT normalise
# line ends or drop a BOM, and do NOT re-dump the frontmatter. A save writes exactly
# `text.encode("utf-8")`, so an open then a save with no edit leaves the file
# byte-identical, its permission bits (an execute bit) included.
# DECISION plan-2026-12-03T061049-f6945fe6/D-004
# ONE module lock (`_LOCK`) holds the digest check AND the write or unlink of every
# save, create and delete. Do NOT check under one hold and act under another, and do
# NOT add an overwrite flag: a create is exclusive (`os.link`) and a replace or a
# delete needs the digest of what was read. Another process can still write between
# the check and the replace: the named residual.
def save_skill_file(
    root: str | os.PathLike[str],
    folder: str,
    path: str,
    text: str,
    *,
    expected_digest: str | None,
) -> str:
    """Write *text* as file *path* of skill *folder*; return its new digest.

    Interface contract: the file holds exactly ``text.encode("utf-8")``.
    ``expected_digest=None`` creates: exclusive (``os.link``), the umask decides
    the mode, missing folders are made (and removed again on a failure); an
    existing name is ``exists``. A digest replaces: the stored file must be a
    regular text file (UTF-8, and no NUL in a resource) whose bytes hash to it
    (else ``conflict``, or ``not_text``), and it keeps its permission bits. A
    ``SKILL.md`` is also refused (``invalid``, the ``name-claimed`` issue) when a
    folder the loader reads earlier declares the same name; a read-only file or
    folder is ``io``; a resource of a folder with no ``SKILL.md`` is
    ``not_found``. The skill folder must exist (``create_skill``) and be editable
    (``skill_path``). Under one module lock with the check.
    Refusals, the disk unchanged: the errors of ``check_skill_file`` (``bad_name``,
    ``reserved``, ``too_large``, ``not_text``, ``invalid`` with
    ``details["issues"]``), ``unsafe_path``, ``not_found``, ``conflict``,
    ``exists``, ``io`` (the temp file is removed). Residuals: another process
    writing between the check and the replace wins; a skill at the loader's caps
    (``max_resources_per_skill``, ``max_skills``) may not list a new file."""
    directory = _editable_dir(root, folder)
    parts = _parts(path)
    data = _checked_bytes(folder, path, text)
    with _LOCK:
        _refuse_no_skill(directory, parts)
        target = _target(
            directory,
            parts,
            other_spelling="exists" if expected_digest is None else "not_found",
        )
        if parts == (_SKILL_MD,) and _claimed_earlier(directory.parent, folder):
            issue = _claim_issue(folder)
            raise _refuse("invalid", issue.message, issues=[issue.model_dump()])
        if expected_digest is None:
            if os.path.lexists(target):
                raise _refuse("exists")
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
            if parts != (_SKILL_MD,) and b"\0" in stored:
                raise _refuse("not_text")
            mode = _kept_mode(target)
            if (blocked := _write_blocked(target)) is not None:
                raise _refuse("io", blocked)  # never renamed over a read-only file
        made: list[Path] = []
        try:
            made = _make_parents(directory, target)
            _atomic_write(target, data, exclusive=expected_digest is None, mode=mode)
        except FileExistsError as exc:
            _remove_folders(made)
            raise _refuse("exists") from exc
        except OSError as exc:
            _remove_folders(made)
            raise _refuse("io") from exc
    return _digest(data)


def delete_skill_file(
    root: str | os.PathLike[str], folder: str, path: str, *, expected_digest: str
) -> None:
    """Delete resource *path* of skill *folder* (one ``os.unlink``).

    Interface contract: never ``SKILL.md`` or a case variant of it (``reserved``),
    never a directory or a link (``unsafe_path``); the stored file must be a
    regular file whose bytes hash to *expected_digest* (``conflict`` otherwise, the
    file kept); a missing file is ``not_found``. Under one module lock with the
    check. Folders left empty are kept."""
    directory = _editable_dir(root, folder)
    parts = _parts(path)
    if parts == (_SKILL_MD,):
        raise _refuse("reserved", "SKILL.md cannot be deleted")
    with _LOCK:
        _refuse_no_skill(directory, parts)
        target = _target(directory, parts)
        stored = _read_stored(target)
        if not isinstance(expected_digest, str) or _digest(stored) != expected_digest:
            raise _refuse("conflict")
        try:
            os.unlink(target)
        except FileNotFoundError as exc:
            raise _refuse("not_found") from exc
        except OSError as exc:
            raise _refuse("io") from exc


# --- Local file helpers (one copy per store, D-010 of plan d7719b03) ---
def _read_stored_for_change(target: Path) -> bytes:
    """The stored bytes before a replace: a file that vanished since it was read
    is a ``conflict``."""
    try:
        return _read_stored(target)
    except SkillError as exc:
        if exc.details.get("code") == "not_found":
            raise _refuse("conflict") from exc
        raise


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


def _make_parents(directory: Path, target: Path) -> list[Path]:
    """Create the missing folders above *target*, top first; return them."""
    missing = []
    for parent in target.parents:
        if parent == directory:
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


_TEMP_FLAGS = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_BINARY", 0)
)


def _atomic_write(path: Path, data: bytes, *, exclusive: bool, mode: int) -> None:
    """Write *data* to *path* through a dot-named temp file beside it (the loader
    skips dot entries); the temp file is removed on ANY failure.

    A local copy of the OKF writer's ``_atomic_write`` (skills may not import okf;
    D-010 of plan d7719b03: one copy per store, no shared helper). The temp file is
    created with *mode*, so on a create the umask applies; a replace sets the bits
    exactly, so the replaced file keeps them. Publishes with ``os.link`` when
    *exclusive* (``FileExistsError`` when *path* exists), else ``os.replace``.
    Ownership, extended attributes and other hardlinks of a replaced file are not
    kept. ``OSError`` on any failure."""
    tmp = path.parent / f".{uuid.uuid4().hex}.skill-tmp"
    fd = os.open(tmp, _TEMP_FLAGS, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            if not exclusive:  # after the write, which clears setuid and setgid
                if hasattr(os, "fchmod"):
                    os.fchmod(handle.fileno(), mode)
                else:  # Windows before 3.13: only the read-only bit exists there
                    os.chmod(tmp, mode)
            os.fsync(handle.fileno())
        if exclusive:
            os.link(tmp, path)
        else:
            _replace(tmp, path)
    finally:
        with suppress(OSError):  # gone after a successful rename
            os.unlink(tmp)


def _replace(tmp: Path, path: Path) -> None:
    # Windows only: while another writer's os.replace holds the same target, this one
    # raises PermissionError (WinError 5); retry with a short backoff (about 0.3 s in
    # all). POSIX never retries: there PermissionError is a real permission problem.
    # A local copy of the loop of `core.fsm_library._create` on purpose (plan
    # d7719b03, D-010: no shared atomic-save helper); the failure still ends as `io`.
    delays = iter(
        (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.05, 0.05, 0.05, 0.05, 0.05)
    )
    while True:
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            delay = next(delays, None) if sys.platform == "win32" else None
            if delay is None:
                raise
            time.sleep(delay)
