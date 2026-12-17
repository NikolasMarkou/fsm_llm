"""
The file reads and atomic file writes shared by the stores, editors and libraries.

A kernel module: standard library only, imports nothing of the package. What a site
does differently (file mode, exclusive create, symlinks, size cap) is an argument;
what a failure means to a caller (a refusal code, a corrupt log) stays at the site.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import stat
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import IO, Any, BinaryIO

__all__ = ["atomic_write", "open_bytes", "read_bytes", "replace_with_retry"]

_AnyPath = str | os.PathLike[str]

_TEMP_FLAGS = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_BINARY", 0)
)
# About 0.3 s in all.
_RETRY_DELAYS_SECONDS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032) + (0.05,) * 5


# DECISION plan-2026-12-03T061049-f6945fe6/D-011
# `regular_only` is opt-in: do NOT make it the default (the loaders read a FIFO as empty and
# skip nothing more, a pinned behaviour), and do NOT replace the `fstat` of the open handle by an
# `is_file()` test before the open (a check, then a use). An editor reads with it, because a
# FIFO read as empty would be REPLACED by a regular file on the next save, and a store reads
# with it, because a plain `open` of a FIFO blocks until a writer comes.
def open_bytes(
    path: _AnyPath, *, regular_only: bool = False, follow_symlinks: bool = False
) -> BinaryIO:
    """Open *path* for reading bytes; the open never blocks on a FIFO.

    Interface contract: the caller closes the handle. Raises ``OSError``: for a missing or
    unreadable file, for a directory (``IsADirectoryError`` on POSIX), for a final symlink
    unless ``follow_symlinks``, and with ``regular_only`` for anything else the open
    handle's ``fstat`` does not call a regular file (``EINVAL``, "not a regular file").
    Without ``regular_only`` a FIFO reads as empty. Where the platform has no
    ``O_NOFOLLOW`` (Windows), the link is refused after the open instead: the name must
    not be a symlink and must still be the file the handle holds (``ELOOP``), so a link
    swapped in after the caller's checks is refused there too."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if not follow_symlinks:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    opened = False
    try:
        held = os.fstat(fd)
        if stat.S_ISDIR(held.st_mode):  # before `fdopen`, which would not close `fd`
            raise IsADirectoryError(
                errno.EISDIR, os.strerror(errno.EISDIR), os.fspath(path)
            )
        if not follow_symlinks and not hasattr(os, "O_NOFOLLOW"):
            named = os.lstat(path)
            if stat.S_ISLNK(named.st_mode) or (
                named.st_ino and held.st_ino and not os.path.samestat(named, held)
            ):
                raise OSError(errno.ELOOP, "not the file that was opened", str(path))
        if regular_only and not stat.S_ISREG(held.st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        handle = os.fdopen(fd, "rb")
        opened = True
        return handle
    finally:
        if not opened:
            os.close(fd)


def read_bytes(
    path: _AnyPath,
    limit: int | None,
    *,
    regular_only: bool = False,
    follow_symlinks: bool = False,
) -> bytes:
    """Read at most ``limit + 1`` bytes of *path* (all of it for ``limit=None``).

    The extra byte lets the caller tell a file over its cap. Opening, the two flags and
    the errors are those of ``open_bytes``."""
    with open_bytes(
        path, regular_only=regular_only, follow_symlinks=follow_symlinks
    ) as handle:
        return handle.read(-1 if limit is None else limit + 1)


def replace_with_retry(src: _AnyPath, dst: _AnyPath) -> None:
    """``os.replace(src, dst)``, waited for on Windows while the target is held.

    There, another writer's ``os.replace`` of the same target makes this one raise
    ``PermissionError`` (WinError 5) for a moment; it is retried with a short backoff and
    then raised. Elsewhere a ``PermissionError`` is a real permission problem and is
    raised at once."""
    delays = iter(_RETRY_DELAYS_SECONDS)
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            delay = next(delays, None) if sys.platform == "win32" else None
            if delay is None:
                raise
            time.sleep(delay)


# DECISION plan-2026-12-16T173330-d2ba974a/D-007
# The one temp-file, fsync and publish body of `src` (the maintainer decision the earlier
# copies asked for, D-006). Do NOT write a local copy or a local retry loop at a save site:
# three copies had drifted without the Windows retry. Do NOT unify what the sites differ in
# (`mode`, `chmod`, `exclusive`, the temp name, `newline`): a create with `exclusive` is
# `os.link`, never `os.replace` after an `exists()` check, and `mkstemp` (0600) is wrong for
# a file that follows the umask. Do NOT move the blob writer of the event log here
# (write-if-absent with a winner check, 21e6f00d/D-011).
def atomic_write(
    path: _AnyPath,
    data: str | bytes | Callable[[IO[Any]], object],
    *,
    mode: int | None = None,
    chmod: int | None = None,
    exclusive: bool = False,
    temp_prefix: str = ".",
    temp_suffix: str = ".tmp",
    newline: str | None = None,
) -> None:
    """Write *data* to a temp file beside *path*, fsync it and publish it as *path*.

    Interface contract:
        - *data*: ``bytes`` are written as they are; a ``str``, or what a callable writes
          to the handle it is given, as UTF-8 text with *newline* as for ``open``.
        - *mode* ``None``: the temp file is a ``mkstemp`` file (0600). With a *mode* it is
          ``<temp_prefix><random hex><temp_suffix>``, created exclusively, never through
          a link, with *mode* and the umask.
        - *chmod*: permission bits set exactly, after the write (which clears setuid) and
          before the fsync; a replace passes the bits of the file it replaces.
        - Published with ``replace_with_retry``, or with ``os.link`` when *exclusive*
          (``FileExistsError`` when *path* exists, which is then left as it was).
        - The parent must exist. The temp file is removed on ANY failure, and every
          exception is raised as it came; *path* is then as it was. The directory entry
          is not fsynced."""
    parent = os.path.dirname(os.fspath(path)) or "."
    if mode is None:
        # The same directory: a replace across file systems raises EXDEV.
        fd, tmp = tempfile.mkstemp(dir=parent, suffix=temp_suffix)
    else:
        tmp = os.path.join(parent, f"{temp_prefix}{uuid.uuid4().hex}{temp_suffix}")
        fd = os.open(tmp, _TEMP_FLAGS, mode)
    try:
        opened: IO[Any] = (
            os.fdopen(fd, "wb")
            if isinstance(data, bytes)
            else os.fdopen(fd, "w", encoding="utf-8", newline=newline)
        )
        with opened as handle:
            if callable(data):
                data(handle)
            else:
                handle.write(data)
            handle.flush()
            if chmod is not None:
                if hasattr(os, "fchmod"):
                    os.fchmod(handle.fileno(), chmod)
                else:  # Windows before 3.13: only the read-only bit exists there
                    os.chmod(tmp, chmod)
            os.fsync(handle.fileno())
        if exclusive:
            os.link(tmp, path)
        else:
            replace_with_retry(tmp, path)
    finally:
        # DECISION plan-2026-07-18T162030-a02151fe/D-011 [STALE]
        # Do NOT "simplify" this to `except OSError: ... raise`: that leaks the temp file on
        # every other exit (a TypeError out of `json.dump`, KeyboardInterrupt). Do NOT use
        # `except BaseException:` either.
        with suppress(OSError):  # gone after a successful replace
            os.unlink(tmp)


# --- The rules of the two file editors (`okf.editing`, `skills.editing`) ---
#
# Interface contract of all of them: `refuse(code, message=None)` is the editor's own and
# returns the exception to raise (its class, its message table), never an `OSError`. None
# takes a lock: the editor holds its own over the digest check AND the write or unlink.

_Refuse = Callable[..., Exception]
_NOT_REGULAR = (errno.ELOOP, errno.EINVAL, errno.ENXIO, errno.EISDIR, errno.ENOTDIR)


def _digest(data: bytes) -> str:
    """The sha256 hex of the stored bytes: what a save or a delete must carry."""
    return hashlib.sha256(data).hexdigest()


def _root_dir(root: _AnyPath, refuse: _Refuse) -> Path:
    """The resolved root: ``not_found`` when it is missing or not a directory."""
    try:
        base = Path(os.fspath(root)).resolve()
        if base.is_dir():
            return base
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise refuse("io") from exc
    raise refuse("not_found")


def _unlinked_child(
    base: Path, name: str, resolve: Callable[[Path, str], Path | None], refuse: _Refuse
) -> Path:
    """``base / name`` when *resolve* (``security.resolve_within``) gives back that very
    path: a link, or anything it cannot confine to *base*, is ``unsafe_path``."""
    lexical = base / name
    try:
        found = resolve(base, name)
    except (OSError, RuntimeError, ValueError) as exc:
        raise refuse("unsafe_path") from exc
    if found != lexical:
        raise refuse("unsafe_path")
    return lexical


def _spelled_otherwise(path: Path) -> bool:
    """True when the existing *path* is stored under another spelling: a
    case-insensitive file system (Windows, macOS) finds ``readme.md`` for
    ``README.MD``, and ``Path`` equality on Windows ignores case, so the lexical
    checks do not see it. The loaders list the stored name, so that is the one name."""
    try:
        with os.scandir(path.parent) as entries:
            return not any(entry.name == path.name for entry in entries)
    except OSError:
        return False


def _refuse_other_spelling(
    base: Path, parts: Sequence[str], code: str, refuse: _Refuse
) -> None:
    """Refuse with *code* when an existing part of ``base/<parts>`` is stored under
    another spelling; the walk ends at the first part that does not exist."""
    step = base
    for part in parts:
        step = step / part
        if not os.path.lexists(step):
            return
        if _spelled_otherwise(step):
            raise refuse(code)


def _read_stored(
    path: Path, cap: int, refuse: _Refuse, *, missing: str = "not_found"
) -> bytes:
    """The stored bytes of a regular file of at most *cap* bytes: *missing* for no file,
    else ``unsafe_path``, ``too_large`` or ``io``. A read before a replace passes
    ``missing="conflict"``: the file vanished since it was opened."""
    try:
        data = read_bytes(path, cap, regular_only=True)
    except FileNotFoundError as exc:
        raise refuse(missing) from exc
    except OSError as exc:
        raise refuse("unsafe_path" if exc.errno in _NOT_REGULAR else "io") from exc
    if len(data) > cap:
        raise refuse("too_large")
    return data


def _read_for_editor(
    target: Path,
    cap: int,
    refuse: _Refuse,
    *,
    view_only: str | None,
    nul_is_text: bool,
) -> dict[str, Any]:
    """``{"text", "digest", "editable", "reason"}`` of *target*; the reason is the first
    of: *view_only*, read-only, not UTF-8, a NUL unless *nul_is_text*."""
    data = _read_stored(target, cap, refuse)
    reason = view_only or _write_blocked(target)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text, reason = data.decode("utf-8", "replace"), reason or "not UTF-8 text"
    if not nul_is_text and b"\0" in data:
        reason = reason or "binary (holds a NUL byte)"
    return {
        "text": text,
        "digest": _digest(data),
        "editable": reason is None,
        "reason": reason,
    }


def _check_text(
    text: str,
    cap: int,
    add: Callable[[str, str, str], None],
    content: Callable[[], None],
    *,
    surrogate: re.Pattern[str],
    strip: Callable[..., str],
) -> None:
    """The byte cap (over it nothing more runs), a lone surrogate, the caller's own
    *content* checks, then control characters; ``add(severity, code, message)``."""
    size = len(text.encode("utf-8", "surrogatepass"))
    if size > cap:
        add("error", "file-too-large", f"the text is {size} bytes, over {cap}")
        return
    if surrogate.search(text):
        add("error", "not-utf8", "the text holds a lone surrogate, which is not UTF-8")
    content()
    plain = text.removeprefix("\ufeff").replace("\r\n", "\n")
    if strip(plain, multiline=True) != plain:
        add(
            "info",
            "control-chars",
            "the text holds control or format characters (kept as written)",
        )


def _checked_bytes(
    text: str, issues: Sequence[Any], codes: Mapping[str, str], refuse: _Refuse
) -> bytes:
    """The bytes of *text*, or the refusal of the first error of its *issues*."""
    errors = [issue for issue in issues if issue.severity == "error"]
    if errors:
        code = codes.get(errors[0].code, "invalid")
        raise refuse(code, issues=[issue.model_dump() for issue in errors])
    return text.encode("utf-8")


def _write_blocked(target: Path) -> str | None:
    """Why the stored file *target* cannot be replaced in place, or ``None``: the
    rename needs the folder's write bit, and the file's own must count too."""
    if not os.access(target.parent, os.W_OK):
        return "the folder is read-only"
    return None if os.access(target, os.W_OK) else "the file is read-only"


def _replaceable_mode(
    target: Path,
    stored: bytes,
    expected_digest: object,
    refuse: _Refuse,
    *,
    nul_is_text: bool,
) -> int:
    """The permission bits a replace of *target* keeps, or the first refusal, in this
    order: ``conflict`` (*stored* does not hash to *expected_digest*), ``not_text``
    (not UTF-8, or a NUL unless *nul_is_text*), ``conflict`` (the file is gone),
    ``io`` (no lstat), ``unsafe_path`` (no regular file any more), ``io`` with the
    reason (read-only: never renamed over)."""
    if not isinstance(expected_digest, str) or _digest(stored) != expected_digest:
        raise refuse("conflict")
    try:
        stored.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise refuse("not_text") from exc
    if not nul_is_text and b"\0" in stored:
        raise refuse("not_text")
    try:
        info = os.lstat(target)
    except FileNotFoundError as exc:
        raise refuse("conflict") from exc
    except OSError as exc:
        raise refuse("io") from exc
    if not stat.S_ISREG(info.st_mode):
        raise refuse("unsafe_path")
    if (blocked := _write_blocked(target)) is not None:
        raise refuse("io", blocked)
    return stat.S_IMODE(info.st_mode)


def _make_parents(base: Path, target: Path, refuse: _Refuse) -> list[Path]:
    """Create the missing folders between *base* and *target*, top first; return them.
    A failure removes the ones already made and is raised as it came."""
    missing = []
    for parent in target.parents:
        if parent == base:
            break
        if os.path.islink(parent):  # a folder swapped for a link since the path check
            raise refuse("unsafe_path")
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


def _write_in_folders(
    base: Path, target: Path, write: Callable[[], None], refuse: _Refuse
) -> None:
    """Run *write* (the atomic write of *target*) with its missing folders made; on an
    ``OSError`` they are removed again and it is ``exists`` or ``io``."""
    made: list[Path] = []
    try:
        made = _make_parents(base, target, refuse)
        write()
    except FileExistsError as exc:
        _remove_folders(made)
        raise refuse("exists") from exc
    except OSError as exc:
        _remove_folders(made)
        raise refuse("io") from exc


def _save_stored(
    base: Path,
    target: Path,
    data: bytes,
    expected_digest: str | None,
    refuse: _Refuse,
    *,
    read: Callable[[Path], bytes],
    lookalike: Callable[[], None],
    write: Callable[[bool, int], None],
    create_mode: int,
    nul_is_text: bool,
) -> str:
    """Create (``expected_digest=None``: ``exists`` when taken or *lookalike* refuses) or
    replace *target* through ``write(exclusive, mode)``; return the digest of *data*."""
    create = expected_digest is None
    if create:
        if os.path.lexists(target):
            raise refuse("exists")
        lookalike()
        mode = create_mode
    else:
        mode = _replaceable_mode(
            target, read(target), expected_digest, refuse, nul_is_text=nul_is_text
        )
    _write_in_folders(base, target, lambda: write(create, mode), refuse)
    return _digest(data)


def _delete_stored(
    target: Path, expected_digest: object, cap: int, refuse: _Refuse
) -> None:
    """Unlink *target* if its stored bytes hash to *expected_digest*, else ``conflict``
    with the file kept; the refusals of ``_read_stored`` before that."""
    stored = _read_stored(target, cap, refuse)
    if not isinstance(expected_digest, str) or _digest(stored) != expected_digest:
        raise refuse("conflict")
    try:
        os.unlink(target)
    except FileNotFoundError as exc:
        raise refuse("not_found") from exc
    except OSError as exc:
        raise refuse("io") from exc
