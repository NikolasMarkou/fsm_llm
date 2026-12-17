"""Reading and assembling the path sources of ``ExecutableRegistry`` (``ReadingMixin``): the
files of a path source are read and validated, a preset file binds its base from what the same
pass loaded, and the entries a snapshot serves are assembled, first source wins. A preset is
bound before the pass knows which entry the registry finally serves for its base id, and is
never rebuilt inside the pass: the residual layouts are listed in the docstring of ``registry``.

It holds the file reading (``_members``, ``_read_document``), the two phases of a pass
(``_in_rounds``: every item without ``extends`` first, then the presets in rounds), the snapshot
and its assembly (``_Snapshot``, ``_assemble``), and the methods ``load_sources``,
``_read_paths``, ``_build_file``, ``_staged_bases`` and ``_add_from_source``. The contract of
each method is in the docstring of ``registry``; the leaf ``_lock`` rule is anchored there and
binds these methods too.
"""

from __future__ import annotations

import builtins
import json
import os
import re
import stat
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

from fsm_llm.core.definitions.executable import (
    ExecutableEnvelope,
    adapter_label,
    is_envelope_1x,
)
from fsm_llm.core.names import NameCollisionError, NameRegistry
from fsm_llm.fileio import read_bytes
from fsm_llm.logging import logger
from fsm_llm.security import resolve_within

from .protocol import Executable, ExecutableCollisionError, ExecutableError

if TYPE_CHECKING:
    from .registry import ReloadReport

#: The largest document file the registry reads.
MAX_DOCUMENT_BYTES = 2 * 1024 * 1024

_MEMORY = "memory"
_VERSION = re.compile(r"^[0-9]+(\.[0-9]+)*$")


def _version_key(label: str) -> tuple[int, ...] | None:
    return (
        tuple(int(p) for p in label.split(".")) if _VERSION.fullmatch(label) else None
    )


_T = TypeVar("_T")


def _extends_of(data: object) -> str | None:
    """The base id a ``pattern`` document names in ``body.extends``, else ``None``."""
    if isinstance(data, Mapping) and adapter_label(data) == "pattern":
        body = data.get("body")
        if isinstance(body, Mapping) and isinstance(body.get("extends"), str):
            return str(body["extends"])
    return None


def _as_base(found: Any) -> ExecutableEnvelope | None:
    envelope = getattr(found, "envelope", None)
    return envelope if adapter_label(envelope) == "pattern" else None


def _in_rounds(
    items: Sequence[_T],
    base_of: Callable[[_T], str | None],
    has_base: Callable[[str], bool],
    attempt: Callable[[_T], str | None],
    fail: Callable[[_T, str], None],
) -> None:
    """Add every item in two phases: the items with no base first, then the presets in rounds.

    *base_of* gives the id an item extends (``None`` for a plain item; an item it raises on is
    a failed item, reported by class name only). *attempt* returns ``None`` when the item is
    settled (added, or refused and reported by *attempt* itself) and the problem text when it
    failed; *fail* records that problem. A preset whose base *has_base* does not hold yet is
    deferred; each round attempts the deferred presets in list order, so a chain resolves in
    any order. A round that settles nothing ends the loop: every preset still deferred has no
    base the pass can bind (a cycle, or no such item), each is attempted once for its own
    problem and only then reported as failed, so no one of them is ever offered as a base to
    another. Bounded: every round settles at least one item, else the loop ends.
    """
    deferred: list[tuple[_T, str]] = []
    for item in items:
        try:
            base = base_of(item)
        except Exception as error:
            fail(item, type(error).__name__)
            continue
        if base is None:
            problem = attempt(item)
            if problem is not None:
                fail(item, problem)
        else:
            deferred.append((item, base))
    while deferred:
        waiting: list[tuple[_T, str]] = []
        for item, base in deferred:
            if not has_base(base):
                waiting.append((item, base))
                continue
            problem = attempt(item)
            if problem is not None:
                fail(item, problem)
        if len(waiting) == len(deferred):
            problems = [(item, attempt(item)) for item, _ in waiting]
            for item, problem in problems:
                if problem is not None:
                    fail(item, problem)
            return
        deferred = waiting


class _Entry(NamedTuple):
    executable: Any
    source: str


class _Snapshot:
    """An immutable view: ``(id, version)`` to entry, plus the lookups derived from it."""

    __slots__ = ("by_template", "entries", "latest")

    def __init__(self, entries: dict[tuple[str, str], _Entry]) -> None:
        self.entries = entries
        best: dict[str, tuple[tuple[int, ...], Any]] = {}
        for (ident, version), entry in entries.items():
            key = _version_key(version) or ()
            if ident not in best or key > best[ident][0]:
                best[ident] = (key, entry.executable)
        self.latest = {ident: exe for ident, (_, exe) in best.items()}
        self.by_template = {
            e.executable.template_identity: e.executable for e in entries.values()
        }


def _assemble(
    candidates: Iterable[tuple[Any, str]],
) -> tuple[dict[tuple[str, str], _Entry], list[str]]:
    """First-wins entries over *candidates*, memory entries first, and the refusals (pure, no I/O)."""
    entries: dict[tuple[str, str], _Entry] = {}
    versions: dict[str, list[str]] = {}
    cased: dict[str, str] = {}
    held: set[str] = set()  # ids served from memory, closed to a file of any version
    refused: list[str] = []
    # DECISION plan-2026-11-24T043150-a555dcfe/D-031
    # A code-backed or registered entry (source `_MEMORY`) always precedes a file, whatever the
    # order of the candidates: a built-in registered after `from_paths` must not lose its id to a
    # user file of the same name. Do NOT sort path entries (their order is the registration order
    # of the paths) and do NOT rely on the caller to register built-ins first.
    ordered = sorted(candidates, key=lambda c: c[1] != _MEMORY)
    for executable, source in ordered:
        key = (executable.id, executable.version)
        if key in entries:
            refused.append(
                f"{key[0]!r} version {key[1]!r} from {source} is already served from "
                f"{entries[key].source}"
            )
            continue
        if cased.setdefault(key[0].casefold(), key[0]) != key[0]:
            refused.append(
                f"{key[0]!r} version {key[1]!r} from {source} differs only in case from "
                f"{cased[key[0].casefold()]!r}, which is already served"
            )
            continue
        known = versions.get(key[0], [])
        numeric = _version_key(key[1])
        if numeric is not None and any(_version_key(v) == numeric for v in known):
            refused.append(
                f"{key[0]!r} version {key[1]!r} from {source} equals a version already "
                "served as an integer dotted tuple"
            )
            continue
        if known and any(_version_key(v) is None for v in [*known, key[1]]):
            refused.append(
                f"{key[0]!r} version {key[1]!r} from {source}: a version label that is "
                "not an integer dotted tuple is allowed only as the sole version"
            )
            continue
        if source == _MEMORY:
            held.add(key[0])
        elif key[0] in held:
            refused.append(
                f"{key[0]!r} version {key[1]!r} from {source}: the id is served from "
                "memory (a built-in or an executable registered by code); a file never "
                "replaces it"
            )
            continue
        entries[key] = _Entry(executable, source)
        versions.setdefault(key[0], []).append(key[1])
    return entries, refused


def _read_document(target: Path) -> tuple[dict[str, Any] | None, str | None]:
    """The JSON object of one file, or the problem that stops it: ``(data, problem)``."""
    try:
        # the pattern of skills/catalog.py _read_file: a regular file, opened with no
        # final symlink and no block on a special file, read at most one byte past the bound
        if not stat.S_ISREG(os.lstat(target).st_mode):
            raise OSError("not a regular file")
        raw = read_bytes(target, MAX_DOCUMENT_BYTES)
        if len(raw) > MAX_DOCUMENT_BYTES:
            return None, f"larger than {MAX_DOCUMENT_BYTES} bytes"
        data = json.loads(raw.decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as error:
        return None, f"unreadable: {type(error).__name__}"
    if not isinstance(data, dict):
        return None, "a document is a JSON object"
    return data, None


def _members(path: Path) -> list[tuple[str, Path | None, str | None]]:
    """The files one path source contributes: ``(label, target, problem)``, no lock involved.

    A file is one member; a directory contributes its ``*.json`` files in sorted order, each
    confined by ``resolve_within``; a symlink or a member that is not a regular file (a FIFO, a
    socket, a device) is reported and skipped, never opened; a path that does not exist
    contributes nothing (its entries drop out).
    """
    if path.is_symlink():
        return [(str(path), None, "a symbolic link is skipped")]
    if path.is_file():
        return [(str(path), path, None)]
    if not path.is_dir():
        return []
    root = path.resolve()
    members: list[tuple[str, Path | None, str | None]] = []
    try:
        names = sorted(n for n in os.listdir(root) if n.lower().endswith(".json"))
    except OSError as error:
        # reported under the resolved root: the label `reload` matches its entries against
        return [(str(root), None, f"unreadable directory: {type(error).__name__}")]
    for name in names:
        label = str(root / name)
        if (root / name).is_symlink():
            members.append((label, None, "a symbolic link is skipped"))
        elif not _is_regular(root / name):
            # never opened: reading a FIFO or a device blocks the whole reload
            members.append((label, None, "a special file is skipped"))
        elif (target := resolve_within(root, name)) is None:
            members.append((label, None, "outside the directory"))
        else:
            members.append((label, target, None))
    return members


def _is_regular(path: Path) -> bool:
    """``False`` only for a member that exists and is not a regular file (an unreadable one is
    left to the read, which reports it)."""
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return True


class ReadingMixin:
    """Reading the path sources and the source factories of ``ExecutableRegistry``."""

    if TYPE_CHECKING:
        # Provided by ``ExecutableRegistry`` (declared for mypy only).
        _paths: tuple[Path, ...]
        _sources: NameRegistry[Callable[[], Iterable[Any]]]
        _lock: threading.Lock
        _load_lock: threading.RLock
        _snapshot: _Snapshot
        _called: set[str]

        def register(self, executable: Executable) -> Executable: ...

        def add_document(
            self,
            data: object,
            *,
            variables: Mapping[str, str] | None = None,
            resolver: Callable[[str, str], bool] | None = None,
        ) -> Executable: ...

        def _executable_of(
            self,
            data: object,
            variables: Mapping[str, str] | None = None,
            resolver: Callable[[str, str], bool] | None = None,
            bases: Callable[[str], ExecutableEnvelope | None] | None = None,
        ) -> Executable: ...

        def _base_envelope(self, id: str) -> ExecutableEnvelope | None: ...

        def _report(
            self, failed: Mapping[str, Sequence[str]], refused: Sequence[str]
        ) -> ReloadReport: ...

    def _staged_bases(
        self,
        staged: Mapping[str, Mapping[str, Any]],
        keep: AbstractSet[str],
        order: Sequence[str],
    ) -> Callable[[str], ExecutableEnvelope | None]:
        """The base lookup of one reload pass: the entry the registry would serve for an id.

        The candidates are what the pass staged (*staged*: casefolded id to label to
        executable, read live), the memory entries of the current snapshot and the kept entries
        of the files that FAILED HARD in this pass (*keep*, read live), in the order `reload`
        assembles them (memory first, then the files in FILE order, *order*); `_assemble`
        refuses what it refuses and `_Snapshot.latest` picks the greatest version, so the base
        is the entry that `get` would serve among those known when a preset is bound; a
        definition of the id that a later round stages, or the kept entry of a file that only
        fails at the stall, is not known then.
        """
        at = {label: i for i, label in enumerate(order)}
        held: dict[
            str, list[tuple[str, Any]]
        ] = {}  # casefolded id: (source, executable)
        for e in self._snapshot.entries.values():
            held.setdefault(e.executable.id.casefold(), []).append(
                (e.source, e.executable)
            )

        # DECISION plan-2026-12-01T194323-0bcc06f1/D-013
        # A base file that is present but fails HARD in this pass (half-saved JSON, a document
        # that does not validate) is still SERVED from its kept entry, so a preset built on it
        # must keep loading: the third source below is the kept entry of a label in `keep`.
        # `keep` holds only files that failed for their own reason: a preset that waits for a
        # base is not in it until `_in_rounds` gives up on every waiting preset at once, so the
        # kept entry of a WAITING file is never offered as a base (D-015: a provisional failure
        # that was later taken back lent a stale base, and a cycle of presets written over
        # plain files loaded). Do NOT add a provisional failure state or a retraction, do NOT
        # read a file entry of the previous snapshot for a label NOT in `keep` (a file removed or
        # replaced in this pass: the preset must follow the file as it is now, or fail when it
        # is gone), do NOT keep a second version ranking or a second first-wins rule next to
        # `_assemble` (a base the registry refuses, among the entries known when the dependent
        # is bound, is never the base: D-014), do NOT add a rebuild-until-stable loop (D-016
        # of plan 0bcc06f1: unprototyped, and the hold-back machinery it would resemble failed
        # in four review rounds; the residual layouts are documented and pinned), do NOT make a
        # preset wait on other files (the phases of `_in_rounds` replace the hold-back), and do
        # NOT take a second lock here: `reload` keeps the one atomic swap (D-059 of plan
        # ace7a8c8). A staged entry competes by FILE order, not by the round it loaded in.
        def lookup(ident: str) -> ExecutableEnvelope | None:
            fold = ident.casefold()
            pool = [(at[lab], e, lab) for lab, e in staged.get(fold, {}).items()]
            for source, e in held.get(fold, ()):
                owner = [
                    k for k in keep if source == k or source.startswith(k + os.sep)
                ]
                if source == _MEMORY:
                    pool.append((-1, e, source))
                elif owner:
                    pool.append((at[owner[0]], e, source))
            entries, _ = _assemble(
                [(e, source) for _, e, source in sorted(pool, key=lambda p: p[0])]
            )
            return _as_base(_Snapshot(entries).latest.get(ident))

        return lookup

    def load_sources(self) -> ReloadReport:
        """Call each not-yet-called source factory once and add what it returns.

        Concurrent calls are serialized by ``_load_lock`` (re-entrant, taken before ``_lock``
        and never the reverse): a second caller returns after the first one's factories ran,
        so the names it sees as called are registered."""
        self._sources.load_entry_points()
        failed: dict[str, list[str]] = {}
        refused: list[str] = []
        with self._load_lock:
            for name, factory in self._sources.items():
                with self._lock:
                    if name in self._called:
                        continue
                    self._called.add(name)
                try:
                    produced = list(factory())
                except Exception as error:
                    # The class name only: a factory's exception text may carry a secret.
                    failed[name] = [type(error).__name__]
                    continue
                self._add_batch(name, produced, failed, refused)
        for name, messages in failed.items():
            logger.warning(f"executable source {name!r}: {'; '.join(messages)}")
        return self._report(failed, refused)

    def _add_batch(
        self,
        name: str,
        produced: list[Any],
        failed: dict[str, list[str]],
        refused: list[str],
    ) -> None:
        """Add the items one source produced in the phases of ``_in_rounds``: the plain items,
        then the presets in rounds, each bound to what the registry holds for its base id.
        Every read of an item sits inside the per-item guard.
        """
        _in_rounds(
            produced,
            _extends_of,
            lambda ext: self._base_envelope(ext) is not None,
            lambda item: self._add_from_source(name, item, refused=refused),
            lambda item, problem: failed.setdefault(name, []).append(problem),
        )

    def _add_from_source(
        self,
        name: str,
        item: Any,
        *,
        refused: list[str],
    ) -> str | None:
        """Add one item a source produced: ``None`` when it was added or refused as a collision
        (reported in *refused*), else the problem text of a failure."""
        try:
            if isinstance(item, Mapping):
                self.add_document(item)
            else:
                self.register(item)
        except (ExecutableCollisionError, NameCollisionError) as error:
            refused.append(f"source {name!r}: {error}")
        except ExecutableError as error:
            return str(error)
        except Exception as error:
            # An adapter or an item that is not an engine error: the class only.
            return type(error).__name__
        return None

    def _read_paths(
        self,
    ) -> tuple[
        dict[str, Any], builtins.list[str], set[str], dict[str, builtins.list[str]]
    ]:
        """Read and validate every path source: ``(loaded, order, keep, failed)``."""
        loaded: dict[str, Any] = {}
        order: list[str] = []
        keep: set[str] = set()
        failed: dict[str, list[str]] = {}
        documents: list[tuple[str, dict[str, Any]]] = []
        for path in self._paths:
            for label, target, problem in _members(path):
                order.append(label)
                data = None
                if problem is None and target is not None:
                    data, problem = _read_document(target)
                if problem is not None:
                    failed[label] = [problem]
                    keep.add(label)
                elif data is not None:
                    documents.append((label, data))
        by_id: dict[str, dict[str, Any]] = {}  # the staged entries, by casefolded id
        bases = self._staged_bases(by_id, keep, order)

        def attempt(item: tuple[str, dict[str, Any]]) -> str | None:
            label, data = item
            problem = self._build_file(data, loaded, label, bases)
            if problem is None:
                by_id.setdefault(loaded[label].id.casefold(), {})[label] = loaded[label]
            return problem

        old = {str(d.get("id")).casefold() for _, d in documents if is_envelope_1x(d)}

        def fail(item: tuple[str, dict[str, Any]], problem: str) -> None:
            base = _extends_of(item[1])
            if base is not None and base.casefold() in old:
                problem += " (its base may be a 1.x document: convert that file first)"
            failed[item[0]] = [problem]
            keep.add(item[0])

        _in_rounds(
            documents,
            lambda item: _extends_of(item[1]),
            lambda ext: bases(ext) is not None,
            attempt,
            fail,
        )
        return loaded, order, keep, {k: failed[k] for k in order if k in failed}

    def _build_file(
        self,
        data: dict[str, Any],
        loaded: dict[str, Any],
        label: str,
        bases: Callable[[str], ExecutableEnvelope | None],
    ) -> str | None:
        try:
            loaded[label] = self._executable_of(data, bases=bases)
        except ExecutableError as error:
            return str(error)[:600]
        except Exception as error:
            return f"unusable: {type(error).__name__}"
        return None
