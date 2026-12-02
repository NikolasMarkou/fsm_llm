"""Reading and assembling the path sources of ``ExecutableRegistry`` (``ReadingMixin``): the
files of a path source are read and validated, a preset file binds its base from what the same
pass loaded, and the entries a snapshot serves are assembled, first source wins.

Layer ``engine`` (plan 0bcc06f1, step 12.1): split out of ``registry.py`` in a pure move (every
function and method body is unchanged, ``ast.dump`` equal) so the registry keeps its headroom
under the module size cap and the whole reading logic sits in one module. It holds the file
reading (``_members``, ``_read_document``), the round logic of a pass (``_in_rounds``), the
snapshot and its assembly (``_Snapshot``, ``_assemble``), and the methods ``load_sources``,
``_read_paths``, ``_build_file``, ``_staged_bases``, ``_awaits_base`` and ``_add_from_source``.
The contract of each method is in the docstring of ``registry``; the leaf ``_lock`` rule
(D-059 of plan ace7a8c8) is anchored there and binds these methods too.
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

from fsm_llm.core.definitions.executable import PatternEnvelope
from fsm_llm.core.names import NameRegistry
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
    if isinstance(data, Mapping) and data.get("kind") == "pattern":
        body = data.get("body")
        if isinstance(body, Mapping) and isinstance(body.get("extends"), str):
            return str(body["extends"])
    return None


def _as_base(found: Any) -> PatternEnvelope | None:
    envelope = getattr(found, "envelope", None)
    return envelope if isinstance(envelope, PatternEnvelope) else None


def _id_of(item: Any) -> object:
    """The id of an item a source produced: a document's ``id`` or an executable's ``id``."""
    return item.get("id") if isinstance(item, Mapping) else getattr(item, "id", None)


def _in_rounds(
    items: Sequence[_T],
    blocked: Callable[[_T], bool],
    attempt: Callable[[_T], str | None],
    fail: Callable[[_T, str], None],
    retract: Callable[[_T, str], None],
) -> None:
    """Attempt every item, holding back the *blocked* ones (a preset whose base is not there yet).

    *attempt* returns ``None`` when the item is settled (added, or refused and reported by
    *attempt* itself) and the problem text when it failed; *fail* records that problem, which
    stays visible to later attempts as a failed item. A held-back item is retried while a round
    got at least one more item through, so a chain in any order resolves. When no round
    progresses and items still wait (the waits form a cycle, or the base is no item at all), ONE
    waiting item is attempted at a time in list order, a failure recorded as it happens; at the
    first item that loads the failures of that scan are taken back (*retract*, they are retried)
    and the rounds resume, so the items that waited on it are no longer held back (D-013, D-014
    of plan 0bcc06f1). When the scan loads nothing each item has reported its own problem.
    Bounded: every round settles at least one item, else the loop ends.
    """
    pending: list[_T] = list(items)
    while pending:
        waiting: list[_T] = []
        progress = False
        for item in pending:
            if blocked(item):
                waiting.append(item)
                continue
            problem = attempt(item)
            if problem is None:
                progress = True
            else:
                fail(item, problem)
        if progress:
            pending = waiting
            continue
        scan: list[tuple[_T, str]] = []
        for index, item in enumerate(waiting):
            problem = attempt(item)
            if problem is None:
                for earlier, text in scan:
                    retract(earlier, text)
                pending = waiting[:index] + waiting[index + 1 :]
                break
            fail(item, problem)
            scan.append((item, problem))
        else:
            return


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
        entries[key] = _Entry(executable, source)
        versions.setdefault(key[0], []).append(key[1])
    return entries, refused


def _read_document(target: Path) -> tuple[dict[str, Any] | None, str | None]:
    """The JSON object of one file, or the problem that stops it: ``(data, problem)``."""
    try:
        if target.stat().st_size > MAX_DOCUMENT_BYTES:
            return None, f"larger than {MAX_DOCUMENT_BYTES} bytes"
        with target.open("rb") as handle:
            text = handle.read(MAX_DOCUMENT_BYTES + 1).decode("utf-8-sig")
        data = json.loads(text)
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
            bases: Callable[[str], PatternEnvelope | None] | None = None,
        ) -> Executable: ...

        def _base_envelope(self, id: str) -> PatternEnvelope | None: ...

        def _report(
            self, failed: Mapping[str, Sequence[str]], refused: Sequence[str]
        ) -> ReloadReport: ...

    def _staged_bases(
        self,
        staged: Mapping[str, Any],
        keep: AbstractSet[str],
        order: Sequence[str],
    ) -> Callable[[str], PatternEnvelope | None]:
        """The base lookup of one reload pass: the entry the registry would serve for an id.

        The candidates are what the pass staged (*staged*, label to executable, read live), the
        memory entries of the current snapshot and the kept entries of the files that FAILED in
        this pass (*keep*, read live), in the order `reload` assembles them (memory first, then
        the files in FILE order, *order*); `_assemble` refuses what it refuses and
        `_Snapshot.latest` picks the greatest version, so the base is the entry that `get` serves.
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
        # A base file that is present but fails in this pass (half-saved JSON) is still SERVED
        # from its kept entry, so a preset built on it must keep loading: the third source below
        # is the kept entry of a label in `keep`. Do NOT read a file entry of the previous
        # snapshot for a label NOT in `keep` (a file removed or replaced in this pass: the preset
        # must follow the file as it is now, or fail when it is gone), do NOT take a second lock
        # here and keep the one atomic swap of `reload` (D-059 of plan ace7a8c8). A staged
        # entry competes by FILE order, not by the round it loaded in (a preset loads a round
        # after a plain file): sort the candidates by file position and give them to
        # `_assemble`, whose first-wins rule and refusals (a collision, a label that is no
        # integer dotted tuple beside another version, a casing clash) are the ones `reload`
        # serves by. Do NOT keep a second version ranking or a second first-wins rule next to
        # `_assemble` (a base the registry refuses is never the base: D-014 of this plan), and do NOT try
        # every waiting file in one go when the waits stall (`_in_rounds` takes one at a time).
        def lookup(ident: str) -> PatternEnvelope | None:
            fold = ident.casefold()
            pool = [
                (at[lab], e, lab)
                for lab, e in staged.items()
                if e.id.casefold() == fold
            ]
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
        """Call each not-yet-called source factory once and add what it returns."""
        self._sources.load_entry_points()
        failed: dict[str, list[str]] = {}
        refused: list[str] = []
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
        """Add the items one source produced, in the rounds of ``_in_rounds`` (a preset waits for
        its base, and for every item of the batch that defines the base id, D-014)."""
        settled: set[int] = set()  # the items of this batch that were added or failed

        def attempt(item: Any) -> str | None:
            problem = self._add_from_source(name, item, refused=refused)
            if problem is None:
                settled.add(id(item))
            return problem

        def fail(item: Any, problem: str) -> None:
            settled.add(id(item))
            failed.setdefault(name, []).append(problem)

        def retract(item: Any, problem: str) -> None:
            settled.discard(id(item))
            failed[name].remove(problem)
            if not failed[name]:
                del failed[name]

        def unsettled(ext: str, item: Any) -> bool:
            return any(
                other is not item and id(other) not in settled and _id_of(other) == ext
                for other in produced
            )

        _in_rounds(
            produced,
            lambda item: self._awaits_base(item, unsettled),
            attempt,
            fail,
            retract,
        )

    def _awaits_base(self, item: Any, unsettled: Callable[[str, Any], bool]) -> bool:
        """A preset document whose base this registry does not hold yet, or one that another
        item of the batch (*unsettled* says which) defines and has not added: it may hold the
        greatest version of the base id, which the registry then serves (D-013, D-014)."""
        ext = _extends_of(item)
        return ext is not None and (
            self._base_envelope(ext) is None or unsettled(ext, item)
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
        except ExecutableCollisionError as error:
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
        bases = self._staged_bases(loaded, keep, order)

        defined: dict[str, list[str]] = {}
        for lab, doc in documents:
            defined.setdefault(str(doc.get("id")), []).append(lab)

        def awaits(item: tuple[str, dict[str, Any]]) -> bool:
            # D-013: wait while ANY other file of this pass that defines the base id is neither
            # loaded nor failed (any file position, any version: it may hold the greatest one)
            ext = _extends_of(item[1])
            return ext is not None and any(
                lab != item[0] and lab not in loaded and lab not in failed
                for lab in defined.get(ext, ())
            )

        def attempt(item: tuple[str, dict[str, Any]]) -> str | None:
            label, data = item
            return self._build_file(data, loaded, label, bases)

        def fail(item: tuple[str, dict[str, Any]], problem: str) -> None:
            failed[item[0]] = [problem]
            keep.add(item[0])

        def retract(item: tuple[str, dict[str, Any]], problem: str) -> None:
            del failed[item[0]]
            keep.discard(item[0])

        _in_rounds(documents, awaits, attempt, fail, retract)
        return loaded, order, keep, {k: failed[k] for k in order if k in failed}

    def _build_file(
        self,
        data: dict[str, Any],
        loaded: dict[str, Any],
        label: str,
        bases: Callable[[str], PatternEnvelope | None],
    ) -> str | None:
        try:
            loaded[label] = self._executable_of(data, bases=bases)
        except ExecutableError as error:
            return str(error)[:600]
        except Exception as error:
            return f"unusable: {type(error).__name__}"
        return None
