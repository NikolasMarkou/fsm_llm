"""``ExecutableRegistry``: serve executables by id, reload atomically, retain templates only.

The registry holds the DOCUMENTS and code-backed executables of a process and hands out
executables by ``(id, version)``, by template identity and through weighted aliases (roadmap
E2.1, E2.2; plan ace7a8c8 D-059). It never holds an instance.

Interface contract:

- ``ExecutableRegistry(paths=(), *, kinds=None, sources=None,
  max_retained_templates=MAX_RETAINED_TEMPLATES)``; ``from_paths(paths, **kw)`` also reloads
  once. ``kinds`` and ``sources`` default to the ``EXECUTABLE_KINDS`` and ``EXECUTABLE_SOURCES``
  namespaces.
- ``add_document(data, *, variables=None, resolver=None) -> Executable``: core
  ``load_executable`` (a ``pattern`` document with no ``resolver`` resolves its handler and
  generator names through the ``HANDLERS`` and ``GENERATORS`` namespaces, D-013 of plan a555dcfe);
  an invalid document raises ``ExecutableError`` carrying every error,
  a duplicate ``(id, version)`` raises ``ExecutableCollisionError``. ``register(executable)``
  adds a code-backed entry under the same collision rule.
- ``load_sources() -> ReloadReport``: calls each factory of the sources namespace that this
  registry has not called yet, once; a factory returns an iterable of executables or envelope
  documents; a failing factory or item is reported, never raised.
- ``reload() -> ReloadReport``: re-reads the path sources. A file that fails keeps its previous
  entries (reported), a file that is gone drops out, memory entries stay, the first source in
  registration order wins a duplicate ``(id, version)`` (reported). A preset file (``extends``)
  binds its base from what the SAME pass loaded, from the memory entries and from the kept entry
  of a base file that FAILED in the pass (D-013 of plan 0bcc06f1), never from a file entry of the
  previous snapshot for a file that was removed or replaced, and a preset read before its base is
  retried after it, so no file order is needed. A directory member that is not a regular file is reported and not read.
- ``source_of(id) -> str | None``: the file label that serves *id* (``None`` for a registered or
  code-backed entry, so ``None`` and a missing id are not told apart: ask ``get`` first).
- ``get(id, version=None)`` (greatest version by integer tuple; an unparseable label only as the
  sole version of its id), ``get_by_template(identity)``, ``list(kind=None, capability=None,
  launchable=None)`` (sorted by id and version; ``launchable`` is false when ``requires.callables``
  is non-empty): ``ExecutableNotFoundError`` / ``ExecutableEvictedError`` on a miss.
- ``resolve_target(target_id, *, conversation_id=None) -> ResolvedTarget | None``: the
  ``TargetResolver`` of the ``call`` kind (``engine.kinds.targets``, plan baa37f40 D-021): the
  greatest version of *target_id* instantiated with no variables, answered as its
  ``FSMDefinition`` and both identities when the instance is an FSM body (kinds ``fsm``,
  ``strategy``, ``procedure``) and, for a ``strategy``, its declared ``results`` as the target's own
  output map (``ResolvedTarget.returns``, D-030 of plan baa37f40); ``None`` for a miss, a body
  that does not instantiate, a code-backed kind (``pattern``) and, whatever its kind, an executable
  whose ``requires.handlers`` is non-empty unless it is a built-in strategy with a host ``setup`` (a frame runs no
  handler; plan a555dcfe D-010, D-014). Never raises for a miss, never loads a module
  by the id and keeps no instance.
- ``resolve_delegated(target_id, *, launcher, context=None, input_keys=(), max_steps=None) ->
  DelegatedTarget | None`` (plan baa37f40 phase K7, D-049): the delegated twin, for the kinds
  ``pattern`` and ``workflow`` (plan 7d9c0955 D-010; a workflow is never a frame). ``None`` (the one answer a caller maps to
  ``failed/unknown_target``) for: a *launcher* that is not a ``RunLauncher`` (``is_run_launcher``), an unknown or
  deprecated id, a kind that is not code-backed (a body kind stays a frame target), the
  capability ``conversational`` (a delegated run has no user to talk to), a name of
  ``requires.callables`` that ``context.callables`` lacks (judged against the HOST context, not
  the global ``launchable`` flag), an input key outside ``contract.inputs`` plus the executable's
  ``optional_inputs``, and ``max_steps`` when the executable's ``refused_budgets`` names it. Never
  raises for a miss, never loads a module by the id and keeps no instance.
- ``set_alias(name, routes, *, target=None)`` and ``resolve(name, *, experiment=None,
  conversation_id=None, pinned_template_identity=None) -> Resolution`` (see ``aliases``).
- ``pin(executable)`` / ``unpin(executable)`` (counted, in memory): a pinned template survives
  eviction. ``rebuild(template_identity, record, expected_instance_identity)`` returns the
  instance rebuilt from a logged record (``InstanceIdentityMismatchError`` on a tampered one).

Concurrency: readers take no lock but one attribute read of an immutable snapshot, then one leaf
lock to touch the retention LRU; ``reload`` swaps the snapshot under that one lock. Plan
ace7a8c8 D-059.
"""

from __future__ import annotations

import builtins
import json
import os
import re
import stat
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

from fsm_llm.core.definitions.executable import (
    Capability,
    PatternEnvelope,
)
from fsm_llm.core.names import NameRegistry
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.logging import logger
from fsm_llm.security import resolve_within

from .aliases import AliasSpec
from .namespaces import (
    EXECUTABLE_KINDS,
    EXECUTABLE_SOURCES,
    GENERATORS,
    adapter_for,
    namespace_resolver,
)
from .protocol import (
    Executable,
    ExecutableCollisionError,
    ExecutableError,
    ExecutableEvictedError,
    ExecutableNotFoundError,
    Instance,
)
from .resolution import ResolutionMixin

__all__ = [
    "MAX_DOCUMENT_BYTES",
    "MAX_RETAINED_TEMPLATES",
    "ExecutableRegistry",
    "ReloadReport",
]

#: The bound of the template LRU (superseded and in-flight templates beside the current ones).
MAX_RETAINED_TEMPLATES = 256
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


def _in_rounds(
    items: Sequence[_T],
    blocked: Callable[[_T], bool],
    attempt: Callable[[_T], bool],
) -> None:
    """Attempt every item, holding back the *blocked* ones (a preset whose base is not there yet).

    A held-back item is retried while a round got at least one more item through (*attempt*
    returns whether it did), so a chain in any order resolves; when no round progresses the rest
    are attempted once, unblocked, so each reports its own problem. Bounded by ``len(items)``
    rounds: a round with no success ends the loop.
    """
    pending: Sequence[_T] = items
    while pending:
        waiting: list[_T] = []
        progress = False
        for item in pending:
            if blocked(item):
                waiting.append(item)
            else:
                progress = attempt(item) or progress
        if not progress:
            for item in waiting:
                attempt(item)
            return
        pending = waiting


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


@dataclass(frozen=True)
class ReloadReport:
    """What a reload or a source load did: the keys served, per-source failures, refusals."""

    ids: tuple[tuple[str, str], ...]
    failed: Mapping[str, tuple[str, ...]]
    collisions: tuple[str, ...]


class ExecutableRegistry(ResolutionMixin):
    """Executables by id. See the module docstring."""

    def __init__(
        self,
        paths: Iterable[str | os.PathLike[str]] = (),
        *,
        kinds: NameRegistry[Callable[..., Any]] | None = None,
        sources: NameRegistry[Callable[[], Iterable[Any]]] | None = None,
        max_retained_templates: int = MAX_RETAINED_TEMPLATES,
    ) -> None:
        if (
            isinstance(max_retained_templates, bool)
            or not isinstance(max_retained_templates, int)
            or max_retained_templates < 1
        ):
            raise ValueError("max_retained_templates must be an integer >= 1")
        self._paths = tuple(Path(p) for p in paths)
        self._kinds = EXECUTABLE_KINDS if kinds is None else kinds
        self._sources = EXECUTABLE_SOURCES if sources is None else sources
        self._bound = max_retained_templates
        # DECISION plan-2026-11-20T055240-ace7a8c8/D-059
        # `_lock` is a LEAF lock: it guards dict and counter operations only. No file read, no
        # loader, no validation, no logger and no callback runs under it (copy of the
        # `_fsm_cache_lock` rule); `reload` reads and validates every source first and swaps the
        # new immutable snapshot in one step, so a reader sees a wholly old or a wholly new view.
        # The registry retains TEMPLATES (the snapshot plus a bounded LRU, pinned ones exempt) and
        # NEVER an instance: instances are rebuilt from the template and the logged record. Do NOT
        # keep every identity served (a server running millions of distinct tasks would grow
        # without bound: the iter-2 rule is void), do NOT call a loader or log under `_lock`, do
        # NOT cache an `Instance` in any field.
        self._lock = threading.Lock()
        self._snapshot = _Snapshot({})
        self._retained: OrderedDict[str, Any] = OrderedDict()
        self._pins: dict[str, int] = {}
        self._aliases: dict[str, AliasSpec] = {}
        self._called: set[str] = set()

    @classmethod
    def from_paths(
        cls, paths: Iterable[str | os.PathLike[str]], **options: Any
    ) -> ExecutableRegistry:
        """A registry over *paths* (files or directories of ``*.json``), loaded once."""
        registry = cls(paths, **options)
        registry.reload()
        return registry

    # ---- adding -------------------------------------------------------------------------

    def add_document(
        self,
        data: object,
        *,
        variables: Mapping[str, str] | None = None,
        resolver: Callable[[str, str], bool] | None = None,
    ) -> Executable:
        """Load and add one envelope document (see the module docstring)."""
        return self.register(self._executable_of(data, variables, resolver))

    def register(self, executable: Executable) -> Executable:
        """Add a built executable under the collision rule; returns it."""
        key = (executable.id, executable.version)
        with self._lock:
            candidates = [
                (e.executable, e.source) for e in self._snapshot.entries.values()
            ]
            entries, refused = _assemble([*candidates, (executable, _MEMORY)])
            accepted = key in entries and entries[key].executable is executable
            if accepted:
                self._snapshot = _Snapshot(entries)
                self._retain_locked(executable)
        if accepted:
            for message in refused:  # a file this entry now displaces (D-031)
                logger.warning(f"executable refused: {message}")
        else:
            raise ExecutableCollisionError(
                f"cannot add executable: {refused[-1] if refused else 'refused'}"
            )
        return executable

    def _executable_of(
        self,
        data: object,
        variables: Mapping[str, str] | None = None,
        resolver: Callable[[str, str], bool] | None = None,
        bases: Callable[[str], PatternEnvelope | None] | None = None,
    ) -> Executable:
        generators = None
        if (
            resolver is None
            and isinstance(data, Mapping)
            and data.get("kind") == "pattern"
        ):
            # D-013: a pattern names handlers and generators, so its names resolve through the two
            # namespaces by default (D-019: and V2 runs its generator); any other kind keeps
            # "names are not resolved"
            resolver, generators = namespace_resolver(), GENERATORS.get
        envelope, report = load_executable(
            data,
            variables=variables,
            resolver=resolver,
            generators=generators,
            bases=self._base_envelope if bases is None else bases,
        )
        if envelope is None or not report.is_valid:
            raise ExecutableError(
                "invalid executable document: " + "; ".join(report.errors[:10])
            )
        factory = adapter_for(envelope.kind, self._kinds)
        built: Executable = factory(envelope, pins=self)
        return built

    def _base_envelope(self, id: str) -> PatternEnvelope | None:
        """The template of the pattern *id* this registry holds, for a preset's ``extends``
        (D-033); ``None`` for no such id, another kind or a code-backed pattern."""
        return _as_base(self._snapshot.latest.get(id))

    def _staged_bases(
        self,
        staged: Mapping[str, Any],
        keep: AbstractSet[str],
        order: Sequence[str],
    ) -> Callable[[str], PatternEnvelope | None]:
        """The base lookup of one reload pass: what the pass staged (*staged*, label to
        executable, read live), the memory entries of the current snapshot and the kept entries
        of the files that FAILED in this pass (*keep*, read live), greatest version of an id;
        of one (id, version) the first source in FILE order (*order*) wins, as in `_assemble`."""
        at = {label: i for i, label in enumerate(order)}
        held: dict[str, list[tuple[str, Any]]] = {}  # id: (source, executable)
        for e in self._snapshot.entries.values():
            held.setdefault(e.executable.id, []).append((e.source, e.executable))

        # DECISION plan-2026-12-01T194323-0bcc06f1/D-013
        # A base file that is present but fails in this pass (half-saved JSON) is still SERVED
        # from its kept entry, so a preset built on it must keep loading: the third source below
        # is the kept entry of a label in `keep`. Do NOT read a file entry of the previous
        # snapshot for a label NOT in `keep` (a file removed or replaced in this pass: the preset
        # must follow the file as it is now, or fail when it is gone), do NOT take a second lock
        # here and keep the one atomic swap of `reload` (D-059 of plan ace7a8c8). A staged
        # entry competes by FILE order, not by the round it loaded in (a preset loads a round
        # after a plain file): sort the sources by file position, the strict `>` below keeps the
        # first of a tie, the one `_assemble` serves. Do NOT take the last or the first staged.
        def lookup(ident: str) -> PatternEnvelope | None:
            pool = [(at[lab], e) for lab, e in staged.items() if e.id == ident]
            for source, e in held.get(ident, ()):
                owner = [
                    k for k in keep if source == k or source.startswith(k + os.sep)
                ]
                if source == _MEMORY:
                    pool.append((-1, e))
                elif owner:
                    pool.append((at[owner[0]], e))
            best: Any = None
            best_key: tuple[int, ...] = ()
            for _, executable in sorted(pool, key=lambda p: p[0]):
                key = _version_key(executable.version) or ()
                if best is None or key > best_key:
                    best, best_key = executable, key
            return _as_base(best)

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
            _in_rounds(
                produced,
                self._awaits_base,
                partial(self._add_from_source, name, failed=failed, refused=refused),
            )
        for name, messages in failed.items():
            logger.warning(f"executable source {name!r}: {'; '.join(messages)}")
        return self._report(failed, refused)

    def _awaits_base(self, item: Any) -> bool:
        """A preset document whose base this registry does not hold yet."""
        ext = _extends_of(item)
        return ext is not None and self._base_envelope(ext) is None

    def _add_from_source(
        self,
        name: str,
        item: Any,
        *,
        failed: dict[str, list[str]],
        refused: list[str],
    ) -> bool:
        """Add one item a source produced; ``True`` when it was added, else report it."""
        try:
            if isinstance(item, Mapping):
                self.add_document(item)
            else:
                self.register(item)
        except ExecutableCollisionError as error:
            refused.append(f"source {name!r}: {error}")
        except ExecutableError as error:
            failed.setdefault(name, []).append(str(error))
        except Exception as error:
            # An adapter or an item that is not an engine error: the class only.
            failed.setdefault(name, []).append(type(error).__name__)
        else:
            return True
        return False

    # ---- reading ------------------------------------------------------------------------

    def get(self, id: str, version: str | None = None) -> Executable:
        """The executable *id* (its greatest version, or the named one)."""
        snapshot = self._snapshot
        found = (
            snapshot.latest.get(id)
            if version is None
            else getattr(snapshot.entries.get((id, version)), "executable", None)
        )
        if found is None:
            raise ExecutableNotFoundError(
                f"no executable {id!r}"
                + ("" if version is None else f" version {version!r}")
            )
        with self._lock:
            self._retain_locked(found)
        return found  # type: ignore[no-any-return]

    def get_by_template(self, template_identity: str) -> Executable:
        """The executable whose template identity is *template_identity* (current or retained)."""
        found = self._snapshot.by_template.get(template_identity)
        with self._lock:
            if found is None:
                found = self._retained.get(template_identity)
            if found is not None:
                self._retain_locked(found)
        if found is None:
            raise ExecutableEvictedError(
                f"template identity {template_identity!r} is neither current nor "
                "retained (never loaded, or evicted and unpinned)"
            )
        return found  # type: ignore[no-any-return]

    def source_of(self, id: str) -> str | None:
        """The file that serves the greatest version of *id*; ``None`` for a registered or
        code-backed entry and for an id the registry lacks (a reader needs no lock)."""
        served = self._snapshot.latest.get(id)
        for entry in self._snapshot.entries.values():
            if entry.executable is served:
                return None if entry.source == _MEMORY else entry.source
        return None

    def list(
        self,
        kind: str | None = None,
        capability: Capability | str | None = None,
        launchable: bool | None = None,
    ) -> builtins.list[Executable]:
        """The current executables, sorted by id and version, optionally filtered."""
        wanted = None if capability is None else Capability.from_string(capability)
        chosen = [
            e.executable
            for e in self._snapshot.entries.values()
            if (kind is None or e.executable.kind == kind)
            and (wanted is None or wanted in e.executable.capabilities)
            and (
                launchable is None
                or launchable == (not e.executable.requires.callables)
            )
        ]
        return sorted(
            chosen, key=lambda e: (e.id, _version_key(e.version) or (), e.version)
        )

    # ---- reload -------------------------------------------------------------------------

    def reload(self) -> ReloadReport:
        """Re-read the path sources; validate everything first, then swap one snapshot."""
        loaded, order, keep, failed = self._read_paths()  # no lock held
        with self._lock:
            current = builtins.list(self._snapshot.entries.values())
            candidates = [
                (e.executable, e.source) for e in current if e.source == _MEMORY
            ]
            for label in order:
                if label in loaded:
                    candidates.append((loaded[label], label))
                elif label in keep:
                    # a file label equals its entries' source; a directory that could not be
                    # listed is its resolved root, and its entries sit under it
                    under = label + os.sep
                    candidates += [
                        (e.executable, e.source)
                        for e in current
                        if e.source == label or e.source.startswith(under)
                    ]
            entries, refused = _assemble(candidates)
            self._snapshot = _Snapshot(entries)
            for entry in entries.values():
                self._retain_locked(entry.executable)
        for label, messages in failed.items():
            logger.warning(f"executable source {label}: {'; '.join(messages)}")
        for message in refused:
            logger.warning(f"executable refused: {message}")
        return self._report(failed, refused)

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

        def attempt(item: tuple[str, dict[str, Any]]) -> bool:
            label, data = item
            problem = self._build_file(data, loaded, label, bases)
            if problem is not None:
                failed[label] = [problem]
                keep.add(label)
            return problem is None

        _in_rounds(documents, awaits, attempt)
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

    def _report(
        self, failed: Mapping[str, Sequence[str]], refused: Sequence[str]
    ) -> ReloadReport:
        return ReloadReport(
            ids=tuple(sorted(self._snapshot.entries)),
            failed={k: tuple(v) for k, v in failed.items()},
            collisions=tuple(refused),
        )

    # ---- retention ----------------------------------------------------------------------

    def pin(self, executable: Executable) -> None:
        """Keep *executable*'s template retained until a matching ``unpin`` (counted)."""
        identity = executable.template_identity
        with self._lock:
            self._pins[identity] = self._pins.get(identity, 0) + 1
            self._retain_locked(executable)

    def unpin(self, executable: Executable) -> None:
        """Release one pin; an unpinned template is evictable again. A stray unpin is a no-op."""
        identity = executable.template_identity
        with self._lock:
            count = self._pins.get(identity, 0)
            if count > 1:
                self._pins[identity] = count - 1
            else:
                self._pins.pop(identity, None)
            self._evict_locked()

    def _retain_locked(self, executable: Any) -> None:
        identity = executable.template_identity
        self._retained.setdefault(identity, executable)
        self._retained.move_to_end(identity)
        self._evict_locked()

    def _evict_locked(self) -> None:
        # Drop the least recently used UNPINNED templates beyond the bound (pure dict work).
        if len(self._retained) <= self._bound:
            return
        for identity in [i for i in self._retained if i not in self._pins]:
            if len(self._retained) <= self._bound:
                break
            del self._retained[identity]

    def rebuild(
        self,
        template_identity: str,
        record: Mapping[str, Any],
        expected_instance_identity: str,
    ) -> Instance:
        """The instance of a logged run, rebuilt from its template and instantiation record."""
        executable = self.get_by_template(template_identity)
        rebuild = getattr(executable, "rebuild", None)
        if rebuild is None:
            raise ExecutableError(
                f"executable {executable.id!r} has no static instance to rebuild"
            )
        rebuilt: Instance = rebuild(record, expected_instance_identity)
        return rebuilt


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
