"""``ExecutableRegistry``: executables by id, atomic reload, templates retained.

Readers take no lock but one attribute read of an immutable snapshot, then the leaf lock
to touch the retention LRU; ``reload`` swaps the snapshot under that one lock.
"""

from __future__ import annotations

import builtins
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fsm_llm.core.definitions.executable import (
    Capability,
    ExecutableEnvelope,
    adapter_label,
)
from fsm_llm.core.names import NameCollisionError, NameRegistry
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.kinds.primitives import check_tools
from fsm_llm.logging import logger

from .namespaces import (
    EXECUTABLE_KINDS,
    EXECUTABLE_SOURCES,
    adapter_for,
)
from .protocol import (
    Executable,
    ExecutableCollisionError,
    ExecutableError,
    ExecutableEvictedError,
    ExecutableNotFoundError,
    Instance,
)
from .reading import (
    _MEMORY,
    MAX_DOCUMENT_BYTES,
    ReadingMixin,
    _as_base,
    _assemble,
    _Snapshot,
    _version_key,
)
from .resolution import ResolutionMixin

if TYPE_CHECKING:  # lazy at run time: the module set a registry import loads is pinned
    from .primitives import ToolMount

# `MAX_DOCUMENT_BYTES` is defined in `reading` (the file reader needs it) and stays importable here.
__all__ = [
    "MAX_DOCUMENT_BYTES",
    "MAX_RETAINED_TEMPLATES",
    "ExecutableRegistry",
    "ReloadReport",
    "bases_lookup",
    "default_registry",
]

#: The bound of the template LRU (superseded and in-flight templates beside the current ones).
MAX_RETAINED_TEMPLATES = 256


@dataclass(frozen=True)
class ReloadReport:
    """What a reload or a source load did: the keys served, per-source failures, refusals."""

    ids: tuple[tuple[str, str], ...]
    failed: Mapping[str, tuple[str, ...]]
    collisions: tuple[str, ...]


class ExecutableRegistry(ReadingMixin, ResolutionMixin):
    """The documents and code-backed executables of a process, served by id.

    Entries come from ``reload`` (the path sources: files or directories of ``*.json``),
    ``load_sources`` (the factories of *sources*), ``add_document`` and ``register``.
    *kinds* and *sources* default to the ``EXECUTABLE_KINDS`` and ``EXECUTABLE_SOURCES``
    namespaces. The registry never holds an instance.

    Versions: ``get`` serves the greatest version by integer dotted tuple; a label that
    is not one is allowed only as the sole version of its id, and no two ids differ only
    in case. The first source wins a duplicate ``(id, version)``, and a registered or
    code-backed entry closes its id to files.

    Retention: served templates stay in an LRU of *max_retained_templates*, so
    ``get_by_template`` still answers a superseded one; ``pin`` and ``unpin`` (counted,
    in memory) keep the template of a run in flight out of eviction.
    """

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
        # `_lock` is a leaf lock over dicts and counters only (no file read, loader, log or callback under it); the registry retains templates, never an instance.
        self._lock = threading.Lock()
        self._snapshot = _Snapshot({})
        self._retained: OrderedDict[str, Any] = OrderedDict()
        self._pins: dict[str, int] = {}
        self._called: set[str] = set()
        # The mounted tool source (one attribute swap, read lock-free like the snapshot; never
        # under `_lock`): the lazy overlay of `get` and `resolve_primitive`.
        self._mount: ToolMount | None = None
        # Serializes `load_sources` (a factory runs outside `_lock`); order `_load_lock -> _lock`
        # only, re-entrant so a factory may call `load_sources()` or `reload()` itself.
        self._load_lock = threading.RLock()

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
        """Load and add one envelope document (``ExecutableError`` for an invalid one,
        ``ExecutableCollisionError`` for a duplicate ``(id, version)``)."""
        return self.register(self._executable_of(data, variables, resolver))

    def register(self, executable: Executable) -> Executable:
        """Add a built executable under the same collision rule; returns it."""
        key = (executable.id, executable.version)
        mount = self._mount
        if mount is not None and (tool := mount.clash(executable.id)) is not None:
            raise NameCollisionError(
                f"cannot add executable {executable.id!r}: the mounted tool {tool!r} "
                "shares its name (one namespace)",
                namespace="executables",
                name=tool,
                details={"executable": executable.id, "tool": tool},
            )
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
            for message in refused:  # a file this entry now displaces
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
        bases: Callable[[str], ExecutableEnvelope | None] | None = None,
    ) -> Executable:
        envelope, report = load_executable(
            data,
            variables=variables,
            resolver=resolver,
            bases=self._base_envelope if bases is None else bases,
        )
        if envelope is None or not report.is_valid:
            raise ExecutableError(
                "invalid executable document: " + "; ".join(report.errors[:10])
            )
        factory = adapter_for(adapter_label(envelope) or "", self._kinds)
        built: Executable = factory(envelope, pins=self)
        return built

    def _base_envelope(self, id: str) -> ExecutableEnvelope | None:
        """The template of the pattern *id* this registry holds, for a preset's ``extends``;
        ``None`` for no such id, another kind or a code-backed pattern.
        """
        return _as_base(self._snapshot.latest.get(id))

    @property
    def mounted_tools(self) -> Any:
        """The tool source mounted by ``mount_tools``, or ``None`` (what a ``call`` state runs a
        primitive on when the host gave no ``tools=``)."""
        mount = self._mount
        return None if mount is None else mount.tools

    def mount_tools(self, tools: Any) -> ToolMount:
        """Mount a ``ToolRegistry`` as a LAZY OVERLAY and return the mount.

        ``get(id)`` then answers a ``ToolExecutable`` for a tool name the registry does
        not hold. One source: another registry is a ``ValueError``. A tool name that is
        also a held executable (or differs only in case) raises ``NameCollisionError``
        at the mount, at ``register`` and at the next ``get``. ``list`` does not show
        mounted tools.
        """
        source = check_tools(tools)
        if source is None:
            raise TypeError("mount_tools needs a ToolRegistry, got None")
        current = self._mount
        if current is not None:
            if current.tools is not source:
                raise ValueError(
                    "a tool source is already mounted: one registry, one source"
                )
            return current
        from .primitives import (
            ToolMount,  # lazy: loads the tool executable on first mount
        )

        mount = ToolMount(source)
        mount.verify(self._snapshot.latest)
        self._mount = mount
        return mount

    # ---- reading ------------------------------------------------------------------------

    def get(self, id: str, version: str | None = None) -> Executable:
        """The executable *id*: its greatest version, or the named one."""
        snapshot = self._snapshot
        found = (
            snapshot.latest.get(id)
            if version is None
            else getattr(snapshot.entries.get((id, version)), "executable", None)
        )
        if (
            self._mount is not None
        ):  # the overlay: one lookup rule, collision redone here
            tool = self._mount.overlay(id, version, found, snapshot.latest)
            if tool is not None:
                return tool  # type: ignore[return-value]
        if found is None:
            raise ExecutableNotFoundError(
                f"no executable {id!r}"
                + ("" if version is None else f" version {version!r}")
            )
        with self._lock:
            self._retain_locked(found)
        return found  # type: ignore[no-any-return]

    def get_by_template(self, template_identity: str) -> Executable:
        """The executable of *template_identity*, current or retained."""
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
        """The current executables, sorted by id and version, optionally filtered
        (*launchable* is false for an entry whose ``requires.callables`` is non-empty).
        """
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
        """Re-read the path sources: validate everything first, then swap one snapshot.

        A file that fails keeps its previous entries (reported), a file that is gone
        drops out and memory entries stay. Plain files load first, then the preset files
        in rounds, each bound to the entry the pass would serve for its base id; a
        preset is not rebuilt when its base changes later.
        """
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
        """The instance of a logged run, rebuilt from its template and instantiation
        record (``InstanceIdentityMismatchError`` on a tampered one)."""
        executable = self.get_by_template(template_identity)
        rebuild = getattr(executable, "rebuild", None)
        if rebuild is None:
            raise ExecutableError(
                f"executable {executable.id!r} has no static instance to rebuild"
            )
        rebuilt: Instance = rebuild(record, expected_instance_identity)
        return rebuilt


def default_registry() -> ExecutableRegistry:
    """A registry of the built-in patterns, presets and strategies (the sources of the packages)."""
    registry = ExecutableRegistry()
    registry.load_sources()
    return registry


def bases_lookup(registry: ExecutableRegistry) -> Callable[[str], Any]:
    """``bases=`` of ``load_executable``: a pattern id to its envelope, ``None`` for any other id."""
    return {
        e.id: getattr(e, "envelope", None) for e in registry.list(kind="pattern")
    }.get
