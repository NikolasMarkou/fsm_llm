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
  documents; a failing factory is reported by class name, an item whose ``extends`` cannot be
  read or that raises anything but an ``ExecutableError`` when it is added is reported by class
  name only, an ``ExecutableError`` raised when it is added is reported with its message (the
  registry's own text), and none is raised. Within one
  batch the items without ``extends`` are added first, then the preset items in rounds, each
  bound to the entry the registry holds for its base id when it is added (D-015 of plan
  0bcc06f1); presets whose base is nowhere in the batch or the registry are reported. A preset
  is built when it is added and is not rebuilt when its base changes later, nor when another
  item defines its base id after it was bound.
- ``reload() -> ReloadReport``: re-reads the path sources. A file that fails keeps its previous
  entries (reported), a file that is gone drops out, memory entries stay, the first source in
  registration order wins a duplicate ``(id, version)`` (reported). A pass loads the files
  without ``extends`` first, then the preset files in rounds (a chain of files loads in any file
  order). A preset binds the entry the registry would serve for its base id among the entries
  known when it is bound: the entries the pass loaded so far, the memory entries and the kept
  entry of a base file that FAILED HARD in the pass (unreadable or invalid: D-013 of plan
  0bcc06f1), never from a file entry of the previous snapshot for a file that was removed,
  replaced or is still waiting for its own base. The candidates go through ``_assemble`` and
  the greatest-version rule of ``get`` (integer dotted tuples, a label that is not one only as the sole version, the first source
  winning one version, no id that differs only in case), so an entry the registry refuses among
  those known then is never the base. When a round loads nothing, every preset still waiting has
  no base the pass can bind (a cycle across files, a missing or deleted base, a base that is no
  pattern; a running registry may still serve that id from the kept entry of a failed file): each
  is reported and keeps its previous entries, and none of them is offered as a base to another
  (D-015). A preset does not wait for other files that define its base id and is never rebuilt
  inside a pass, so it can stay on an entry the registry does not serve (D-016 of plan 0bcc06f1;
  each layout is pinned by a row of ``TestDocumentedResidualsOfPresetBinding``): (1) in a running
  registry, the file that served the base id waits for a missing base, fails at the stall and
  keeps serving its previous entry while another file defines that id with a lower version or a
  label the registry refuses beside it; (2) a preset file defines that id in a later round (a
  greater version, the same version from an earlier file, a case variant, a label beside a
  numeric version), also on the first load; (3) in a running registry, a base file fails hard and
  an earlier-sorting preset file defines the same id and version in a later round, so the kept
  entry bound in that reload is refused in it, and the next reload of the same files binds the
  entry then served. In (1) and (2) every reload of unchanged files binds the same way. A
  directory member that is not a regular file is reported and
  not read.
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
- ``mount_tools(tools) -> ToolMount`` and ``resolve_primitive(target_id, *, conversation_id=None) ->
  ResolvedPrimitive | None`` (plan 31d45e86 step 6, D-003: one namespace): a ``ToolRegistry`` is
  mounted as a LAZY OVERLAY (``engine.executables.primitives``): ``get(id)`` answers a
  ``ToolExecutable`` for a tool name the registry does not hold, from the live tool source, so a
  tool registered later is found. A tool name that is not a valid executable id (leading ``_`` or
  ``-``, or two tools that differ only in case) refuses the mount with a ``ValueError`` naming it,
  and a name that is both a tool and a held executable (or differs only in case) raises
  ``NameCollisionError`` at the mount, at ``register`` and at the next ``get`` (fail closed). One
  source: mounting a different registry raises ``ValueError``; mounting the same one again is
  a no-op. ``list`` does not show mounted tools, ``resolve_target`` answers ``None`` for one (a tool
  is never a frame) and ``resolve_primitive`` is its answer. ``source_of`` and ``rebuild`` are
  unchanged.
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
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fsm_llm.core.definitions.executable import (
    Capability,
    PatternEnvelope,
)
from fsm_llm.core.names import NameCollisionError, NameRegistry
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.kinds.primitives import check_tools
from fsm_llm.logging import logger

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

if (
    TYPE_CHECKING
):  # lazy at run time: the pinned module set of `import fsm_llm.workflows.executable`
    from .primitives import ToolMount

# `MAX_DOCUMENT_BYTES` is defined in `reading` (the file reader needs it) and stays importable here.
__all__ = [
    "MAX_DOCUMENT_BYTES",
    "MAX_RETAINED_TEMPLATES",
    "ExecutableRegistry",
    "ReloadReport",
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
        # The mounted tool source (one attribute swap, read lock-free like the snapshot; never
        # under `_lock`): the lazy overlay of `get` and `resolve_primitive` (plan 31d45e86 step 6).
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
        """Load and add one envelope document (see the module docstring)."""
        return self.register(self._executable_of(data, variables, resolver))

    def register(self, executable: Executable) -> Executable:
        """Add a built executable under the collision rule; returns it."""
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

    @property
    def mounted_tools(self) -> Any:
        """The tool source mounted by ``mount_tools``, or ``None`` (what a ``call`` state runs a
        primitive on when the host gave no ``tools=``)."""
        mount = self._mount
        return None if mount is None else mount.tools

    def mount_tools(self, tools: Any) -> ToolMount:
        """Mount the tools of a ``ToolRegistry`` by id (see the module docstring)."""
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
        """The executable *id* (its greatest version, or the named one)."""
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
