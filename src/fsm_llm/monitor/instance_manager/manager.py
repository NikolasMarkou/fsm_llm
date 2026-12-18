"""``InstanceManager``: the constructor and what no mixin owns.

The class holds the constructor, the properties and ``attach_*`` calls, the loguru sink,
``close``, the instance queries, the metrics and usage, the typed getters and the two
event recorders. Every other method is in one mixin of this package (``snapshots``,
``fsm``, ``agent``, ``lifecycle``, ``pipeline``).
"""

from __future__ import annotations

import collections
import threading
from pathlib import Path
from typing import Any, TypeVar

from fsm_llm import API, LLMUsage, RoleCatalog
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.llm.usage import add_usage
from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog
from fsm_llm.tools import ToolRegistry

from ..collector import EventCollector
from ..constants import MAX_RETIRED_ROLE_CATALOGS
from ..definitions import (
    ConversationSnapshot,
    DashboardConfig,
    InstanceInfo,
    MetricSnapshot,
    MonitorConfig,
    MonitorEvent,
)
from ..exceptions import (
    MonitorConnectionError,
    MonitorInitializationError,
)
from .agent import AgentsMixin
from .fsm import FsmMixin
from .handlers import register_monitor_handlers, unregister_monitor_handlers
from .lifecycle import LifecycleMixin
from .managed import (
    ManagedAgent,
    ManagedFSM,
    ManagedInstance,
    api_usage,
    catalog_usage,
)
from .pipeline import PipelineMixin
from .snapshots import SnapshotsMixin

_T = TypeVar("_T")


class InstanceManager(
    SnapshotsMixin,
    FsmMixin,
    AgentsMixin,
    LifecycleMixin,
    PipelineMixin,
):
    """Manages multiple FSM and agent instances.

    Provides launch, control, and query interfaces for both instance types,
    with per-instance event collection and a global aggregated view.
    """

    def __init__(self, config: MonitorConfig | None = None) -> None:
        self._config = config or MonitorConfig()
        self._instances: dict[str, ManagedInstance] = {}
        self._collectors: dict[str, EventCollector] = {}
        self._global_collector = self._new_collector()
        self._lock = threading.RLock()
        self._closed = False

        # Register loguru sink so log records flow into the collector
        self._global_collector._log_sink_id = self._setup_loguru_sink()

        # Cache for ended conversations (no longer queryable from API)
        # Bounded to prevent unbounded memory growth in long-running monitors
        self._ended_conversations: collections.OrderedDict[
            str, ConversationSnapshot
        ] = collections.OrderedDict()
        self._max_ended_conversations = 1000

        # An API created by the caller and attached with attach_api()
        self._attached_api: API | None = None
        # A directory of event logs given by the caller (the Event log page)
        self._event_log: EventLog | None = None
        # The FSM library root given by `--library DIR` (the files are `core.fsm_library`'s)
        self._library: Path | None = None
        # The Knowledge page roots given by `--okf DIR` and `--skills DIR` (the files are
        # `fsm_llm.okf.editing`'s and `fsm_llm.skills.editing`'s; a request never names a path)
        self._okf_root: Path | None = None
        self._skills_root: Path | None = None
        # The role catalog given by `--roles FILE` or `attach_roles` (a launch passes it to its API)
        self._roles: RoleCatalog | None = None
        # The operator's tools given by `--tools DIR` (plan 6790f902 D-003): only `__main__` attaches
        # them, and a Steps run is the one place a model reaches them (`monitor.pipeline`)
        self._tools: ToolRegistry | None = None
        # The catalogs `attach_roles` replaced, by id (strong references, so an id stays unique),
        # at most MAX_RETIRED_ROLE_CATALOGS: read live by `_usage_total` like the current one, so
        # a catalog that is attached again or still held by an instance is counted once (a meter
        # only grows); past the bound the oldest one no instance holds is folded and dropped
        self._retired_roles: dict[int, RoleCatalog] = {}
        # What the interfaces of torn-down FSM instances used (see _fold_usage)
        self._ended_usage: LLMUsage | None = None

        # The registry the agent rows come from (D-007 of plan 659c07c3): attached, else loaded lazily
        self._catalog_lock = threading.Lock()
        self._executables: ExecutableRegistry | None = None
        self._executables_attached = (
            False  # True: `attach_executables` gave it, never dropped
        )
        self._agent_rows: list[dict[str, Any]] | None = None

        # Custom dashboard configuration from MonitorBuilder
        self._dashboard_config: DashboardConfig | None = None
        self._dashboard_config_version: int = 0

    @property
    def dashboard_config(self) -> DashboardConfig | None:
        """Get the active custom dashboard config, if any."""
        return self._dashboard_config

    @dashboard_config.setter
    def dashboard_config(self, config: DashboardConfig | None) -> None:
        # version is a read-modify-write compound op; lock so concurrent setters
        # do not lose an increment (DECISION plan_2026-05-29_0c00a594/D-003 [STALE]).
        with self._lock:
            self._dashboard_config = config
            self._dashboard_config_version += 1

    @property
    def dashboard_config_version(self) -> int:
        """Monotonic counter incremented on every dashboard config change."""
        with self._lock:
            return self._dashboard_config_version

    def _setup_loguru_sink(self, level: str | None = None) -> int:
        """Register a loguru sink that feeds the global collector at ``level``
        (default: the config's) and return its id; the caller keeps the id."""
        try:
            from loguru import logger as _loguru_logger

            sink = self._global_collector.create_loguru_sink()
            return _loguru_logger.add(sink, level=level or self._config.log_level)
        except Exception as e:
            raise MonitorInitializationError(
                f"Failed to register loguru sink: {e}"
            ) from e

    @property
    def config(self) -> MonitorConfig:
        return self._config

    @config.setter
    def config(self, value: MonitorConfig) -> None:
        """Apply a new config: resizes the global collector's buffers and
        re-registers the log sink at ``log_level``. Per-instance collectors
        keep their size (they only hold that instance's events)."""
        # One scope (the lock ``close`` takes too), so two setters cannot orphan a sink
        # and a closed manager gets none: ``close`` removed the sink and nobody would.
        with self._lock:
            collector = self._global_collector
            if value.log_level != self._config.log_level and not self._closed:
                # DECISION plan-2026-11-27T201735-9283c1fd/D-006
                # Register the new sink BEFORE the old one goes, and assign the config
                # LAST: this class leaves no gap of its own between a remove and an add (a
                # record inside the overlap may arrive twice, accepted; loguru can still drop
                # a record already in flight to the old sink, a known limit), and a registration that raises must
                # leave the old config, buffer sizes and sink as they were (the route
                # answers 500). Do NOT remove the old sink first, assign ``_config`` or
                # resize before the swap succeeded, or restore the old sink on failure.
                new_sink = self._setup_loguru_sink(value.log_level)
                collector.cleanup()  # removes the old sink
                collector._log_sink_id = new_sink
            collector.resize(value.max_events, value.max_log_lines)
            self._config = value

    @property
    def closed(self) -> bool:
        """True once ``close()`` ran: the manager has no log sink and no handlers."""
        with self._lock:
            return self._closed

    @property
    def event_log(self) -> EventLog | None:
        """The log the Event log page reads: the one given to ``attach_event_log``,
        else the attached API's own (``API.event_log``); None when neither."""
        with self._lock:
            return self._event_log or getattr(self._attached_api, "event_log", None)

    def attach_event_log(self, log: EventLog) -> None:
        """Show an ``EventLog`` read-only (only the public readers are called;
        the caller keeps it and closes it)."""
        with self._lock:
            self._event_log = log

    @property
    def library(self) -> Path | None:
        """The FSM library root attached with ``attach_library``, else None (no library)."""
        with self._lock:
            return self._library

    def attach_library(self, root: str | Path) -> None:
        """Serve the library under *root* (``core.fsm_library`` and ``core.executable_library``: the
        one store, this class keeps only the path; nothing is created until the first save)."""
        with self._lock:
            self._library = Path(root)
        # the agent rows say which files are the library's; never held with `_lock`
        with self._catalog_lock:
            self._agent_rows = None
            if not self._executables_attached:
                self._executables = (
                    None  # the self-built default: rebuilt with this library
                )

    @property
    def roles(self) -> RoleCatalog | None:
        """The role catalog attached with ``attach_roles``, else None (a role that names a connection,
        a tool or an approval is then refused at launch; a persona-only role needs none)."""
        with self._lock:
            return self._roles

    def attach_roles(self, catalog: RoleCatalog) -> None:
        """Serve *catalog* to the FSMs this manager launches (``TypeError`` for anything but a
        ``RoleCatalog``). ``fsm-llm-monitor --roles FILE`` attaches the data-only one that
        ``instance_manager.roles.build_role_catalog`` builds; a Python host may attach a full one
        (real tools and approvals). An instance already launched keeps the catalog it was built with.
        At most ``MAX_RETIRED_ROLE_CATALOGS`` replaced catalogs are kept to be read live; the oldest
        beyond that, if no instance holds it, is folded into the ended usage and dropped (attaching
        such a catalog again counts what it used before the fold twice)."""
        if not isinstance(catalog, RoleCatalog):
            raise TypeError(
                f"attach_roles takes a RoleCatalog, not {type(catalog).__name__}"
            )
        with self._lock:  # one swap under the lock: concurrent attaches each retire what they replaced
            previous, self._roles = self._roles, catalog
            if previous is not None and previous is not catalog:
                self._retired_roles[id(previous)] = previous
        self._evict_retired_roles()

    def _held_by_instance(self, catalog: RoleCatalog) -> bool:
        """True when a listed FSM was launched with *catalog* (call with ``_lock`` held)."""
        return any(
            isinstance(i, ManagedFSM) and i.roles is catalog
            for i in self._instances.values()
        )

    # DECISION plan-2026-12-04T145454-32019baf/D-030
    # a catalog `attach_roles` replaced is kept (bounded, strong references)
    # and its usage is read LIVE with the current one, so a catalog attached again or still held by
    # an instance is counted once (B-03, C-06). Do NOT fold a replaced catalog into `_ended_usage`
    # at the swap (a meter only grows: a re-attach would count it twice); only the oldest one no
    # instance holds is folded, when the bound is passed.
    def _evict_retired_roles(self) -> None:
        """Hold at most ``MAX_RETIRED_ROLE_CATALOGS`` retired catalogs: fold the oldest one no
        instance holds into ``_ended_usage`` and drop it. Only the interfaces no live source
        reads are folded (a connection shared with the current catalog stays counted once, live).
        The meters are read outside the lock, as ``end_instance`` does, and the swap re-checks."""
        while True:
            with self._lock:
                if len(self._retired_roles) <= MAX_RETIRED_ROLE_CATALOGS:
                    return
                victim = next(
                    (
                        c
                        for c in self._retired_roles.values()
                        if not self._held_by_instance(c)
                    ),
                    None,
                )
            if victim is None:
                return
            live = {key for key, _ in self._usage_found(skip=victim)[1]}
            mine = [usage for key, usage in catalog_usage(victim) if key not in live]
            with self._lock:
                if self._retired_roles.get(
                    id(victim)
                ) is not victim or self._held_by_instance(victim):
                    continue  # changed meanwhile: look again
                del self._retired_roles[id(victim)]
                for usage in mine:
                    self._ended_usage = add_usage(self._ended_usage, usage)

    def _catalog_held(self, catalog: RoleCatalog | None) -> bool:
        """True when *catalog* is the manager's, a retired one or the one a listed FSM was
        launched with (call with ``_lock`` held): while it is, ``_usage_total`` reads its
        connections itself."""
        return catalog is not None and (
            catalog is self._roles
            or id(catalog) in self._retired_roles
            or self._held_by_instance(catalog)
        )

    @property
    def tools(self) -> ToolRegistry | None:
        """The operator's tools attached with ``attach_tools``, else None (a tool step is refused)."""
        with self._lock:
            return self._tools

    def attach_tools(self, registry: ToolRegistry) -> None:
        """Offer *registry* to the pipelines this manager runs (``TypeError`` for anything but a
        ``ToolRegistry``). ``fsm-llm-monitor --tools DIR`` is the one caller: a request, a document
        or a model reply never names a tool source."""
        if not isinstance(registry, ToolRegistry):
            raise TypeError(
                f"attach_tools takes a ToolRegistry, not {type(registry).__name__}"
            )
        with self._lock:
            self._tools = registry

    @property
    def okf_root(self) -> Path | None:
        """The OKF root attached with ``attach_okf``, else None (the OKF routes answer 404)."""
        with self._lock:
            return self._okf_root

    def attach_okf(self, root: str | Path) -> None:
        """Serve the OKF bundles under *root* (each subfolder is one bundle; every read and
        write is ``fsm_llm.okf.editing``'s, this class keeps only the resolved path and
        creates nothing)."""
        with self._lock:
            self._okf_root = Path(root).resolve()

    @property
    def skills_root(self) -> Path | None:
        """The skills root attached with ``attach_skills``, else None (the skills routes
        answer 404)."""
        with self._lock:
            return self._skills_root

    def attach_skills(self, root: str | Path) -> None:
        """Serve the Agent Skills folders under *root* (every read and write is
        ``fsm_llm.skills``'s, this class keeps only the resolved path and creates nothing)."""
        with self._lock:
            self._skills_root = Path(root).resolve()

    @property
    def executables(self) -> ExecutableRegistry | None:
        """The attached registry (or the default one once loaded), else None."""
        return self._executables

    def attach_executables(self, registry: ExecutableRegistry) -> None:
        """List the agents of *registry* (the caller keeps it); the rows are rebuilt on the next read."""
        with self._catalog_lock:
            self._executables, self._agent_rows = registry, None
            self._executables_attached = True

    @property
    def global_collector(self) -> EventCollector:
        return self._global_collector

    def attach_api(self, api: API) -> None:
        """Show an ``API`` the caller created: its events and conversations.

        Registers the monitor handlers on ``api`` (they feed the global
        collector) and lists its conversations next to the launched ones. One
        API is attached at a time: attaching the same one again changes
        nothing, attaching another switches the handlers on the previous one
        off.

        Raises:
            MonitorConnectionError: the handlers could not be registered; the
                previously attached API (if any) stays attached.
        """
        try:
            register_monitor_handlers(api, self._global_collector)
        except Exception as e:
            raise MonitorConnectionError(
                f"Failed to register monitor handlers: {e}"
            ) from e
        with self._lock:
            previous = self._attached_api
            self._attached_api = api
        if previous is not None and previous is not api:
            unregister_monitor_handlers(previous, self._global_collector)
            # Its handlers are off now, so its END events will never arrive:
            # stop counting its live conversations (the API stays the
            # caller's, never closed here, D-015 of plan 5ed71cf2).
            try:
                live = previous.list_active_conversations()
                # a pushed frame has a conversation id of its own, and START
                # counted it
                live += [
                    f.conversation_id
                    for stack in list(previous.conversation_stacks.values())
                    for f in list(stack)
                ]
            except Exception as e:
                logger.debug(f"Failed to list previous API conversations: {e}")
            else:
                self._global_collector.forget_conversations(live)

    def close(self) -> None:
        """Detach from every API, tear every instance down like
        ``end_instance`` (agents are signalled, not joined) and remove the
        log sink (the manager can no longer be used afterwards). Runs once:
        a second call (the server's shutdown after the caller's own) does
        nothing."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            attached_api = self._attached_api
            instances = list(self._instances.values())
        if attached_api is not None:
            unregister_monitor_handlers(attached_api, self._global_collector)
        for inst in instances:
            try:
                self._teardown(inst, join_agent=False)
            except Exception as e:  # one instance's failure must not strand the others
                logger.warning(f"Failed to tear down instance {inst.instance_id}: {e}")
        self._global_collector.cleanup()

    def _attach_all(
        self,
        *,
        event_log: EventLog | None = None,
        executables: ExecutableRegistry | None = None,
        library: str | Path | None = None,
        roles: RoleCatalog | None = None,
        tools: ToolRegistry | None = None,
        okf: str | Path | None = None,
        skills: str | Path | None = None,
    ) -> None:
        """Attach each part that is given, in one order: the list the CLI flags and
        ``_successor`` share.

        Contract: each keyword is what its ``attach_*`` method takes, ``None`` skips it.
        Raises what those methods raise; a part attached before the raise stays attached.
        """
        if event_log is not None:
            self.attach_event_log(event_log)
        if executables is not None:
            self.attach_executables(executables)
        if library is not None:
            self.attach_library(library)
        if roles is not None:
            self.attach_roles(roles)
        if tools is not None:
            self.attach_tools(tools)
        if okf is not None:
            self.attach_okf(okf)
        if skills is not None:
            self.attach_skills(skills)

    def _successor(self) -> InstanceManager:
        """A fresh manager carrying what the caller gave this one: what the server's
        lifespan serves in place of a closed manager (D-055).

        Contract: no arguments; returns a new, open manager with this one's config,
        event log, library, role catalog, operator tools, knowledge roots, dashboard config and the
        registry given to ``attach_executables``. A registry this manager built for
        itself is NOT carried: attached is what lets an FSM with a ``call`` state
        launch, so the successor builds its own again on first use. Instances and
        the attached API are not carried. Raises what the constructor raises.
        """
        fresh = InstanceManager(self.config)
        with self._catalog_lock:
            registry = self._executables if self._executables_attached else None
        fresh._attach_all(
            event_log=self.event_log,
            executables=registry,
            library=self.library,
            roles=self.roles,
            tools=self.tools,
            okf=self.okf_root,
            skills=self.skills_root,
        )
        if self.dashboard_config is not None:
            fresh.dashboard_config = self.dashboard_config
        return fresh

    def _new_collector(self) -> EventCollector:
        return EventCollector(
            max_events=self._config.max_events,
            max_log_lines=self._config.max_log_lines,
        )

    def get_capabilities(self) -> dict[str, Any]:
        """Flags per extension and ``agent_types``, the ids of the launchable rows (may load: run off the loop).

        ``roles``, present only when a catalog is attached, is the sorted connection NAMES it serves
        (names only: never a model id, a URL or a variable name)."""
        caps: dict[str, Any] = {
            "fsm": True,
            "agents": True,
            "agent_types": [r["id"] for r in self.agent_types() if r["launchable"]],
        }
        if (catalog := self.roles) is not None:
            caps["roles"] = sorted(catalog.facts()["connections"])
        return caps

    def list_instances(self, type_filter: str | None = None) -> list[InstanceInfo]:
        with self._lock:
            instances = list(self._instances.values())
        result = []
        for inst in instances:
            if type_filter and inst.instance_type != type_filter:
                continue
            result.append(inst.to_info())
        return result

    def get_instance(self, instance_id: str) -> ManagedInstance | None:
        with self._lock:
            return self._instances.get(instance_id)

    def get_instance_collector(self, instance_id: str) -> EventCollector | None:
        with self._lock:
            return self._collectors.get(instance_id)

    def get_metrics(self) -> MetricSnapshot:
        metrics = self._global_collector.get_metrics()
        # Enrich with live instance counts
        with self._lock:
            metrics.active_agents = sum(
                1
                for inst in self._instances.values()
                if isinstance(inst, ManagedAgent) and inst.status == "running"
            )
        metrics.usage = self._usage_total()
        return metrics

    def _usage_found(
        self, skip: RoleCatalog | None = None
    ) -> tuple[LLMUsage | None, list[tuple[int, LLMUsage]]]:
        """What ended instances used and the ``(interface id, usage)`` of every live source: the
        managed FSMs and the attached API, and the role connections of every catalog in use (the
        manager's, the ones it replaced and the one each FSM was launched with), *skip* left out."""
        with self._lock:
            fsms = [i for i in self._instances.values() if isinstance(i, ManagedFSM)]
            apis = [i.api for i in fsms]
            if self._attached_api is not None:
                apis.append(self._attached_api)
            held = [
                self._roles,
                *self._retired_roles.values(),
                *(i.roles for i in fsms),
            ]
            catalogs = {id(c): c for c in held if c is not None and c is not skip}
            ended = self._ended_usage
        found = [api_usage(api) for api in apis]
        for catalog in catalogs.values():
            found.extend(catalog_usage(catalog))
        return ended, [one for one in found if one is not None]

    def _usage_total(self) -> LLMUsage | None:
        """The LLM usage of the managed FSMs and the attached API plus what
        ended instances used, from the interfaces' read-only ``usage()`` (one
        count per interface, however many APIs or catalogs share it); None when no
        interface reports one. The role connections of every catalog in use are read too,
        since a role call is not in the API's own meter; an interface that is both counts
        once. A host that resets an attached interface's meter lowers the total: the
        meter is the host's, never reset from here."""
        total, found = self._usage_found()
        seen: set[int] = set()
        for key, usage in found:
            if key not in seen:
                seen.add(key)
                total = add_usage(total, usage)
        return total

    def get_events(self, limit: int = 50) -> list[MonitorEvent]:
        return self._global_collector.get_events(limit=limit)

    def _get_typed(self, instance_id: str, expected_type: type[_T], label: str) -> _T:
        """Get an instance by ID and verify its type."""
        inst = self.get_instance(instance_id)
        if inst is None:
            raise KeyError(f"Instance not found: {instance_id}")
        if not isinstance(inst, expected_type):
            raise TypeError(f"Instance {instance_id} is not {label}")
        return inst

    def _get_fsm(self, instance_id: str) -> ManagedFSM:
        return self._get_typed(instance_id, ManagedFSM, "an FSM")

    def _get_agent(self, instance_id: str) -> ManagedAgent:
        return self._get_typed(instance_id, ManagedAgent, "an agent")

    def _emit_event(
        self,
        event_type: str,
        message: str = "",
        data: dict[str, Any] | None = None,
        level: str = "INFO",
    ) -> None:
        """Record a lifecycle event on the global collector and on the
        instance's own collector."""
        self._record_event(
            MonitorEvent(
                event_type=event_type,
                message=message,
                data=data or {},
                level=level,
            )
        )

    def _record_event(self, event: MonitorEvent) -> None:
        """Record on the global collector and, when ``data["instance_id"]``
        names an instance, on that instance's collector (what
        ``/api/instances/{id}/events`` shows)."""
        self._global_collector.record_event(event)
        collector = self._collectors.get(event.data.get("instance_id", ""))
        if collector is not None:
            collector.record_event(event.model_copy())
