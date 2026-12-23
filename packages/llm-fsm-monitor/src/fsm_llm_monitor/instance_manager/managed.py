"""What the manager keeps for each instance it launched.

``ManagedFSM`` and ``ManagedAgent`` over one private base, ``PipelineRun``, ``hosted_run``
(the one read of what an instance runs on a daemon thread) and the read-only usage reads
``api_usage`` and ``catalog_usage``. ``_info`` is the one place an ``InstanceInfo`` is built.
Imports no other module of the package.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from fsm_llm import API, LLMUsage, RoleCatalog
from fsm_llm.engine.context import CancelToken

from ..constants import (
    DEFAULT_AGENT_MAX_ITERATIONS,
)
from ..definitions import (
    InstanceInfo,
)


class _ManagedBase:
    """The fields every managed instance shares."""

    instance_type = ""

    def __init__(self, instance_id: str, label: str = "") -> None:
        self.instance_id = instance_id
        self.label = label
        self.status = "running"
        self.created_at = datetime.now(UTC)
        # the ``LogFeed`` that reads this instance's event log, set at launch
        self.feed: Any = None

    def _info(self, **extra: Any) -> InstanceInfo:
        return InstanceInfo(
            instance_id=self.instance_id,
            instance_type=self.instance_type,
            label=self.label,
            status=self.status,
            created_at=self.created_at,
            **extra,
        )


@dataclass
class PipelineRun:
    """The state of one Steps run, shared by the run thread, the status read and cancel.

    ``steps`` holds one ``{id, status, reason, answer}`` per card, in order (``pending``,
    ``running``, ``ok``, ``failed`` or ``aborted``); ``status`` is ``running``, ``completed``,
    ``failed``, ``cancelled`` or ``stopped`` (a spent budget, named in ``budget``). Every write
    is made under the manager's ``_lock`` and every read copies under it, so a read never waits
    on a turn. ``cancel`` is read between steps only. ``thread`` is published after it started.
    """

    name: str
    steps: list[dict[str, Any]]
    status: str = "running"
    error: str | None = None
    budget: str | None = None
    cancel: CancelToken = field(default_factory=CancelToken)
    thread: threading.Thread | None = None


class ManagedFSM(_ManagedBase):
    """A managed FSM API instance."""

    instance_type = "fsm"

    def __init__(
        self,
        instance_id: str,
        api: API,
        label: str = "",
        source: str = "custom",
    ) -> None:
        super().__init__(instance_id, label)
        self.api = api
        self.source = source
        self.conversation_ids: list[str] = []
        self.ended_conversation_ids: set[str] = set()
        self.ending_conversation_ids: set[str] = set()  # claimed by an end in flight
        # the SynthesisRegistry of a launch with synthesize states, else None
        self.synthesis: Any = None
        # state id -> the NAME of the role it wears (read from the launched definition)
        self.state_roles: dict[str, str] = {}
        # the catalog the instance was launched with (None when none was attached): its role
        # connections are metered apart from the API's own interface (``catalog_usage``)
        self.roles: RoleCatalog | None = None
        # the Steps run this instance hosts (``run_pipeline``), else None
        self.run: PipelineRun | None = None

    def to_info(self) -> InstanceInfo:
        return self._info(
            source=self.source, conversation_count=len(self.conversation_ids)
        )


class ManagedAgent(_ManagedBase):
    """A managed agent instance running in a background thread."""

    instance_type = "agent"

    def __init__(
        self,
        instance_id: str,
        agent_type: str = "react",
        task: str = "",
        label: str = "",
        max_iterations: int = DEFAULT_AGENT_MAX_ITERATIONS,
    ) -> None:
        super().__init__(instance_id, label)
        self.agent_type = agent_type
        self.task = task
        self.thread: threading.Thread | None = None
        self.cancel = CancelToken()  # given to the run, which reads it between steps
        self.max_iterations = max_iterations
        self.result: Any = None  # RunResult
        self.error: str | None = None
        # Live conversation log, filled by the instance's ``LogFeed``
        self.conversation_log: list[dict[str, Any]] = []
        self._conv_lock = threading.Lock()

    def to_info(self) -> InstanceInfo:
        return self._info(agent_type=self.agent_type, task=self.task[:200])


ManagedInstance = ManagedFSM | ManagedAgent


def hosted_run(inst: ManagedInstance) -> ManagedAgent | PipelineRun | None:
    """What *inst* runs on a daemon thread, the holder of its ``thread``, ``cancel`` token and
    ``status``: the agent itself, the Steps run of an FSM, else ``None``."""
    return inst if isinstance(inst, ManagedAgent) else inst.run


def _new_instance_id() -> str:
    return str(uuid.uuid4())[:12]


def _meter(llm: Any) -> tuple[int, LLMUsage] | None:
    """``(id(llm), llm.usage())`` or None for an interface with no usable meter; never raises."""
    try:
        usage = llm.usage()
    except Exception:
        return None
    return (id(llm), usage) if isinstance(usage, LLMUsage) else None


def api_usage(api: Any) -> tuple[int, LLMUsage] | None:
    """``(id of the interface, its usage())`` for an API, or None.

    Read-only: only ``usage()`` is called, never ``reset_usage()`` (that moves
    the host's marker). An interface with no ``usage`` (a double) or a
    ``usage()`` that is not an ``LLMUsage`` reports none; never raises.
    """
    try:
        llm = api.get_llm_interface()
    except Exception:
        return None
    return _meter(llm)


def catalog_usage(catalog: RoleCatalog | None) -> list[tuple[int, LLMUsage]]:
    """``(id, usage())`` of each interface a role catalog has built so far, one per object.

    The calls of a role connection are not in the API's own meter. The caller de-duplicates
    by the ids against every other source (a connection may be the API's own interface, or
    shared by two catalogs). Read-only like ``api_usage``; ``[]`` for no catalog, a
    connection not built yet or a meter that cannot be read; never raises.
    """
    if catalog is None:
        return []
    try:
        interfaces = catalog.built_interfaces()
    except Exception:
        return []
    return [found for llm in interfaces if (found := _meter(llm)) is not None]
