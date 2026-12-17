"""``RunTable``: the state a ``Runner`` and its parts share, and what the parts call back.

A ``Runner`` is composed of four parts, each in a module of its own: ``RunEnds``
(``runner_ends.py``), ``ChildHost`` (``runner_children.py``), ``Spawns`` (``runner_sites.py``) and
``TeamBoard`` (``team.py``), beside its ``TreePolicy`` (``runner_trees.py``). They share ONE table
and reach the ``Runner`` itself only through ``Driver``.

Interface contract (module private to ``engine.executables``):

- ``RunTable(max_live)``: ``runs`` (the index), ``hosts`` (the children hosted now), ``owed`` (child
  handle to parent handle: a ``call_done`` not delivered yet) and ``ending`` (the runs that end
  ``aborted/cancelled`` as soon as nothing holds them). All of them, and the count of starts in
  flight, are read and written under ``lock``, a LEAF: nothing is awaited, logged to the event log
  or locked while it is held. ``check_open`` and ``full`` are called with the lock held; every other
  method takes it itself. The reservation count and the closed flag are written here only.
- ``reserve() -> bool``: check that the Runner is open (``ExecutableError``) and below ``max_live``
  and reserve one start, in ONE hold; False at the cap. A reservation ends in ``started`` or in
  ``unreserve``.
- ``started(target, template, handle, *, parent, context) -> Run | None``: turn a reservation into
  an index entry the caller holds, or give it back (no handle, or the table is shut).
- ``shut()``: refuse later calls and forget every run no caller holds.
- ``idle() -> bool``: shut, with no start in flight and no run held.
- ``served() -> set[str] | None``: the runs that keep their tree alive: indexed, hosted or owed a
  ``call_done``; ``None`` while a start is in flight (that run is not in the index yet).
- ``waits_for(run, entry)`` and ``listed(run)``: whether the last known wait of *run* takes a
  notice, and *run* as an entry of ``Runner.list_waiting``.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from fsm_llm.core.codes import MessageSource, Reason
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.core.results import RunResult
from fsm_llm.engine.api.notices import matches
from fsm_llm.engine.context import CancelToken, RunContext

if TYPE_CHECKING:
    from fsm_llm.engine.api import API

__all__ = ["Driver", "Host", "Run", "RunTable", "listed", "waits_for"]

T = TypeVar("T")

#: A run in one of these waits is answered by its approver or its user alone, never by a notice of
#: another run (plan b437dce8 D-016): ``Runner`` refuses a run notice to it, and a ``call_done``
#: stays owed (no WARNING per touch) until the parent is somewhere else.
NOT_FOR_RUNS = frozenset({Reason.AWAITING_APPROVAL, Reason.NEEDS_USER_INPUT})


@dataclass
class Run:
    """One open run of the index: its executable, why it waits and, for a notice, what for."""

    target: str
    template: str | None = None  # the template identity its `run/start` logged
    reason: Reason | None = None
    wait: tuple[Any, dict[str, Any]] | None = None  # `notices.awaited`
    deadline: float | None = (
        None  # `notices.deadline` of its wait, when it has a timeout
    )
    busy: bool = False  # a caller holds it
    lost: bool = False  # its body is not the registry's (D-038)
    parent: str | None = (
        None  # the run that spawned it (``call.spawn``): owed its ``call_done``
    )
    context: RunContext | None = None  # a spawned run's own; None is the Runner's
    executable: Any = None  # a spawned inline graph's own; None is the registry's


@dataclass
class Host:
    """One hosted child: its cancel token and the thread or task that runs it."""

    handle: str
    token: CancelToken
    parent: str | None = None
    done: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    task: asyncio.Task[None] | None = None


def waits_for(run: Run, entry: Mapping[str, Any]) -> bool:
    """True when the last known wait of *run* takes the notice *entry*."""
    return run.wait is not None and matches(entry, *run.wait)


def listed(run: Run) -> dict[str, Any]:
    """One entry of ``list_waiting``: the notice name (a list of names for a several-notice
    wait) and correlation value of a wait, if any."""
    config, data = run.wait or (None, {})
    notice: Any = None
    if config is not None:  # one name, or the list of a several-notice wait
        notice = list(config.notice_names) if config.is_multi else config.notice
    view = {"target": run.target, "reason": run.reason, "notice": notice}
    return {**view, "correlation": next(iter(data.values()), None)}


class RunTable:
    """The shared state of one ``Runner`` and the leaf lock over it (see the module docstring)."""

    def __init__(self, max_live: int) -> None:
        self.lock = threading.Lock()
        self.runs: dict[str, Run] = {}
        self.hosts: dict[str, Host] = {}
        self.owed: dict[str, str] = {}
        self.ending: set[str] = set()
        self.max_live = max_live
        self._starting = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def check_open(self) -> None:  # under `lock`
        if self._closed:
            raise ExecutableError("this Runner is closed")

    def full(self) -> bool:  # under `lock`
        return len(self.runs) + self._starting >= self.max_live

    def reserve(self) -> bool:
        with self.lock:
            self.check_open()
            if self.full():
                return False
            self._starting += 1
            return True

    def unreserve(self) -> None:
        with self.lock:
            self._starting -= 1

    def started(
        self,
        target: str,
        template: str | None,
        handle: str | None,
        *,
        parent: str | None = None,
        context: RunContext | None = None,
    ) -> Run | None:
        with self.lock:
            self._starting -= 1
            if handle is None or self._closed:
                return None
            run = self.runs[handle] = Run(
                target, template, busy=True, parent=parent, context=context
            )
            return run

    def shut(self) -> None:
        with self.lock:
            self._closed = True
            self.runs = {h: run for h, run in self.runs.items() if run.busy}

    def idle(self) -> bool:
        with self.lock:
            busy = self._starting or any(run.busy for run in self.runs.values())
            return self._closed and not busy

    def served(self) -> set[str] | None:
        with self.lock:
            if self._starting:
                return None
            return {*self.runs, *self.hosts, *self.owed, *self.owed.values()}

    def owe(self, child: str, parent: str) -> None:
        """Record that *child* ended and its spawner is owed ``call_done``."""
        with self.lock:
            self.owed[child] = parent


class Driver(Protocol):
    """What the parts of a ``Runner`` call back on it: whatever drives or takes back a run."""

    def _open_run(self, handle: str) -> bool: ...

    def _close_if_idle(self) -> None: ...

    def _forget_roots(self) -> None: ...

    def _resume_open_child(self, handle: str, run: Run) -> None: ...

    async def _begin(
        self,
        executable: Any,
        inputs: Mapping[str, Any],
        context: RunContext,
        *,
        parent: str | None = None,
        handle: str | None = None,
        on_start: Any = None,
    ) -> RunResult: ...

    async def _hold(self, handle: str, run: Run, work: Awaitable[T]) -> T: ...

    async def _leg(self, handle: str, run: Run, message: str | None) -> RunResult: ...

    async def _taken_api(
        self, handle: str, run: Run, use: Callable[[API], Awaitable[T]]
    ) -> T | RunResult: ...

    async def anotify(
        self,
        handle: str,
        notice: str,
        payload: Any = None,
        *,
        correlation: str | int | None = None,
        source: MessageSource | str = MessageSource.USER,
    ) -> RunResult | None: ...
