"""``Runner``: the one host of resumable runs of one registry (One Graph plan 9ee64bbc step 12).

It starts runs of the executables a registry serves, indexes the OPEN ones (``running``: stopped
to wait and detached, their continuation in the event log, D-004, D-024) and wakes them. A run is
always ``arun`` or ``aresume`` of the registry entry; between two legs it is its log plus one
index entry, which ``load`` rebuilds in a new ``Runner``. No background task, thread, poll or timer.

Interface contract (D-006, D-034; each method is ``run_sync`` over its ``a`` twin; the full rules
are in ``docs/executables.md``):

- ``Runner(registry, *, context, max_live=DEFAULT_MAX_LIVE_RUNS)``: *context* runs every leg and
  holds an event log that stores values (``ValueError``; a path becomes ONE owned ``EventLog``);
  ``max_live`` (an int of at least 1) caps the indexed runs plus the starts in flight.
- ``start(executable_id, inputs=None)``: ``arun`` of the entry; over the cap ``failed/push_failed``
  and nothing starts (check and reservation are ONE lock hold); a ``running`` or ``aborted``
  result (the run is left open: a stop of a leg, D-039) is indexed.
- ``resume(handle, *, message=None)``: one ``aresume`` leg: a user message, or the approver asked
  again (only its yes runs the tool, D-033).
- ``notify(handle, notice, payload=None, *, correlation=None)``: the run is taken back with no step
  (``API.resume`` rebuilds its inbox), ``anotify`` there, detached again; a run the notice woke gets
  one leg (its result; ``running`` with ``detail["delivered"]`` when another process took the run
  before the leg: delivered, not driven), else ``None``: queued for a later wait, never an
  approval answer.
- ``publish(notice, payload=None, *, correlation=None)``: each indexed run that waits for it now
  (``notices.matches``), in turn, each in its own ``try``: ``{handle: result or Exception}``
  (a run another caller holds: its ``RunHeldError``, retry).
- ``load()``: each OPEN run of the log (``run/start``, no ``run/end``) is indexed by one take-back
  and probe with no step, up to the cap: ``{"loaded", "left", "lost", "failed"}`` (handles). A
  take-back never closes a run: ``lost`` (its body changed) stays open and unindexed (D-038).
- ``list_waiting()``; ``close()``: later calls raise ``ExecutableError``, an owned log closes once
  nothing is held. One caller holds a run at a time: ``notify`` or ``resume`` of a held run raises
  ``ExecutableError`` (retry after it). The index keeps a run while its log has no ``run/end``.
"""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from fsm_llm.aio import aoffload, run_sync
from fsm_llm.constants import DEFAULT_MAX_LIVE_RUNS
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.core.results import RunResult
from fsm_llm.engine.api import API
from fsm_llm.engine.api.calls import settle
from fsm_llm.engine.api.notices import awaited, matches, notice_entry
from fsm_llm.engine.context import RunContext
from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog, LogLockedError
from fsm_llm.runtime.checkpoint import run_marks

from .adapters import FsmBodyExecutable
from .protocol import Executable, ExecutableEvictedError, refuse_resume
from .registry import ExecutableRegistry
from .run_outcome import RunHeldError, _release, has_ended, held, taken

__all__ = ["Runner"]

T = TypeVar("T")
_LOAD_KEYS = ("loaded", "left", "lost", "failed")


@dataclass
class _Run:
    """One open run of the index: its executable, why it waits and, for a notice, what for."""

    target: str
    template: str | None = None  # the template identity its `run/start` logged
    reason: Reason | None = None
    wait: tuple[Any, dict[str, Any]] | None = None  # `notices.awaited`
    busy: bool = False  # a caller holds it
    lost: bool = False  # its body is not the registry's (D-038)


class Runner:
    """The one host of resumable runs of one registry (see the module docstring)."""

    def __init__(
        self,
        registry: ExecutableRegistry,
        *,
        context: RunContext,
        max_live: int = DEFAULT_MAX_LIVE_RUNS,
    ) -> None:
        if isinstance(max_live, bool) or not isinstance(max_live, int) or max_live < 1:
            raise ValueError(f"max_live must be an int of at least 1, got {max_live!r}")
        log = context.event_log
        if log is None or (isinstance(log, EventLog) and not log.stores_values):
            raise ValueError("a Runner needs an event log that stores values")
        if context.parent is not None:  # a child run keeps no continuation (D-042)
            raise ValueError(
                "a Runner needs a top-level context, not one naming a parent"
            )
        self._owns_log = not isinstance(log, EventLog)
        self._log = log if isinstance(log, EventLog) else EventLog(log)
        self._context = dataclasses.replace(context, event_log=self._log)
        self._registry = registry
        self._max_live = max_live
        self._lock = threading.Lock()  # a leaf: the index and the start count only
        self._runs: dict[str, _Run] = {}
        self._starting = 0
        self._closed = False

    def start(
        self, executable_id: str, inputs: Mapping[str, Any] | None = None
    ) -> RunResult:
        """The sync name of ``astart``."""
        return run_sync(self.astart(executable_id, inputs))

    async def astart(
        self, executable_id: str, inputs: Mapping[str, Any] | None = None
    ) -> RunResult:
        """Start a run of *executable_id* (see the module docstring)."""
        executable = self._registry.get(executable_id)
        with self._lock:
            self._check_open()
            full = len(self._runs) + self._starting >= self._max_live
            self._starting += 0 if full else 1  # the reservation, in the same hold
        if full:  # as a full `RunHost` refused one before
            detail = {"kind": executable.kind, "max_live": self._max_live}
            return RunResult(
                status=Status.FAILED, reason=Reason.PUSH_FAILED, detail=detail
            )
        try:
            result = await executable.arun(dict(inputs or {}), context=self._context)
        except BaseException:
            self._started(executable.id, None, None)
            raise
        # D-039: a stop leaves the run open, but only a run the log holds (D-051: a workflow
        # instance, a solve and any run that kept no continuation return `aborted` with a handle)
        left_open = result.status is Status.RUNNING or (
            result.status is Status.ABORTED
            and await aoffload(_is_open, self._log, result.handle)
        )
        handle = result.handle if left_open else None
        template = result.identity.template_identity if result.identity else None
        run = self._started(executable.id, template, handle)
        if run is None or handle is None:
            return result
        return await self._hold(handle, run, self._index(handle, run, result))

    def resume(self, handle: str, *, message: str | None = None) -> RunResult:
        """The sync name of ``aresume``."""
        return run_sync(self.aresume(handle, message=message))

    async def aresume(self, handle: str, *, message: str | None = None) -> RunResult:
        """One leg of the indexed run *handle* (see the module docstring)."""
        run = self._claim(handle)
        return await self._hold(handle, run, self._leg(handle, run, message))

    def notify(
        self,
        handle: str,
        notice: str,
        payload: Any = None,
        *,
        correlation: str | int | None = None,
    ) -> RunResult | None:
        """The sync name of ``anotify``."""
        return run_sync(self.anotify(handle, notice, payload, correlation=correlation))

    async def anotify(
        self,
        handle: str,
        notice: str,
        payload: Any = None,
        *,
        correlation: str | int | None = None,
    ) -> RunResult | None:
        """Give the indexed run *handle* one notice (see the module docstring)."""
        entry = notice_entry(notice, payload, correlation)  # ValueError, nothing held
        run = self._claim(handle)
        return await self._hold(handle, run, self._deliver(handle, run, entry, False))

    def publish(
        self, notice: str, payload: Any = None, *, correlation: str | int | None = None
    ) -> dict[str, RunResult | Exception]:
        """The sync name of ``apublish``."""
        return run_sync(self.apublish(notice, payload, correlation=correlation))

    async def apublish(
        self, notice: str, payload: Any = None, *, correlation: str | int | None = None
    ) -> dict[str, RunResult | Exception]:
        """Give a notice to every run that waits for it (see the module docstring)."""
        entry = notice_entry(notice, payload, correlation)
        with self._lock:
            self._check_open()
            receivers = [h for h, run in self._runs.items() if _waits_for(run, entry)]
        results: dict[str, RunResult | Exception] = {}
        for handle in receivers:
            with self._lock:  # still waiting for it: hold it, or say who does (D-044)
                run = self._runs.get(handle)
                if run is None or not _waits_for(run, entry):
                    continue
                if run.busy:
                    results[handle] = held(handle)
                    continue
                run.busy = True
            work = self._deliver(handle, run, entry, True)
            try:  # one run's failure never keeps the others from theirs
                woke = await self._hold(handle, run, work)
            except Exception as error:
                logger.warning(f"Runner: notice {notice!r} for run {handle} failed")
                results[handle] = error
            else:
                if woke is not None:
                    results[handle] = woke
        return results

    def load(self) -> dict[str, list[str]]:
        """The sync name of ``aload``."""
        return run_sync(self.aload())

    async def aload(self) -> dict[str, list[str]]:
        """Index the open runs of the event log (see the module docstring)."""
        with self._lock:
            self._check_open()
        report: dict[str, list[str]] = {key: [] for key in _LOAD_KEYS}
        for handle in await aoffload(self._log.conversation_ids):
            try:  # the generator opens and reads on the worker
                start, end = await aoffload(run_marks, self._log.read(handle))
            except Exception as error:
                _left(report, handle, error)
                continue
            if start is None or end is not None:
                continue  # no run, or one that ended
            with self._lock:
                self._check_open()
                if handle in self._runs:
                    continue
                if len(self._runs) + self._starting >= self._max_live:
                    report["left"].append(handle)
                    continue
                run = self._runs[handle] = _Run(
                    str(start.get("target")), start.get("template_identity"), busy=True
                )
            try:
                lost = await self._hold(handle, run, self._probe(handle, run))
            except Exception as error:  # e.g. no such executable now, or held elsewhere
                with self._lock:
                    if self._runs.get(handle) is run and not run.busy:
                        del self._runs[handle]
                _left(report, handle, error)
                continue
            report["lost" if lost else "loaded"].append(handle)
        return report

    def list_waiting(self) -> dict[str, dict[str, Any]]:
        """The indexed runs no caller holds (see the module docstring)."""
        with self._lock:
            return {h: _listed(run) for h, run in self._runs.items() if not run.busy}

    def close(self) -> None:
        """Refuse later calls and forget the index; an owned log closes once nothing is held."""
        with self._lock:
            self._closed = True
            self._runs = {h: run for h, run in self._runs.items() if run.busy}
        self._close_if_idle()

    def _check_open(self) -> None:  # under `_lock`
        if self._closed:
            raise ExecutableError("this Runner is closed")

    # DECISION plan-2026-12-11T071623-9ee64bbc/D-034
    # ONE caller holds a run at a time (`busy`, set and cleared under the leaf lock): a take-back,
    # a leg or a probe. Another `notify` or `resume` of a held run raises (retry after it) and a
    # broadcast names it in its result (D-044). Do NOT hand a notice to the API of a run another caller drives (its settle
    # holds the root's settle mark, the leg's detach is then refused and closing that API ENDS the
    # conversation the notice was meant to wake), do NOT queue it in the Runner instead (a second
    # inbox, in memory: D-007 rejected it), do NOT read what a run waits for from `RunResult.detail`
    # (library code never branches on it: a take-back reads it), and do NOT step a run to probe it
    # (`load` calls no model, asks no approver and runs no tool). See decisions.md D-034.
    def _claim(self, handle: str) -> _Run:
        """Hold the indexed run *handle* for this caller (``ExecutableError``: none, or held)."""
        with self._lock:
            self._check_open()
            run = self._runs.get(handle)
            if run is None:
                raise ExecutableError(f"run {handle!r} is not indexed")
            if run.busy:
                raise held(handle)
            run.busy = True
        return run

    def _started(
        self, target: str, template: str | None, handle: str | None
    ) -> _Run | None:
        """Turn a start's reservation into an index entry this caller holds, or give it back."""
        with self._lock:
            self._starting -= 1
            run = None
            if handle is not None and not self._closed:
                run = self._runs[handle] = _Run(target, template, busy=True)
        if run is None:
            self._close_if_idle()
        return run

    async def _hold(self, handle: str, run: _Run, work: Awaitable[T]) -> T:
        """Await *work* on the run this caller holds, then let it go: it leaves the index once its
        log holds its ``run/end`` (read after the work, whatever it returned or raised)."""
        ended = False
        try:
            outcome = await work
            ended = await aoffload(_ended, self._log, handle)
            return outcome
        except BaseException:
            ended = _ended(self._log, handle)  # no await: a cancel skips the let-go
            raise
        finally:
            with self._lock:
                run.busy = False
                gone = ended or run.lost or self._closed
                if gone and self._runs.get(handle) is run:
                    del self._runs[handle]
            self._close_if_idle()

    def _close_if_idle(self) -> None:
        """Close an owned log once the Runner is closed and nothing holds a run or a start."""
        with self._lock:
            busy = self._starting or any(run.busy for run in self._runs.values())
            idle = self._closed and not busy
        if idle and self._owns_log:
            self._log.close()

    def _executable(self, run: _Run) -> Executable:
        """The executable *run* started on: its logged template (current or retained), else the
        greatest version of its id (``taken`` then lets the instance identity decide, D-038)."""
        try:
            return self._registry.get_by_template(run.template or "")
        except ExecutableEvictedError:
            return self._registry.get(run.target)

    async def _taken_api(
        self, handle: str, run: _Run, use: Callable[[API], Awaitable[T]]
    ) -> T | RunResult:
        """Take the held run back into an API of its own WITHOUT a step, ``use`` it, let it go:
        ``taken`` (``close=False``: a body that no longer rebuilds returns ``failed/run_lost`` and
        leaves the run open), then ``API.resume`` (``held`` for a lock held elsewhere); detached and
        closed on every path."""
        executable = self._executable(run)
        if not isinstance(executable, FsmBodyExecutable):
            refuse_resume(run.target, executable.kind)
        instance = await taken(executable, self._log, handle, close=False)
        if isinstance(instance, RunResult):
            run.lost = True  # left open in the log, no longer served here
            return instance
        api = instance._open_api(self._context)
        resumed = False
        try:
            try:
                await aoffload(api.resume, handle)
            except LogLockedError as error:
                raise held(handle) from error
            resumed = True
            return await use(api)
        finally:
            _release(api, handle if resumed else None, detach=True)

    async def _leg(self, handle: str, run: _Run, message: str | None) -> RunResult:
        """One ``aresume`` leg of the held run, indexed by its result."""
        exe = self._executable(run)
        result = await exe.aresume(handle, context=self._context, message=message)
        return await self._index(handle, run, result)

    async def _index(self, handle: str, run: _Run, result: RunResult) -> RunResult:
        """*result* of a leg of the held run; a ``running`` one records why it waits and, for a
        notice, what for (``_probe``: one that raises leaves it unknown; the result stands)."""
        running = result.status is Status.RUNNING
        run.reason, run.wait = result.reason if running else None, None
        if run.reason is Reason.AWAITING_NOTICE:
            try:
                await self._probe(handle, run)
            except Exception as error:  # e.g. the log was taken elsewhere at once
                logger.warning(
                    f"Runner: no probe of run {handle} ({type(error).__name__})"
                )
        return result

    async def _deliver(
        self, handle: str, run: _Run, entry: dict[str, Any], broadcast: bool
    ) -> RunResult | None:
        """Give the held run one notice; when its wait took it, drive it one leg (its result)."""

        async def give(api: API) -> bool:
            found = awaited(api, handle)
            if broadcast and (found is None or not matches(entry, *found)):
                return False  # it does not wait for this one now: a broadcast is kept by nobody
            await api.anotify(handle, **entry)
            return found is not None and api.get_suspension(handle) is None

        woke = await self._taken_api(handle, run, give)
        if isinstance(woke, RunResult) or not woke:
            return woke or None  # lost (left open), or nothing it takes now
        run.reason, run.wait = None, None  # the wait took it: a failed leg leaves none
        try:
            return await self._leg(handle, run, None)
        except RunHeldError:  # taken elsewhere since: delivered, not driven (D-044)
            return RunResult(
                status=Status.RUNNING, handle=handle, detail={"delivered": True}
            )

    async def _probe(self, handle: str, run: _Run) -> bool:
        """Read why the held run waits and for what (one take-back, no step); True when lost."""

        async def read(api: API) -> tuple[Reason | None, Any]:
            if api.get_suspension(handle) is Reason.AWAITING_NOTICE:
                # a notice its log holds (a death between its send and its settle): no step
                await settle(api, handle, wake=True, waiting_only=True)
            return api.get_suspension(handle), awaited(api, handle)

        found = await self._taken_api(handle, run, read)
        if isinstance(found, RunResult):
            return True
        run.reason, run.wait = found
        return False


def _waits_for(run: _Run, entry: Mapping[str, Any]) -> bool:
    """True when the last known wait of *run* takes the notice *entry*."""
    return run.wait is not None and matches(entry, *run.wait)


def _listed(run: _Run) -> dict[str, Any]:
    """One entry of ``list_waiting``: the notice name and correlation value of a wait, if any."""
    config, data = run.wait or (None, {})
    notice = config.notice if config is not None else None
    view = {"target": run.target, "reason": run.reason, "notice": notice}
    return {**view, "correlation": next(iter(data.values()), None)}


def _is_open(log: EventLog, handle: str | None) -> bool:
    """True when *log* holds a ``run/start`` of *handle* and no ``run/end``; False for no handle
    and, with one WARNING, for a log that cannot be read (the run is then left to ``load``)."""
    if handle is None:
        return False
    try:
        start, end = run_marks(log.read(handle))
    except Exception as error:
        logger.warning(
            f"Runner: the log of run {handle} is unreadable ({type(error).__name__})"
        )
        return False
    return start is not None and end is None


def _ended(log: EventLog, handle: str) -> bool:
    """``has_ended``, False when the log cannot be read (the run stays indexed, one WARNING)."""
    try:
        return has_ended(log, handle)
    except Exception as error:
        logger.warning(
            f"Runner: the log of run {handle} is unreadable ({type(error).__name__})"
        )
        return False


def _left(report: dict[str, list[str]], handle: str, error: Exception) -> None:
    """Report a run ``load`` leaves in the log unindexed (one WARNING, the type only)."""
    logger.warning(f"Runner: run {handle} is left in the log ({type(error).__name__})")
    report["failed"].append(handle)
