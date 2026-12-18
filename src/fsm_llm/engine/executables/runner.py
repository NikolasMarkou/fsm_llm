"""``Runner``: the one host of resumable runs of one registry (One Graph plan 9ee64bbc step 12).

It starts runs of the executables a registry serves, indexes the OPEN ones (``running``: stopped
to wait and detached, their continuation in the event log, D-004, D-024) and wakes them. A run is
always ``arun`` or ``aresume`` of the registry entry; between two legs it is its log plus one
index entry, which ``load`` rebuilds in a new ``Runner``. The ENGINE starts no task, thread, poll or
timer, and neither does a run that does not spawn: a wait's ``timeout_seconds`` deadline (plan
b437dce8 step 7, D-003) is checked when the run is touched, and by ``expire``, which the host calls
when it wants to sweep. The one thing a ``Runner`` itself hosts in the background is a run a
``call`` state SPAWNED (plan b437dce8 step 11, D-001): its own asyncio task (an async caller) or
worker thread (a sync caller), tracked in a table under the leaf lock, that ``close``/``aclose``
cancels and joins. The rules of spawned runs and of ``call_done`` are in ``runner_children.py``;
the parts a ``Runner`` is composed of are listed in ``runner_table.py``.

Interface contract (D-006, D-034; a method that does work is ``run_sync`` over its ``a`` twin,
except ``close``/``aclose``, which are separate bodies, and the sync-only ``list_waiting``,
``take_result`` and ``drop_runs``; the full rules are in ``docs/executables.md``):

- ``Runner(registry, *, context, max_live=DEFAULT_MAX_LIVE_RUNS, team=False)``: *context* runs every
  leg and holds an event log that stores values (``ValueError``; a path becomes ONE owned
  ``EventLog``); ``team=True`` gives the runs of each tree the ``team_*`` tools and one shared
  memory (``team.py``);
  ``max_live`` (an int of at least 1) caps the indexed runs plus the starts in flight.
- ``start(executable_id, inputs=None)``: ``arun`` of the entry; over the cap ``failed/push_failed``
  and nothing starts (check and reservation are ONE lock hold); a ``running`` or ``aborted``
  result (the run is left open: a stop of a leg, D-039) is indexed.
- ``resume(handle, *, message=None)``: one ``aresume`` leg: a user message, or the approver asked
  again (only its yes runs the tool, D-033).
- ``notify(handle, notice, payload=None, *, correlation=None, source=MessageSource.USER)``: the run is taken back with no step
  (``API.resume`` rebuilds its inbox), ``anotify`` there, detached again; a run the notice woke gets
  one leg (its result; ``running`` with ``detail["delivered"]`` when another process took the run
  before the leg: delivered, not driven), else ``None``: queued for a later wait, never an
  approval answer. ``source`` (a ``MessageSource``) is passed to ``API.notify``: a ``run`` notice is
  labelled untrusted data, and a run whose last observed reason is ``awaiting_approval`` or
  ``needs_user_input`` refuses it before it is taken back (``FSMError``, one WARNING, nothing
  queued or logged; plan b437dce8 D-016).
- ``publish(notice, payload=None, *, correlation=None, source=MessageSource.USER)``: each indexed run that waits for it now
  (``notices.matches``), in turn, each in its own ``try``: ``{handle: result or Exception}``
  (a run another caller holds: its ``RunHeldError``, retry).
- ``expire()``: the sweep of spent wait deadlines, by the host's call: each indexed run that
  waits with a ``deadline`` the clock reached (``wait.expired``) is taken back, its wait ends
  ``failed/budget_spent`` (``settle_wait``: the ``on_timeout`` edge then routes it) and it gets
  one leg, each in its own ``try``: ``{handle: result or Exception}`` (a run another caller
  holds: its ``RunHeldError``, retry). A notice or ``resume`` that touches a run checks its
  deadline first too, and ``load`` settles a spent wait at the take-back with no leg and no
  model call (the run stays due: the next ``expire``, or a ``resume``, gives it its leg).
- ``load(*, drive=True)``: each OPEN run of the log (``run/start``, no ``run/end``) is indexed by one take-back
  and probe with no step, up to the cap: ``{"loaded", "left", "lost", "failed"}`` (handles). A
  take-back never closes a run: ``lost`` (its body changed) stays open and unindexed (D-038).
  After the probe, an open SPAWNED child that waits on no record and for no user message, and
  whose spawner is still open, gets one hosted leg (it makes model calls), and every ``call_done``
  the logs owe an open parent is delivered. ``drive=False`` does neither (a host that only lists
  what waits: no leg and no model call).
- ``aspawn(...)`` and ``take_result(handle)`` (``runner_children.py``): what ``settle_spawn`` calls
  to start a spawned child, and the result of a leg the Runner drove for a run on its own account
  (a child's first leg, a parent a ``call_done`` woke).
- ``drain(max_seconds=None)``: wait until no spawned run is hosted here (a host that is about to
  exit; ``close`` cancels them instead).
- A spawned run does not outlive its spawner (``runner_ends.py``): when a run ends, the open runs
  it spawned end ``aborted/cancelled``, transitively, and ``load`` closes an open run whose spawner
  has ended instead of indexing it.
- ``list_waiting()``; ``close()`` / ``aclose()``: later calls raise ``ExecutableError``, children
  are stopped and joined (bounded), an owned log closes once nothing is held. One caller holds a
  run at a time: ``notify`` or ``resume`` of a held run raises ``ExecutableError`` (retry after
  it). The index keeps a run while its log has no ``run/end``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, TypeVar, cast

from fsm_llm.aio import aoffload, run_sync
from fsm_llm.constants import DEFAULT_MAX_LIVE_RUNS
from fsm_llm.core.codes import MessageSource, Reason, Status
from fsm_llm.core.definitions import FSMError
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.core.results import RunResult
from fsm_llm.engine.api import API
from fsm_llm.engine.api.calls import settle
from fsm_llm.engine.api.notices import awaited, deadline, matches, notice_entry
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.kinds.wait import expired
from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog, LogLockedError
from fsm_llm.runtime.checkpoint import run_marks

from .adapters import GraphExecutable
from .protocol import Executable, ExecutableEvictedError, refuse_resume
from .registry import ExecutableRegistry
from .run_outcome import RunHeldError, _release, held, taken, wear
from .runner_children import ChildHost
from .runner_ends import RunEnds
from .runner_sites import Spawns
from .runner_table import NOT_FOR_RUNS, Run, RunTable, listed, waits_for
from .runner_trees import TreePolicy
from .team import TeamBoard, TeamTree

__all__ = ["Runner"]

T = TypeVar("T")
_LOAD_KEYS = ("loaded", "left", "lost", "failed")


class Runner:
    """The one host of resumable runs of one registry (see the module docstring)."""

    def __init__(
        self,
        registry: ExecutableRegistry,
        *,
        context: RunContext,
        max_live: int = DEFAULT_MAX_LIVE_RUNS,
        team: bool = False,
    ) -> None:
        if not isinstance(team, bool):
            raise ValueError(f"team must be a bool, got {team!r}")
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
        # the Runner is the host of every run it starts: a `call` state that spawns asks it
        self._context = dataclasses.replace(context, event_log=self._log, runner=self)
        self._registry = registry
        self._table = table = RunTable(max_live)
        self._tree = tree = (TeamTree if team else TreePolicy)(self._log, self._context)
        self._ends = ends = RunEnds(table, self._log)
        self._children = ChildHost(self, table, self._log, self._context, ends)
        self._spawns = Spawns(
            self, table, self._log, self._context, registry, ends, self._children, tree
        )
        self._board = TeamBoard(self, table, self._log, ends, tree)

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
        if not self._table.reserve():  # at the cap: refuse the start
            detail = {"kind": executable.kind, "max_live": self._table.max_live}
            return RunResult(
                status=Status.FAILED, reason=Reason.PUSH_FAILED, detail=detail
            )
        handle = self._tree.new_root_handle(executable)
        context = self._context
        if (
            handle is not None
        ):  # the run's tools are bound to its id, so it is minted here
            context = await aoffload(self._tree.context_for, context, handle, None)
        return await self._begin(executable, dict(inputs or {}), context, handle=handle)

    async def _begin(
        self,
        executable: Executable,
        inputs: Mapping[str, Any],
        context: RunContext,
        *,
        parent: str | None = None,
        handle: str | None = None,
        on_start: Any = None,
    ) -> RunResult:
        """The first leg of a new run whose start the caller already reserved (``astart``, and a
        spawned child, which names its *parent*, the *handle* it takes and its *on_start* seam)."""
        try:
            if parent is None and handle is None:
                result = await executable.arun(dict(inputs), context=context)
            else:  # a spawned child is a root run of its own, resumable (D-042 is for pushed frames)
                assert isinstance(executable, GraphExecutable)
                result = await executable.instantiate().arun(
                    dict(inputs),
                    context=context,
                    resumable=True,
                    handle=handle,
                    on_start=on_start,
                )
        except BaseException:
            self._started(executable.id, None, None)
            raise
        # D-039: a stop leaves the run open, but only a run the log holds (D-051: a solve
        # and any run that kept no continuation return `aborted` with a handle)
        left_open = result.status is Status.RUNNING or (
            result.status is Status.ABORTED
            and await aoffload(_is_open, self._log, result.handle)
        )
        child = result.handle if left_open else None
        template = result.identity.template_identity if result.identity else None
        run = self._started(
            executable.id,
            template,
            child,
            parent=parent,
            context=context if parent is not None or handle is not None else None,
        )
        if run is not None and parent is not None:
            run.executable = executable
        if not left_open and result.handle is not None:
            # it ended and joins nobody: what it spawned ends with it
            await aoffload(self._ends.stop_children_of, result.handle)
        if run is None or child is None:
            return result
        return await self._hold(child, run, self._index(child, run, result))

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
        source: MessageSource | str = MessageSource.USER,
    ) -> RunResult | None:
        """The sync name of ``anotify``."""
        return run_sync(
            self.anotify(
                handle, notice, payload, correlation=correlation, source=source
            )
        )

    async def anotify(
        self,
        handle: str,
        notice: str,
        payload: Any = None,
        *,
        correlation: str | int | None = None,
        source: MessageSource | str = MessageSource.USER,
    ) -> RunResult | None:
        """Give the indexed run *handle* one notice (see the module docstring)."""
        entry = notice_entry(
            notice, payload, correlation, source
        )  # ValueError, nothing held
        run = self._claim(handle)
        return await self._hold(handle, run, self._deliver(handle, run, entry, False))

    def publish(
        self,
        notice: str,
        payload: Any = None,
        *,
        correlation: str | int | None = None,
        source: MessageSource | str = MessageSource.USER,
    ) -> dict[str, RunResult | Exception]:
        """The sync name of ``apublish``."""
        return run_sync(
            self.apublish(notice, payload, correlation=correlation, source=source)
        )

    async def apublish(
        self,
        notice: str,
        payload: Any = None,
        *,
        correlation: str | int | None = None,
        source: MessageSource | str = MessageSource.USER,
    ) -> dict[str, RunResult | Exception]:
        """Give a notice to every run that waits for it (see the module docstring)."""
        entry = notice_entry(notice, payload, correlation, source)

        def work(handle: str, run: Run) -> Awaitable[RunResult | None]:
            return self._deliver(handle, run, entry, True)

        return await self._each(lambda run: waits_for(run, entry), work, notice)

    def expire(self) -> dict[str, RunResult | Exception]:
        """The sync name of ``aexpire``."""
        return run_sync(self.aexpire())

    async def aexpire(self) -> dict[str, RunResult | Exception]:
        """Settle every indexed run whose wait deadline passed (see the module docstring)."""
        return await self._each(
            lambda run: expired(run.deadline), self._expire, "its deadline"
        )

    async def _each(
        self,
        due: Callable[[Run], bool],
        work: Callable[[str, Run], Awaitable[RunResult | None]],
        what: str,
    ) -> dict[str, RunResult | Exception]:
        """Run *work* on each indexed run for which *due* holds, in turn, each in its own ``try``
        (one run's failure never keeps the others from theirs): ``{handle: result or error}``; a
        run another caller holds is its ``RunHeldError`` (D-044)."""
        table = self._table
        with table.lock:
            table.check_open()
            receivers = [h for h, run in table.runs.items() if due(run)]
        results: dict[str, RunResult | Exception] = {}
        for handle in receivers:
            with table.lock:  # still due: hold it, or say who does (D-044)
                run = table.runs.get(handle)
                if run is None or handle in table.ending or not due(run):
                    continue
                if run.busy:
                    results[handle] = held(handle)
                    continue
                run.busy = True
            try:
                woke = await self._hold(handle, run, work(handle, run))
            except Exception as error:
                logger.warning(f"Runner: {what} for run {handle} failed")
                results[handle] = error
            else:
                if woke is not None:
                    results[handle] = woke
        return results

    def load(self, *, drive: bool = True) -> dict[str, list[str]]:
        """The sync name of ``aload``."""
        return run_sync(self.aload(drive=drive))

    async def aload(self, *, drive: bool = True) -> dict[str, list[str]]:
        """Index the open runs of the event log (see the module docstring)."""
        table = self._table
        with table.lock:
            table.check_open()
        report: dict[str, list[str]] = {key: [] for key in _LOAD_KEYS}
        ended_children: list[tuple[str, str]] = []
        for handle in await aoffload(self._log.conversation_ids):
            try:  # the generator opens and reads on the worker
                start, end = await aoffload(run_marks, self._log.read(handle))
            except Exception as error:
                _left(report, handle, error)
                continue
            if start is None:
                continue  # no run
            spawner = start.get("parent") if start.get("source") == "run" else None
            if (
                end is not None
            ):  # one that ended: a spawned one owes its spawner `call_done`
                if isinstance(spawner, str):
                    ended_children.append((handle, spawner))
                continue
            if isinstance(spawner, str) and await aoffload(
                self._ends.orphaned, spawner
            ):
                if drive:  # it does not outlive its spawner: closed, never indexed
                    await aoffload(self._ends.stop_run, handle)
                continue
            with table.lock:
                table.check_open()
                if handle in table.runs or handle in table.hosts:
                    continue  # indexed, or a child this Runner is hosting right now
                if table.full():
                    report["left"].append(handle)
                    continue
                run = table.runs[handle] = Run(
                    str(start.get("target")),
                    start.get("template_identity"),
                    busy=True,
                    parent=spawner if isinstance(spawner, str) else None,
                )
                if (
                    run.parent is not None
                ):  # a child of the log: one level below the root
                    depth = start.get("depth")
                    run.context = self._children.child_context(
                        run.parent, depth if isinstance(depth, int) else 1
                    )
            try:
                lost = await self._hold(
                    handle, run, self._loaded(handle, run, start.get("site"))
                )
            except Exception as error:  # e.g. no such executable now, or held elsewhere
                with table.lock:
                    if table.runs.get(handle) is run and not run.busy:
                        del table.runs[handle]
                _left(report, handle, error)
                continue
            report["lost" if lost else "loaded"].append(handle)
            if drive and run.parent is not None and not lost and run.reason is None:
                stop = await aoffload(self._children.child_stop, handle, run.parent)
                if stop is False:
                    self._resume_open_child(handle, run)
                elif isinstance(stop, Reason):
                    run.reason = stop
        if not drive:
            return report
        with table.lock:
            for child, spawner in ended_children:
                if (
                    spawner in table.runs
                ):  # its spawner is open: `call_done` may be owed
                    table.owed.setdefault(child, spawner)
        await self._children.flush_owed()
        return report

    async def _loaded(self, handle: str, run: Run, site: Any) -> bool:
        """The take-back of a run ``aload`` indexed; True when lost. A run spawned from a *site*
        is first read off its spawner (its inline graph, its role)."""
        run.context = await aoffload(
            self._tree.context_for, run.context or self._context, handle, run.parent
        )
        if isinstance(site, Mapping):
            await self._spawns.reload_site(handle, run, site)
        return await self._probe(handle, run)

    def list_waiting(self) -> dict[str, dict[str, Any]]:
        """The indexed runs no caller holds (see the module docstring)."""
        with self._table.lock:
            runs = self._table.runs
            return {h: listed(run) for h, run in runs.items() if not run.busy}

    def close(self) -> None:
        """Refuse later calls and forget the index; an owned log closes once nothing is held."""
        self._table.shut()
        self._children.stop()
        self._close_if_idle()

    async def aclose(self) -> None:
        """The async twin of ``close``: tokens set, threads joined and tasks awaited (bounded)."""
        self._table.shut()
        await self._children.astop()
        self._close_if_idle()

    def drain(self, max_seconds: float | None = None) -> bool:
        """The sync name of ``adrain``."""
        return run_sync(self.adrain(max_seconds))

    async def adrain(self, max_seconds: float | None = None) -> bool:
        """Wait until no spawned run is hosted here (see the module docstring)."""
        return await self._children.adrain(max_seconds)

    def take_result(self, handle: str) -> RunResult | None:
        """The result a leg the Runner drove on its own account left for the run *handle*, once."""
        return self._children.take_result(handle)

    async def aspawn(
        self,
        parent_handle: str,
        executable_id: str,
        inputs: Mapping[str, Any],
        *,
        handle: str,
        inbox: Sequence[Mapping[str, Any]] = (),
        member: str | None = None,
        context: Any = None,
        site: Mapping[str, Any] | None = None,
    ) -> Reason | None:
        """Start *executable_id* as a run of its own for the run *parent_handle* (the rules are in
        ``runner_children``)."""
        return await self._spawns.aspawn(
            parent_handle,
            executable_id,
            inputs,
            handle=handle,
            inbox=inbox,
            member=member,
            context=context,
            site=site,
        )

    async def aspawn_all(
        self,
        parent_handle: str,
        requests: Sequence[Mapping[str, Any]],
        *,
        context: Any = None,
    ) -> list[Reason | None]:
        """Start several runs for the run *parent_handle* at once (see ``runner_sites``)."""
        return await self._spawns.aspawn_all(parent_handle, requests, context=context)

    def drop_runs(self, handles: Sequence[str]) -> None:
        """Let go of runs a decided join no longer waits for (see ``runner_sites``)."""
        self._spawns.drop_runs(handles)

    def _resume_open_child(self, handle: str, run: Run) -> None:
        """Host one leg of an open spawned child ``load`` indexed that waits for nothing (it was
        killed mid-run, or stopped by a token that died with its process): the run resumes
        itself, as any child does. A child that waits for a notice, an approval or a message
        stays indexed for the caller that answers it."""
        try:
            held_run = self._claim(handle)
        except ExecutableError:
            return  # taken meanwhile: its holder drives it
        try:
            self._children.host_resumed(handle, held_run)
        except BaseException:
            with (
                self._table.lock
            ):  # no host started (closed): the run is nobody's, as before
                held_run.busy = False
            raise

    def _open_run(self, handle: str) -> bool:
        """``_is_open`` of this Runner's log (a worker call)."""
        return _is_open(self._log, handle)

    # DECISION plan-2026-12-11T071623-9ee64bbc/D-034
    # ONE caller holds a run at a time (`busy`, set and cleared under the leaf lock): a take-back,
    # a leg or a probe. Another `notify` or `resume` of a held run raises (retry after it) and a
    # broadcast names it in its result (D-044). Do NOT hand a notice to the API of a run another caller drives (its settle
    # holds the root's settle mark, the leg's detach is then refused and closing that API ENDS the
    # conversation the notice was meant to wake), do NOT queue it in the Runner instead (a second
    # inbox, in memory: D-007 rejected it), do NOT read what a run waits for from `RunResult.detail`
    # (library code never branches on it: a take-back reads it), and do NOT step a run to probe it
    # (`load` calls no model, asks no approver and runs no tool). See decisions.md D-034.
    def _claim(self, handle: str) -> Run:
        """Hold the indexed run *handle* for this caller (``ExecutableError``: none, or held)."""
        with self._table.lock:
            self._table.check_open()
            run = self._table.runs.get(handle)
            if run is None or handle in self._table.ending:
                raise ExecutableError(f"run {handle!r} is not indexed")
            if run.busy:
                raise held(handle)
            run.busy = True
        return run

    def _started(
        self,
        target: str,
        template: str | None,
        handle: str | None,
        *,
        parent: str | None = None,
        context: RunContext | None = None,
    ) -> Run | None:
        """Turn a start's reservation into an index entry this caller holds, or give it back."""
        run = self._table.started(
            target, template, handle, parent=parent, context=context
        )
        if run is None:
            self._close_if_idle()
        return run

    async def _hold(self, handle: str, run: Run, work: Awaitable[T]) -> T:
        """Await *work* on the run this caller holds, then let it go: it leaves the index once its
        log holds its ``run/end`` (read after the work, whatever it returned or raised). Then
        every ``call_done`` owed to an idle parent is delivered (``ChildHost.flush_owed``); when that woke
        THIS run and *work* returned a result, the caller gets the later result of the run."""
        ended = False
        try:
            outcome = await work
            ended = await aoffload(self._ends.leg_over, handle)
        except BaseException:
            ended = self._ends.leg_over(handle)  # no await: a cancel skips the let-go
            raise
        finally:
            table = self._table
            with table.lock:
                run.busy = False
                gone = ended or run.lost or table.closed
                if gone and table.runs.get(handle) is run:
                    del table.runs[handle]
                if ended and run.parent is not None:
                    table.owed[handle] = run.parent  # its spawner is owed `call_done`
            self._close_if_idle()
        # the touch that delivers what is owed to a parent that is idle now (never after a raise)
        later = await self._children.flush_owed(handle)
        if later is not None and isinstance(outcome, RunResult):
            return cast(T, later)
        return outcome

    def _forget_roots(self) -> None:
        """Drop the cached roots of every tree this Runner no longer serves."""
        self._tree.forget_roots(self._table.served)

    def _close_if_idle(self) -> None:
        """Close an owned log once the Runner is closed and nothing holds a run or a start. Every
        let-go comes here, so the roots of the trees it ended are dropped here too."""
        self._forget_roots()
        if self._table.idle() and self._owns_log:
            self._log.close()

    def _executable(self, run: Run) -> Executable:
        """The executable *run* started on: its logged template (current or retained), else the
        greatest version of its id (``taken`` then lets the instance identity decide, D-038);
        a spawned run keeps the executable it was spawned as."""
        if run.executable is not None:
            return cast(Executable, run.executable)
        try:
            return self._registry.get_by_template(run.template or "")
        except ExecutableEvictedError:
            return self._registry.get(run.target)

    async def _taken_api(
        self, handle: str, run: Run, use: Callable[[API], Awaitable[T]]
    ) -> T | RunResult:
        """Take the held run back into an API of its own WITHOUT a step, ``use`` it, let it go:
        ``taken`` (``close=False``: a body that no longer rebuilds returns ``failed/run_lost`` and
        leaves the run open), then ``API.resume`` (``held`` for a lock held elsewhere); detached and
        closed on every path."""
        executable = self._executable(run)
        if not isinstance(executable, GraphExecutable):
            refuse_resume(run.target, executable.kind)
        instance = await taken(executable, self._log, handle, close=False)
        if isinstance(instance, RunResult):
            run.lost = True  # left open in the log, no longer served here
            return instance
        api = instance._open_api(run.context or self._context)
        wear(api, handle, run.context)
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

    async def _leg(self, handle: str, run: Run, message: str | None) -> RunResult:
        """One ``aresume`` leg of the held run, indexed by its result."""
        exe = self._executable(run)
        result = await exe.aresume(
            handle, context=run.context or self._context, message=message
        )
        return await self._index(handle, run, result)

    async def _index(self, handle: str, run: Run, result: RunResult) -> RunResult:
        """*result* of a leg of the held run; a ``running`` one records why it waits and, for a
        notice, what for (``_probe``: one that raises leaves it unknown; the result stands)."""
        running = result.status is Status.RUNNING
        run.wait, run.deadline = None, None
        run.reason = result.reason if running else None
        if run.reason is Reason.AWAITING_NOTICE:
            try:
                await self._probe(handle, run)
            except Exception as error:  # e.g. the log was taken elsewhere at once
                logger.warning(
                    f"Runner: no probe of run {handle} ({type(error).__name__})"
                )
        return result

    async def _deliver(
        self, handle: str, run: Run, entry: dict[str, Any], broadcast: bool
    ) -> RunResult | None:
        """Give the held run one notice; when its wait took it, drive it one leg (its result)."""
        if entry["source"] is MessageSource.RUN and run.reason in NOT_FOR_RUNS:
            logger.warning(
                f"Runner: a notice from a run is refused: run {handle} waits for its "
                f"{'approver' if run.reason is Reason.AWAITING_APPROVAL else 'user'}"
            )
            raise FSMError(
                f"Run {handle} waits for its approver or its user: a notice from a run "
                f"({entry['notice']!r}) is refused"
            )

        async def give(api: API) -> bool:
            found = awaited(api, handle)
            if broadcast and (found is None or not matches(entry, *found)):
                return False  # it does not wait for this one now: a broadcast is kept by nobody
            await api.anotify(handle, **entry)
            return found is not None and api.get_suspension(handle) is None

        woke = await self._taken_api(handle, run, give)
        if entry["source"] is MessageSource.RUN:  # an end may have decided a join
            await aoffload(self._spawns.drop_let_go, handle)
        if isinstance(woke, RunResult) or not woke:
            return woke or None  # lost (left open), or nothing it takes now
        return await self._drive(handle, run)

    async def _expire(self, handle: str, run: Run) -> RunResult | None:
        """Take the held run back, let ``settle_wait`` end its spent wait and, once that moved it
        on, drive it one leg (its result)."""

        async def touch(api: API) -> bool:
            await settle(api, handle, wake=True, waiting_only=True)
            return api.get_suspension(handle) is None

        ended = await self._taken_api(handle, run, touch)
        if isinstance(ended, RunResult) or not ended:
            return ended or None
        return await self._drive(handle, run)

    async def _drive(self, handle: str, run: Run) -> RunResult:
        """One leg of a held run whose wait just ended (a failed leg leaves no wait known)."""
        run.reason, run.wait, run.deadline = None, None, None
        try:
            return await self._leg(handle, run, None)
        except RunHeldError:  # taken elsewhere since: delivered, not driven (D-044)
            return RunResult(
                status=Status.RUNNING, handle=handle, detail={"delivered": True}
            )

    async def _probe(self, handle: str, run: Run) -> bool:
        """Read why the held run waits and for what (one take-back, no step); True when lost."""

        async def read(api: API) -> tuple[Reason | None, Any, float | None]:
            if api.get_suspension(handle) is Reason.AWAITING_NOTICE:
                # a notice its log holds (a death between its send and its settle), or a spent
                # deadline (settled here, no step): `settle_wait` looks at both
                await settle(api, handle, wake=True, waiting_only=True)
            return (
                api.get_suspension(handle),
                awaited(api, handle),
                deadline(api, handle),
            )

        found = await self._taken_api(handle, run, read)
        if isinstance(found, RunResult):
            return True
        run.reason, run.wait, run.deadline = found
        return False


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


def _left(report: dict[str, list[str]], handle: str, error: Exception) -> None:
    """Report a run ``load`` leaves in the log unindexed (one WARNING, the type only)."""
    logger.warning(f"Runner: run {handle} is left in the log ({type(error).__name__})")
    report["failed"].append(handle)
