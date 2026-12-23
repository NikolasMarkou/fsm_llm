"""``ChildHost`` of a ``Runner``: the spawned runs it hosts and what their end owes.

A child is a ROOT run a ``call`` state spawned: its own conversation tree and event log
(``run/start`` names the spawner as ``parent``, source ``run``), never a pushed frame.
The ``Runner`` owns its task (an async caller) or daemon thread (a sync caller).

``call_done`` (correlation the child's handle, payload ``{handle, status, reason,
outputs}``) is OWED to the parent once the child's log holds its ``run/end``. It is
delivered at the first touch that finds the parent indexed, idle and not waiting for its
approver or user, never twice to a parent whose log holds it, and ``aload`` rebuilds
``RunTable.owed`` after a restart.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import threading
import time
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fsm_llm.aio import SYNC, aoffload, run_sync
from fsm_llm.core.codes import MessageSource, Reason
from fsm_llm.core.definitions import FSMError
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.core.results import RunResult
from fsm_llm.engine.api import API
from fsm_llm.engine.api.notice_payload import NOTICE_CALL_DONE
from fsm_llm.engine.api.notices import notice_entry
from fsm_llm.engine.api.parallel_spawn import was_dropped
from fsm_llm.engine.context import CancelToken, RunContext
from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.runtime.constants import LANE_WAIT_SECONDS

from .run_outcome import SPAWN_ABANDONED, record_mark, waits_for_user, was_abandoned
from .runner_ends import RunEnds
from .runner_table import NOT_FOR_RUNS, Driver, Host, Run, RunTable

if TYPE_CHECKING:
    from .adapters import GraphExecutable

__all__ = [
    "ChildHost",
]

#: The most unclaimed results ``take_result`` keeps (the oldest is dropped).
_MAX_RESULTS = 1024
#: The longest one wait of ``adrain`` on one child, so a host without a deadline stays interruptible.
_DRAIN_SLICE_SECONDS = 1.0


class _Abandoned(Exception):
    """A child reached its first step after its spawner gave it up: its run ends here."""


class _Started:
    """The hand-off of one spawn, decided ONCE under a lock: the child is accepted, it
    failed (``reason``), or the spawner abandoned it because neither happened in time.
    """

    def __init__(self) -> None:
        self.event = threading.Event()
        self.reason: Reason | None = None
        self._lock = threading.Lock()
        self._abandoned = False

    def accept(self) -> bool:
        """Tell the spawner the child is in; False when it already gave the child up."""
        with self._lock:
            if self._abandoned:
                return False
            self.event.set()
            return True

    def abandon(self) -> bool:
        """Give the child up; False when it was accepted or failed first (that stands)."""
        with self._lock:
            if self.event.is_set():
                return False
            self._abandoned = True
            return True

    def fail(self, reason: Reason) -> None:
        with self._lock:
            if not self.event.is_set():  # the first outcome wins
                self.reason = reason
                self.event.set()


@dataclass(frozen=True)
class _Waiting:
    """A child that was launched and has not yet said whether it is in."""

    handle: str
    parent: str
    member: str | None
    token: CancelToken
    signal: _Started


def _start_reason(error: BaseException) -> Reason:
    """The refusal a child's start that raised maps to (the type only, never the text)."""
    if isinstance(error, ValueError):
        return Reason.INPUTS_MISSING  # an input the contract does not declare
    return Reason.PUSH_FAILED


class ChildHost:
    """The children a ``Runner`` hosts and what their end owes."""

    def __init__(
        self,
        driver: Driver,
        table: RunTable,
        log: EventLog,
        context: RunContext,
        ends: RunEnds,
    ) -> None:
        self._driver = driver
        self._table = table
        self._log = log
        self._context = context
        self._ends = ends
        self._sending: set[str] = (
            set()
        )  # children whose call_done is being delivered now
        self._flushing = False
        self._again = False
        self._results: dict[str, RunResult] = {}

    # ---- hosting -----------------------------------------------------------------------------

    def launch(self, host: Host, make: Callable[[], Coroutine[Any, Any, None]]) -> None:
        """Run ``make()`` as the host's own task or daemon thread, in a FRESH Context:
        no turn scope of the spawner leaks into the child."""
        with self._table.lock:
            self._table.check_open()
            self._table.hosts[host.handle] = host
        if SYNC.get():

            def body() -> None:
                try:
                    run_sync(make())
                except BaseException as error:  # a daemon thread: report, never raise
                    logger.warning(
                        f"Runner: child {host.handle} stopped with {type(error).__name__}"
                    )
                finally:
                    self._host_done(host)

            thread = threading.Thread(
                target=contextvars.Context().run,
                args=(body,),
                name=f"fsm-llm-run-{host.handle[:8]}",
                daemon=True,
            )
            host.thread = thread
            thread.start()
            return

        async def main() -> None:
            try:
                await make()
            finally:
                self._host_done(host)

        host.task = asyncio.get_running_loop().create_task(
            main(), context=contextvars.Context()
        )

    def _host_done(self, host: Host) -> None:
        # before the host leaves the table: a run marked for its end while its leg was returning
        with self._table.lock:
            run = self._table.runs.get(host.handle)
            idle = run is None or not run.busy
        if idle:
            self._ends.close_ending(host.handle)
        with self._table.lock:
            if self._table.hosts.get(host.handle) is host:
                del self._table.hosts[host.handle]
        self._driver._forget_roots()
        host.done.set()

    async def run_child(
        self,
        executable: GraphExecutable,
        inputs: Mapping[str, Any],
        context: RunContext,
        handle: str,
        parent: str,
        inbox: list[Mapping[str, Any]],
        signal: _Started,
    ) -> None:
        """The body of a child's host: the first leg of the new run, then what its end owes."""

        async def on_start(api: API, conversation_id: str) -> None:
            # logged before the first step, so a restart gives them back
            for item in inbox:
                await api.anotify(
                    conversation_id,
                    item["notice"],
                    item.get("payload"),
                    source=MessageSource.USER,
                )
            # accepted: its run/start and its inbox are in the log. A spawner that stopped
            # waiting was told the spawn failed, so this run must never go on
            if not signal.accept():
                record_mark(api, conversation_id, SPAWN_ABANDONED)
                raise _Abandoned(handle)

        try:
            result = await self._driver._begin(
                executable, inputs, context, parent=parent, handle=handle, on_start=on_start
            )  # fmt: skip
        except _Abandoned:
            logger.warning(f"Runner: child {handle} started too late: its run is ended")
            return  # nobody is owed a call_done
        except Exception as error:
            logger.warning(f"Runner: child {handle} failed ({type(error).__name__})")
            signal.fail(_start_reason(error))
        except BaseException:
            signal.fail(Reason.CANCELLED)
            raise
        else:
            signal.fail(result.reason or Reason.PUSH_FAILED)  # a no-op once accepted
            self._keep_result(handle, result)
        finally:
            signal.fail(Reason.PUSH_FAILED)  # never leave the spawner waiting
        if await aoffload(
            self._ends.orphaned, parent
        ):  # its spawner ended while it started
            await aoffload(self._ends.stop_run, handle)
        if await aoffload(self._ends.leg_over, handle):
            self._table.owe(handle, parent)
        await self.flush_owed()

    async def _resume_child(self, handle: str, run: Run) -> None:
        """The body of the host of a child ``load`` found open and not waiting: one leg."""
        try:
            result = await self._driver._hold(
                handle, run, self._driver._leg(handle, run, None)
            )
        except Exception as error:
            logger.warning(
                f"Runner: resumed child {handle} failed ({type(error).__name__})"
            )
            return
        self._keep_result(handle, result)
        if run.parent is not None and await aoffload(self._ends.leg_over, handle):
            self._table.owe(handle, run.parent)
            await self.flush_owed()

    def host_resumed(self, handle: str, run: Run) -> None:
        """Host one leg of the held child *handle* (``load``)."""
        token = run.context.cancel if run.context is not None else self._context.cancel
        host = Host(handle, token, run.parent)
        self.launch(host, lambda: self._resume_child(handle, run))

    def child_stop(self, handle: str, parent: str) -> Reason | bool:
        """Why ``load`` gives the open child *handle* no leg: ``NEEDS_USER_INPUT`` when
        its last leg waited for a user message, ``True`` when it was abandoned or
        dropped or its spawner has ended, ``False`` for one that resumes by itself."""
        events = list(self._log.read(handle))
        if was_abandoned(events) or not self._driver._open_run(parent):
            return True
        if was_dropped(self._log.read(parent), handle):
            return True  # the join of its spawner no longer waits for it
        return Reason.NEEDS_USER_INPUT if waits_for_user(events) else False

    def child_context(self, parent: str, depth: int) -> RunContext:
        """The context of a child ``load`` indexed: the Runner's, one level down, with a
        token linked to the Runner's own (the spawner's token died with its process)."""
        return dataclasses.replace(
            self._context,
            cancel=CancelToken(parent=self._context.cancel),
            depth=depth,
            parent=parent,
        )

    def _keep_result(self, handle: str, result: RunResult | None) -> None:
        """Keep the result of a leg nobody waits for until ``take_result`` (bounded)."""
        if result is None:
            return
        with self._table.lock:
            self._results.pop(handle, None)
            self._results[handle] = result
            while len(self._results) > _MAX_RESULTS:
                del self._results[next(iter(self._results))]

    def take_result(self, handle: str) -> RunResult | None:
        """The result of a leg the Runner drove on its own account for *handle*, once."""
        with self._table.lock:
            return self._results.pop(handle, None)

    # ---- the end of a child: call_done -------------------------------------------------------

    async def flush_owed(self, owner: str | None = None) -> RunResult | None:
        """Deliver what is owed to every parent that can take it now.

        Not re-entrant: a call while another is running only asks it to look again.
        Returns the result of the leg a delivery gave the run *owner*; the others wait
        for ``take_result``.
        """
        with self._table.lock:
            if self._flushing:
                self._again = True
                return None
            self._flushing = True
        mine: RunResult | None = None
        try:
            while True:
                with self._table.lock:
                    self._again = False
                    pending = list(self._table.owed.items())
                for child, parent in pending:
                    result = await self._deliver_done(child, parent)
                    if result is None:
                        continue
                    if parent == owner:
                        mine = result
                    else:
                        self._keep_result(parent, result)
                with self._table.lock:
                    if not self._again:
                        self._flushing = False
                        return mine
        except BaseException:
            with self._table.lock:
                self._flushing = False
            raise

    async def _deliver_done(self, child: str, parent: str) -> RunResult | None:
        """Give *parent* the ``call_done`` of *child* when it can take it; ``None`` when it was kept
        for later, dropped, or the parent was not woken. Never raises an ``Exception``."""
        with self._table.lock:
            run = self._table.runs.get(parent)
            ready = run is not None and not run.busy and run.reason not in NOT_FOR_RUNS
            fresh = child not in self._sending
            if ready and fresh:
                self._sending.add(child)
        if not (ready and fresh):
            if run is None and not await aoffload(self._driver._open_run, parent):
                self._drop(child)  # the spawner ended: nobody to tell
            return None
        try:
            payload = await aoffload(self.done_payload, child, parent)
            if payload is None:
                self._drop(child)  # not ended, not its parent's, or already told
                return None
            result = await self._driver.anotify(
                parent,
                NOTICE_CALL_DONE,
                payload,
                correlation=child,
                source=MessageSource.RUN,
            )
        except (ExecutableError, FSMError):
            return None  # held or taken meanwhile, or refused: kept, tried at the next touch
        except Exception as error:
            logger.warning(
                f"Runner: call_done of {child} to {parent} failed ({type(error).__name__})"
            )
            return None
        finally:
            with self._table.lock:
                self._sending.discard(child)
        self._drop(child)
        return result

    def _drop(self, child: str) -> None:
        with self._table.lock:
            self._table.owed.pop(child, None)
        self._driver._forget_roots()

    def done_payload(self, child: str, parent: str) -> dict[str, Any] | None:
        """The payload of ``call_done`` of *child* for *parent*, read from the logs;
        ``None`` when the child has not ended or names another parent, or the parent has
        ended or was told."""
        events = list(self._log.read(child))
        start, end = run_marks(events)
        if start is None or end is None or start.get("parent") != parent:
            return None
        if was_abandoned(events):
            return None
        parent_events = list(self._log.read(parent))
        pstart, pend = run_marks(parent_events)
        if pstart is None or pend is not None or self._told(parent_events, child):
            return None
        if was_dropped(parent_events, child):
            return None
        outputs: Any = None
        ref = end.get("outputs_ref")
        if isinstance(ref, str):
            try:
                outputs = self._log.get_json(ref).get("outputs")
            except Exception as error:
                logger.warning(
                    f"Runner: the outputs of run {child} cannot be read ({type(error).__name__})"
                )
        payload = {
            "handle": child,
            "status": end.get("status"),
            "reason": end.get("reason"),
            "outputs": outputs,
        }
        try:
            notice_entry(NOTICE_CALL_DONE, payload, child, MessageSource.RUN)
        except ValueError:  # over a payload cap: the facts without the outputs
            payload["outputs"] = None
            payload["outputs_cut"] = True
        return payload

    def _told(self, parent_events: Sequence[Mapping[str, Any]], child: str) -> bool:
        """True when the events hold a ``notice/send`` of ``call_done`` of source
        ``run`` for *child* (a user's notice of that name is no delivery)."""
        for event in parent_events:
            if (
                event.get("type") == "notice/send"
                and event.get("notice") == NOTICE_CALL_DONE
                and event.get("source") == MessageSource.RUN.value
                and isinstance(event.get("payload_ref"), str)
            ):
                try:
                    body = self._log.get_json(event["payload_ref"])
                except Exception:
                    continue
                if isinstance(body, dict) and body.get("correlation") == child:
                    return True
        return False

    # ---- closing -----------------------------------------------------------------------------

    async def adrain(self, max_seconds: float | None = None) -> bool:
        """Wait until no child is hosted here; False once *max_seconds* passed."""
        deadline = None if max_seconds is None else time.monotonic() + max_seconds
        while True:
            with self._table.lock:
                host = next(iter(self._table.hosts.values()), None)
            if host is None:
                return True
            left = _DRAIN_SLICE_SECONDS
            if deadline is not None:
                left = min(left, deadline - time.monotonic())
                if left <= 0:
                    return False
            await aoffload(host.done.wait, left)

    def stop_hosts(self) -> list[Host]:
        """Set every child's token (it stops between steps and stays open in its log) and return
        the hosts."""
        with self._table.lock:
            hosts = list(self._table.hosts.values())
        for host in hosts:
            host.token.cancel()
        return hosts

    def _join_threads(self, hosts: list[Host]) -> None:
        for host in hosts:
            thread = host.thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(LANE_WAIT_SECONDS)
                if thread.is_alive():
                    logger.warning(f"Runner: child {host.handle} is still running")

    async def astop(self) -> None:
        """The child half of ``aclose``: tokens set, threads joined and tasks awaited,
        each wait bounded (a straggler is logged or cancelled and left)."""
        hosts = self.stop_hosts()
        await aoffload(self._join_threads, hosts)
        tasks = [h.task for h in hosts if h.task is not None and not h.task.done()]
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=LANE_WAIT_SECONDS)
            for task in (
                pending
            ):  # a child stuck in a call: stopped, its run closes as cancelled
                task.cancel()
            if pending:
                await asyncio.wait(pending, timeout=LANE_WAIT_SECONDS)

    def stop(self) -> None:
        """The child half of the sync ``close``: tokens set, threads joined (bounded); a
        task of THIS thread's loop cannot be awaited here (``aclose`` does)."""
        hosts = self.stop_hosts()
        self._join_threads(hosts)
        try:
            here = asyncio.get_running_loop()
        except RuntimeError:
            here = None
        for host in hosts:
            if host.task is not None and host.task.get_loop() is not here:
                host.done.wait(LANE_WAIT_SECONDS)
