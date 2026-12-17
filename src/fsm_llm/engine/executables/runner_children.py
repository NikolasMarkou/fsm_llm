"""``ChildrenMixin`` of ``Runner``: the runs a ``call`` state SPAWNS (plan b437dce8 step 11, D-001).

A spawned child is a ROOT run: its own conversation tree, its own event log (``run/start`` names the
spawner as ``parent``, source ``run``), resumable by the ordinary ``Runner`` machinery. It is not a
pushed frame, so the stack fold and D-042 of plan 9ee64bbc (a pushed child is never resumable) are
untouched. The ``Runner`` is the HOST that owns the child's task (an async caller) or worker thread
(a sync caller); the engine starts none (``engine/api/spawn_run.py``).

Interface contract (the public names are on ``Runner``; ``docs/executables.md`` has the rules):

- ``aspawn(parent_handle, executable_id, inputs, *, handle, inbox=(), member=None, context=None)`` (its body is in ``runner_sites.py``)
  -> Reason | None``: what ``settle_spawn`` calls. ``None`` once the child is ACCEPTED: its
  ``run/start`` is in the log and its *inbox* (a list of ``{notice, payload}`` entries of source
  ``user``) is queued; else the refusal: ``push_failed`` (this Runner is at ``max_live``, the
  parent is not an open run of its log, the target is no graph executable, the member name is taken
  in the tree, or the child did not start in time), ``unknown_target``, ``depth_refused``
  (``context.depth`` is at ``DEFAULT_MAX_STACK_DEPTH``), ``budget_spent`` (the ledger's
  ``max_runs``), ``inputs_missing`` (the child refused its inputs), ``run_lost`` (the log holds
  events of *handle* but no ``run/start``), or the reason the child's start failed with. It is
  IDEMPOTENT per *handle*: a log that holds ``run/start`` of *handle* for this parent and target
  is accepted again and nothing starts. The checks run before the ledger is charged; the charge
  precedes the start and is never given back. A closed Runner raises ``ExecutableError``; a
  ``CancelledError`` propagates (the child, if it started, keeps running and the next ask with the
  same handle accepts it). A child that logs its ``run/start`` only after the spawn was refused
  for time marks itself abandoned and ends ``failed``: it is never resumed and owes no
  ``call_done``.
- A run that ENDS ends the children it spawned and did not join, ``aborted/cancelled`` and
  transitively (``runner_ends.py``). A child whose last leg stopped to wait for a user message
  gets no leg from ``load``.
  With a *site* (``runner_sites.py``) the run is read off its spawner: an inline graph
  (*executable_id* ``None``) or a run that wears a role; ``aspawn_all`` there starts several.
- ``take_result(handle) -> RunResult | None``: the result of a leg the Runner drove on its OWN
  account for the run *handle* (a spawned child's first leg and a parent a ``call_done`` woke, when
  no caller of that run was waiting for it), once; ``None`` when there is none.
- ``drain(max_seconds=None) -> bool`` / ``adrain``: wait until no child is hosted (each ended, stopped
  or stopped to wait, and what its end delivered was driven); False when *max_seconds* passed first.
  Nothing is cancelled.
- ``close()`` / ``aclose()``: every child's cancel token is set (a child stops between steps and
  stays OPEN in its log, resumable by a later ``load``), worker threads are joined and tasks awaited
  for at most ``LANE_WAIT_SECONDS`` (``aclose``; the sync ``close`` joins threads, and tasks only
  when called from another thread than their loop's), then the owned log closes once nothing is held.
  Never blocks forever: a straggler is logged and left (threads are daemons).

The notice ``call_done`` (source ``run``, correlation the child's handle, payload ``{handle, status,
reason, outputs}``, strings labelled untrusted when the parent takes it, D-016) is OWED to the parent
from the moment the child's log holds its ``run/end``: kept in ``_owed`` (child handle to parent
handle) and delivered through ``anotify`` at the first touch that finds the parent indexed, idle and
not waiting for its approver or user (a run notice is refused to those, D-016): the end of any
``_hold``, ``aload``. A woken parent gets one leg. Delivery is AT LEAST ONCE: the payload is read from
the child's log (``run/end``, ``outputs_ref``), a parent whose log already holds a ``call_done`` of
that child is never sent a second, and ``aload`` rebuilds ``_owed`` from the log after a restart. A
duplicate after a crash stays queued and harmless (the wait takes the first).
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import threading
import time
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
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
from fsm_llm.memory import BUFFER_METADATA, MISSING
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.runtime.constants import LANE_WAIT_SECONDS

from .registry import ExecutableRegistry
from .run_outcome import SPAWN_ABANDONED, record_mark, waits_for_user, was_abandoned
from .runner_ends import EndsMixin

if TYPE_CHECKING:
    from .adapters import GraphExecutable
    from .runner import _Run

__all__ = [
    "ChildrenMixin",
]

#: The most unclaimed results ``take_result`` keeps (the oldest is dropped).
_MAX_RESULTS = 1024
#: The longest one wait of ``adrain`` on one child, so a host without a deadline stays interruptible.
_DRAIN_SLICE_SECONDS = 1.0
#: A run in one of these waits is answered by its approver or its user alone, never by a notice of
#: another run (plan b437dce8 D-016): ``Runner`` refuses a run notice to it, and a ``call_done``
#: stays owed (no WARNING per touch) until the parent is somewhere else.
_NOT_FOR_RUNS = frozenset({Reason.AWAITING_APPROVAL, Reason.NEEDS_USER_INPUT})


class _Abandoned(Exception):
    """A child reached its first step after its spawner gave it up: its run ends here."""


class _Started:
    """The hand-off of one spawn, decided ONCE under a lock: the child is accepted (its
    ``run/start`` and inbox are written), it failed (``reason``), or the spawner abandoned it
    because neither happened in time. Thread-safe: the child runs on another thread or task."""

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


@dataclass
class _Host:
    """One hosted child: its cancel token and the thread or task that runs it."""

    handle: str
    token: CancelToken
    parent: str | None = None
    done: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    task: asyncio.Task[None] | None = None


def _start_reason(error: BaseException) -> Reason:
    """The refusal a child's start that raised maps to (the type only, never the text)."""
    if isinstance(error, ValueError):
        return Reason.INPUTS_MISSING  # an input the contract does not declare
    return Reason.PUSH_FAILED


class ChildrenMixin(EndsMixin):
    """The spawned-run half of ``Runner`` (see the module docstring)."""

    _lock: threading.Lock
    _runs: dict[str, _Run]
    _starting: int
    _closed: bool
    _max_live: int
    _log: EventLog
    _context: RunContext
    _registry: ExecutableRegistry
    _hosts: dict[str, _Host]
    _owed: dict[
        str, str
    ]  # child handle -> parent handle: a call_done not delivered yet
    _sending: set[str]  # child handles whose call_done is being delivered now
    _flushing: bool
    _again: bool
    _results: dict[str, RunResult]

    if TYPE_CHECKING:

        def _check_open(self) -> None: ...
        def _memory_changed(self, run: str) -> None: ...
        def _open_run(self, handle: str) -> bool: ...
        def _close_if_idle(self) -> None: ...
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
        async def _hold(self, handle: str, run: _Run, work: Any) -> Any: ...
        async def _leg(
            self, handle: str, run: _Run, message: str | None
        ) -> RunResult: ...

        def _claim(self, handle: str) -> _Run: ...
        async def anotify(
            self,
            handle: str,
            notice: str,
            payload: Any = None,
            *,
            correlation: str | int | None = None,
            source: MessageSource | str = MessageSource.USER,
        ) -> RunResult | None: ...

    def _init_children(self) -> None:
        self._init_ends()
        self._hosts = {}
        self._owed = {}
        self._sending = set()
        self._flushing = False
        self._again = False
        self._results = {}

    # ---- the spawn ---------------------------------------------------------------------------

    def _child_state(self, handle: str, parent: str, target: str) -> bool | None:
        """``None``: the log holds nothing of *handle* (a fresh start). ``True``: it holds the
        ``run/start`` of this parent and target. ``False``: events but no start, or another
        parent's or target's run (worker)."""
        events = list(self._log.read(handle))
        if not events:
            return None
        start, _ = run_marks(events)
        if start is None:
            logger.warning(
                f"Runner: the log of {handle} holds no run/start: not reused"
            )
            return False
        return start.get("parent") == parent and start.get("target") == target

    def _memory_of(self, run: str) -> Any:
        """The memory that holds the roster of the tree of the run *run*, or ``None``."""
        return self._context.memory

    def _reserve_member(
        self, member: str | None, handle: str, parent: str
    ) -> Reason | None:
        """Write the roster entry ``{member: handle}`` into the hidden ``metadata`` buffer of the
        tree's memory (a name is used once per tree); ``push_failed`` when it is taken by another
        child. With no memory, or no member, nothing is written."""
        memory = self._memory_of(parent)
        if member is None or memory is None:
            return None
        key = self._member_key(parent, member)
        if memory.set_if(BUFFER_METADATA, key, MISSING, handle):
            self._memory_changed(parent)
            return None
        if memory.get(BUFFER_METADATA, key) == handle:  # this very child, asked again
            return None
        logger.warning(
            f"Runner: the member name {member!r} is already taken in this tree"
        )
        return Reason.PUSH_FAILED

    def _unspawn(
        self,
        parent: str,
        member: str | None,
        handle: str,
        reason: Reason,
        reserved: bool = False,
    ) -> Reason:
        """Undo a spawn that did not happen: the roster entry (only if it is still this child's)
        and the start reservation; returns *reason*."""
        if member is not None:
            memory = self._memory_of(parent)
            key = None if memory is None else self._member_key(parent, member)
            if memory is not None and memory.get(BUFFER_METADATA, key) == handle:
                memory.delete(BUFFER_METADATA, key)
                self._memory_changed(parent)
        if reserved:
            self._release_reservation()
        return reason

    def _release_reservation(self) -> None:
        with self._lock:
            self._starting -= 1
        self._close_if_idle()

    # ---- hosting -----------------------------------------------------------------------------

    def _launch(
        self, host: _Host, make: Callable[[], Coroutine[Any, Any, None]]
    ) -> None:
        """Run ``make()`` as the host's own task (async caller) or worker thread (sync caller), in
        a FRESH Context (no turn scope of the spawner leaks into the child)."""
        with self._lock:
            self._check_open()
            self._hosts[host.handle] = host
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

    def _host_done(self, host: _Host) -> None:
        # before the host leaves the table: a run marked for its end while its leg was returning
        with self._lock:
            run = self._runs.get(host.handle)
            idle = run is None or not run.busy
        if idle:
            self._close_ending(host.handle)
        with self._lock:
            if self._hosts.get(host.handle) is host:
                del self._hosts[host.handle]
        self._forget_roots()
        host.done.set()

    async def _run_child(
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
            result = await self._begin(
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
        if await aoffload(self._orphaned, parent):  # its spawner ended while it started
            await aoffload(self._stop_run, handle)
        if await aoffload(self._leg_over, handle):
            self._owe(handle, parent)
        await self._flush_owed()

    async def _resume_child(self, handle: str, run: _Run) -> None:
        """The body of the host of a child ``load`` found open and not waiting: one leg."""
        try:
            result = await self._hold(handle, run, self._leg(handle, run, None))
        except Exception as error:
            logger.warning(
                f"Runner: resumed child {handle} failed ({type(error).__name__})"
            )
            return
        self._keep_result(handle, result)
        if run.parent is not None and await aoffload(self._leg_over, handle):
            self._owe(handle, run.parent)
            await self._flush_owed()

    def _host_resumed(self, handle: str, run: _Run) -> None:
        """Host one leg of the held child *handle* (``load``)."""
        token = run.context.cancel if run.context is not None else self._context.cancel
        host = _Host(handle, token, run.parent)
        self._launch(host, lambda: self._resume_child(handle, run))

    def _child_stop(self, handle: str, parent: str) -> Reason | bool:
        """Why ``load`` gives the open child *handle* no leg (worker): ``NEEDS_USER_INPUT`` for one
        whose last leg waited for a user message, ``True`` for one that was abandoned or whose
        spawner has ended, ``False`` for one that resumes by itself."""
        events = list(self._log.read(handle))
        if was_abandoned(events) or not self._open_run(parent):
            return True
        if was_dropped(self._log.read(parent), handle):
            return True  # the join of its spawner no longer waits for it
        return Reason.NEEDS_USER_INPUT if waits_for_user(events) else False

    def _child_context(self, parent: str, depth: int) -> RunContext:
        """The context a child indexed by ``load`` runs under: the Runner's, one level down, with a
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
        with self._lock:
            self._results.pop(handle, None)
            self._results[handle] = result
            while len(self._results) > _MAX_RESULTS:
                del self._results[next(iter(self._results))]

    def take_result(self, handle: str) -> RunResult | None:
        """The result a leg the Runner drove on its own account left for the run *handle*, once."""
        with self._lock:
            return self._results.pop(handle, None)

    # ---- the end of a child: call_done -------------------------------------------------------

    def _owe(self, child: str, parent: str) -> None:
        """Record (under the leaf lock) that *child* ended and its spawner is owed ``call_done``."""
        with self._lock:
            self._owed[child] = parent

    async def _flush_owed(self, owner: str | None = None) -> RunResult | None:
        """Deliver what is owed to every parent that can take it now. Not re-entrant: a delivery
        wakes a parent whose leg may end more children, and the loop here picks them up; a call
        while another is running only asks it to look again. Returns the result of the leg a
        delivery gave the run *owner* (a caller that waits for that run), the others are kept for
        ``take_result``."""
        with self._lock:
            if self._flushing:
                self._again = True
                return None
            self._flushing = True
        mine: RunResult | None = None
        try:
            while True:
                with self._lock:
                    self._again = False
                    pending = list(self._owed.items())
                for child, parent in pending:
                    result = await self._deliver_done(child, parent)
                    if result is None:
                        continue
                    if parent == owner:
                        mine = result
                    else:
                        self._keep_result(parent, result)
                with self._lock:
                    if not self._again:
                        self._flushing = False
                        return mine
        except BaseException:
            with self._lock:
                self._flushing = False
            raise

    async def _deliver_done(self, child: str, parent: str) -> RunResult | None:
        """Give *parent* the ``call_done`` of *child* when it can take it; ``None`` when it was kept
        for later, dropped, or the parent was not woken. Never raises an ``Exception``."""
        with self._lock:
            run = self._runs.get(parent)
            ready = run is not None and not run.busy and run.reason not in _NOT_FOR_RUNS
            fresh = child not in self._sending
            if ready and fresh:
                self._sending.add(child)
        if not (ready and fresh):
            if run is None and not await aoffload(self._open_run, parent):
                self._drop(child)  # the spawner ended: nobody to tell
            return None
        try:
            payload = await aoffload(self._done_payload, child, parent)
            if payload is None:
                self._drop(child)  # not ended, not its parent's, or already told
                return None
            result = await self.anotify(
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
            with self._lock:
                self._sending.discard(child)
        self._drop(child)
        return result

    def _drop(self, child: str) -> None:
        with self._lock:
            self._owed.pop(child, None)
        self._forget_roots()

    def _done_payload(self, child: str, parent: str) -> dict[str, Any] | None:
        """The payload of ``call_done`` of *child* for *parent*, read from the logs (worker), or
        ``None`` when the child's log holds no ``run/end``, names another parent, the parent has
        ended, or the parent's log already holds a ``call_done`` for this child (told once)."""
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
        """True when a ``notice/send`` of ``call_done`` of source ``run`` correlated with *child* is
        in the events (a user's notice of that name is no delivery and keeps nothing from one)."""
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

    def drain(self, max_seconds: float | None = None) -> bool:
        """The sync name of ``adrain``."""
        return run_sync(self.adrain(max_seconds))

    async def adrain(self, max_seconds: float | None = None) -> bool:
        """Wait until no spawned run is hosted here (see the module docstring)."""
        deadline = None if max_seconds is None else time.monotonic() + max_seconds
        while True:
            with self._lock:
                host = next(iter(self._hosts.values()), None)
            if host is None:
                return True
            left = _DRAIN_SLICE_SECONDS
            if deadline is not None:
                left = min(left, deadline - time.monotonic())
                if left <= 0:
                    return False
            await aoffload(host.done.wait, left)

    def _stop_children(self) -> list[_Host]:
        """Set every child's token (it stops between steps and stays open in its log) and return
        the hosts."""
        with self._lock:
            hosts = list(self._hosts.values())
        for host in hosts:
            host.token.cancel()
        return hosts

    def _join_threads(self, hosts: list[_Host]) -> None:
        for host in hosts:
            thread = host.thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(LANE_WAIT_SECONDS)
                if thread.is_alive():
                    logger.warning(f"Runner: child {host.handle} is still running")

    async def aclose(self) -> None:
        """The async twin of ``close``: tokens set, threads joined and tasks awaited (bounded)."""
        with self._lock:
            self._closed = True
            self._runs = {h: run for h, run in self._runs.items() if run.busy}
        hosts = self._stop_children()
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
        self._close_if_idle()

    def _close_children(self) -> None:
        """The child half of the sync ``close``: tokens set, threads joined (bounded), tasks of
        another thread's loop waited for; a task of THIS thread's loop cannot be awaited here
        (``aclose`` does)."""
        hosts = self._stop_children()
        self._join_threads(hosts)
        try:
            here = asyncio.get_running_loop()
        except RuntimeError:
            here = None
        for host in hosts:
            if host.task is not None and host.task.get_loop() is not here:
                host.done.wait(LANE_WAIT_SECONDS)
