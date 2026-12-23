"""Lane threads of the event log: where a boundary write runs so it does not block the loop.

A logged async turn fsyncs many times and each fsync stalls the event loop. ``Lanes`` runs
one boundary write as ONE job on a lane thread and the caller awaits it. The job is the sync
write function itself: nothing is queued as data, and a line is still written and fsynced by
the job, never buffered. One ``Lanes`` belongs to one ``EventLog``; no thread starts until
the first ``lane_call``, so a sync-only host never starts one.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import zlib
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from typing import Any, TypeVar

from fsm_llm.aio import SYNC
from fsm_llm.logging import logger
from fsm_llm.runtime.constants import LANE_COUNT, LANE_WAIT_SECONDS
from fsm_llm.runtime.events import LogWriteError

T = TypeVar("T")


_LANE_THREAD = threading.local()


def _mark_lane_thread() -> None:
    _LANE_THREAD.on = True


def on_lane_thread() -> bool:
    """True on a thread of any ``Lanes`` (a job, or an ``after`` function, is running there)."""
    return getattr(_LANE_THREAD, "on", False)


def settle(jobs: Iterable[Future[Any] | None]) -> bool:
    """Wait for the futures ``Lanes.after`` returned; True when every one has finished.

    Bounded by ``LANE_WAIT_SECONDS`` (a WARNING when one is still running; the job still
    runs). Never waits on a lane thread: the job would wait for its own queue, or two lanes
    for each other, so the answer there is ``False`` at once.
    """
    queued = [job for job in jobs if job is not None]
    if not queued:
        return True
    if on_lane_thread():
        return False
    _, running = wait_futures(queued, timeout=LANE_WAIT_SECONDS)
    if running:
        logger.warning("event log lane job still running after the wait bound")
    return not running


def _consume(future: asyncio.Future[Any]) -> None:
    """Mark the outcome of an orphaned job as seen (nobody awaits it any more)."""
    if not future.cancelled():
        future.exception()


def _warn_on_failure(future: Future[Any]) -> None:
    exc = future.exception()
    if exc is not None:
        logger.warning(f"event log lane job failed ({type(exc).__name__})")


# The lanes carry whole boundary writes, not a queue of appends: no buffered line, no split job, no module-global lanes, no default executor, no cancelled job future.
class Lanes:
    """At most ``count`` single-thread FIFO executors, started lazily.

    The lane of a tree is a stable hash of its ROOT id, so the jobs of one tree run in FIFO
    order.
    """

    def __init__(self, count: int = LANE_COUNT) -> None:
        if count < 1:
            raise ValueError(f"count is 1 or more, got {count}")
        self._pools: list[ThreadPoolExecutor | None] = [None] * count
        self._guard = threading.Lock()
        self._closed = False

    def lane_of(self, root_id: str) -> int:
        """The index of the lane that runs the jobs of the tree *root_id*."""
        return zlib.crc32(root_id.encode("utf-8")) % len(self._pools)

    def _submit(
        self, root_id: str, create: bool, fn: Callable[..., T], *args: Any
    ) -> Future[T] | None:
        index = self.lane_of(root_id)
        with self._guard:
            pool = self._pools[index]
            if self._closed:
                if create:
                    raise LogWriteError("the event log is closed")
                return None
            if pool is None:
                if not create:
                    return None
                pool = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix=f"fsm-llm-log-lane-{index}",
                    initializer=_mark_lane_thread,
                )
                self._pools[index] = pool
            return pool.submit(fn, *args)

    async def lane_call(self, root_id: str, fn: Callable[..., T], /, *args: Any) -> T:
        """Run ``fn(*args)`` on the lane of *root_id* and await it (inline in sync mode).

        The job runs with a copy of the caller's Context. A cancelled await returns at once
        and the job STILL runs; its result or failure is then dropped. ``LogWriteError``
        after ``shutdown``.
        """
        if SYNC.get():
            return fn(*args)
        job = self._submit(root_id, True, contextvars.copy_context().run, fn, *args)
        assert job is not None  # create=True always submits or raises
        inner = asyncio.wrap_future(job)
        inner.add_done_callback(_consume)
        return await asyncio.shield(inner)

    def after(self, root_id: str, fn: Callable[[], object]) -> Future[object] | None:
        """Run *fn* behind the queued jobs of *root_id*'s lane, without waiting for it.

        A failure of the job is a WARNING naming the exception type. When no job ever ran on
        that lane, or after ``shutdown``, *fn* runs inline and the result is ``None``.
        """
        job = self._submit(root_id, False, fn)
        if job is None:
            fn()
            return None
        job.add_done_callback(_warn_on_failure)
        return job

    def shutdown(
        self, final: Callable[[int], object] | None = None
    ) -> list[Future[object]]:
        """Stop accepting jobs; queued ones still run and the threads then end. Never waits.

        *final*, when given, is called with the index of each lane: queued behind the jobs of a
        started lane (the futures come back, for ``settle``), inline for a lane never started.
        """
        with self._guard:
            self._closed = True
            pools, self._pools = self._pools, [None] * len(self._pools)
            jobs = [
                pool.submit(final, index)
                for index, pool in enumerate(pools)
                if pool is not None and final is not None
            ]
        for index, pool in enumerate(pools):
            if pool is not None:
                pool.shutdown(wait=False)
            elif final is not None:
                final(index)
        for job in jobs:
            job.add_done_callback(_warn_on_failure)
        return jobs
