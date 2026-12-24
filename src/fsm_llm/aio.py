"""Write a pipeline once as ``async def`` and run it from sync code with no event loop.

Kernel module (standard library only). A coroutine that never really suspends is stepped
with ``send(None)`` on the caller's thread: :func:`run_sync` binds the ``SYNC`` flag while it
steps, and :func:`acall` reads it. A coroutine that really suspends in sync mode is a bug and
raises :class:`SuspendedInSyncModeError`.

Known limit: ``SYNC`` is a ``ContextVar``, so whatever copies the current Context while it is
set takes the sync path: ``asyncio.run`` or ``create_task`` called inside a sync-mode step and
``copy_context().run`` do (it works, and blocks that loop). A plain thread starts with an
empty Context, so it does not.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import threading
from collections.abc import (
    Callable,
    Coroutine,
    Sequence,
)
from contextvars import ContextVar
from typing import Any, TypeVar, cast

__all__ = [
    "NOT_RUN",
    "SYNC",
    "SuspendedInSyncModeError",
    "acall",
    "aoffload",
    "aoffload_all",
    "async_name",
    "run_sync",
]

T = TypeVar("T")

#: True only while ``run_sync`` is stepping.
SYNC: ContextVar[bool] = ContextVar("fsm_llm_sync", default=False)

#: The slot of a call ``aoffload_all`` never started (a cancel or an earlier failure).
NOT_RUN: Any = object()


class SuspendedInSyncModeError(RuntimeError):
    """A coroutine driven by ``run_sync`` really suspended: a bug, never a state."""


def async_name(name: str) -> str:
    """The async twin of a method name: ``generate_response`` to ``agenerate_response``,
    ``_send`` to ``_asend``."""
    bare = name.lstrip("_")
    return name[: len(name) - len(bare)] + "a" + bare


async def acall(obj: Any, name: str, /, *args: Any, **kwargs: Any) -> Any:
    """Call ``obj.<name>`` through the transport the current mode asks for.

    Sync mode (``SYNC`` set): ``obj.<name>`` itself, no suspension, so a patch of the sync
    method still intercepts. Async mode: ``await obj.<async_name(name)>`` when it exists,
    else ``obj.<name>`` on a worker thread (a cancel returns at once while the worker keeps
    running).
    """
    if SYNC.get():
        return getattr(obj, name)(*args, **kwargs)
    twin = getattr(obj, async_name(name), None)
    if twin is not None:
        return await twin(*args, **kwargs)
    return await asyncio.to_thread(getattr(obj, name), *args, **kwargs)


async def aoffload(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Run ``fn(*args, **kwargs)`` on a worker thread: the one worker hop of the library.

    Returns what the plain sync callable ``fn`` returns and raises what it raises. Async
    mode: ``asyncio.to_thread``, so the worker reads a copy of the caller's Context, and a
    cancelled await returns at once while the worker runs ``fn`` to its end (its late result
    is dropped). Sync mode: ``fn`` runs inline on the caller's thread.
    Use ``acall`` instead when the object has an ``a`` twin or a test may patch the name.
    """
    if SYNC.get():
        return fn(*args, **kwargs)
    return await asyncio.to_thread(fn, *args, **kwargs)


# `aoffload_all` is the ONE fan-out: no pool of our own or default executor, inline in sync mode on a running loop, no call after a failure or cancel.
async def aoffload_all(
    calls: Sequence[Callable[[], T]],
    *,
    limit: int,
    cancelled: Callable[[], bool] = lambda: False,
) -> list[T]:
    """Run the plain callables *calls* at most *limit* at a time and join them.

    Returns one slot per call, in order: the value of the call, or ``NOT_RUN`` for a call that
    was never started (``cancelled()`` was true, or an earlier call raised, when its turn came).
    The first exception any call raises (``BaseException`` too) stops the calls not yet started
    and is raised after every started call ended.

    Async mode: each call is one ``to_thread`` hop under a semaphore of *limit*; a cancel of the
    await stops the calls not yet started and returns at once while started ones run to their
    end (their late results are dropped). Sync mode: inline, one by one, each in its own copy of
    the Context, when *limit* or the number of calls is at most 1 or when a loop is already
    running on this thread; otherwise on one private thread that runs its own loop with ``SYNC``
    cleared. ``limit`` must be at least 1.
    """
    stop = threading.Event()
    results: list[Any] = [NOT_RUN] * len(calls)
    raised: list[BaseException] = []

    def branch(index: int) -> None:
        if stop.is_set() or cancelled():
            return
        try:
            results[index] = calls[index]()
        except BaseException as error:
            raised.append(error)
            stop.set()

    async def fan() -> None:
        slots = asyncio.Semaphore(limit)

        async def one(index: int) -> None:
            async with slots:
                await asyncio.to_thread(branch, index)

        try:
            async with asyncio.TaskGroup() as group:
                for index in range(len(calls)):
                    group.create_task(one(index))
        except BaseException:
            stop.set()
            raise

    if not SYNC.get():
        await fan()
    elif min(limit, len(calls)) <= 1 or _loop_running():
        for index in range(len(calls)):
            contextvars.copy_context().run(branch, index)
    else:
        _on_private_loop(fan, stop)
    if raised:
        raise raised[0]
    return cast(list[T], results)


def _loop_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _on_private_loop(fan: Callable[[], Any], stop: threading.Event) -> None:
    """Run ``fan()`` on its own thread and loop with ``SYNC`` cleared, and join it."""
    failure: list[BaseException] = []

    def body() -> None:
        SYNC.set(False)
        try:
            asyncio.run(fan())
        except BaseException as error:
            failure.append(error)

    thread = threading.Thread(
        target=contextvars.copy_context().run, args=(body,), name="fsm-llm-fan-out"
    )
    thread.start()
    try:
        thread.join()
    except (
        BaseException
    ):  # an interrupt of the joining thread: stop what has not started
        stop.set()
        raise
    if failure:
        raise failure[0]


def _step(awaitable: Any) -> Any:
    """Run an awaitable to its end on this thread with no loop; raise if it suspends."""
    try:
        suspended_on = awaitable.send(None)
    except StopIteration as done:
        return done.value
    # End a suspended step with throw(GeneratorExit), never close() (3.11 and 3.12 leave the generator "already running"); raise after the cleanup.
    try:
        awaitable.throw(GeneratorExit)
    except (GeneratorExit, StopIteration, StopAsyncIteration):
        pass
    raise SuspendedInSyncModeError(
        f"{awaitable!r} suspended on {suspended_on!r} in sync mode"
    )


def run_sync(work: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine to completion on the caller's thread with no event loop.

    Returns what it returns and raises what it raises (``KeyboardInterrupt`` and
    ``SystemExit`` too); ``SYNC`` is restored. Anything that is not a coroutine (a test
    double's plain value) is returned as is. Raises :class:`SuspendedInSyncModeError` if
    the coroutine really suspends, after running its cleanup.
    """
    if not inspect.iscoroutine(work):
        return cast(T, work)
    token = SYNC.set(True)
    try:
        return cast(T, _step(work))
    finally:
        SYNC.reset(token)
        if inspect.getcoroutinestate(work) == inspect.CORO_CREATED:
            work.close()  # never started: no "never awaited" warning
