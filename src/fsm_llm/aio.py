"""Write a pipeline once as ``async def`` and run it from sync code with no event loop.

Kernel module (standard library only). A coroutine that never really suspends is stepped
with ``send(None)`` on the caller's thread: :func:`run_sync` and :func:`iterate_sync` bind the
``SYNC`` flag while they step, and :func:`acall` reads it. In sync mode ``acall`` calls the
SYNC method of an object (so a patch of that method still intercepts); in async mode it
awaits the ``a`` twin, else runs the sync method on a worker thread. A coroutine that really
suspends in sync mode is a bug and raises :class:`SuspendedInSyncModeError`.

Known limit: ``SYNC`` is a ``ContextVar``, so whatever copies the current Context while it is
set takes the sync path: ``asyncio.run`` or ``create_task`` called inside a sync-mode step and
``copy_context().run`` do (it works, and blocks that loop). A plain thread starts with an
empty Context (probed on 3.11, 3.14 and 3.15), so it does not.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import threading
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
    Sequence,
)
from contextlib import AbstractContextManager, aclosing
from contextvars import ContextVar
from typing import Any, TypeVar, cast

__all__ = [
    "NOT_RUN",
    "SYNC",
    "SuspendedInSyncModeError",
    "acall",
    "acall_stream",
    "aiterate",
    "aoffload",
    "aoffload_all",
    "async_name",
    "asteps",
    "iterate_sync",
    "run_sync",
]

T = TypeVar("T")

#: True only while ``run_sync`` or ``iterate_sync`` is stepping, never across a ``yield``.
SYNC: ContextVar[bool] = ContextVar("fsm_llm_sync", default=False)

_DONE = object()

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

    Sync mode (``SYNC`` set): ``obj.<name>`` itself, no suspension. Async mode: ``await
    obj.<async_name(name)>`` when it exists, else ``obj.<name>`` on a worker thread
    (``asyncio.to_thread``; a cancel returns at once while the worker keeps running).
    """
    if SYNC.get():
        return getattr(obj, name)(*args, **kwargs)
    twin = getattr(obj, async_name(name), None)
    if twin is not None:
        return await twin(*args, **kwargs)
    return await asyncio.to_thread(getattr(obj, name), *args, **kwargs)


async def aoffload(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Run ``fn(*args, **kwargs)`` on a worker thread: the one worker hop of the library.

    Interface contract: ``fn`` is a plain sync callable; returns its value and raises what
    it raises. Async mode: ``asyncio.to_thread``, so the worker reads a copy of the caller's
    Context (a ``ContextVar`` set by the caller is visible there), and a cancelled await
    returns at once while the worker runs ``fn`` to its end (its late result is dropped).
    Sync mode (``SYNC`` set by ``run_sync``): ``fn`` runs inline on the caller's thread
    (there is no loop to hop to).
    Use ``acall`` instead when the object has an ``a`` twin or a test may patch the name.
    """
    if SYNC.get():
        return fn(*args, **kwargs)
    return await asyncio.to_thread(fn, *args, **kwargs)


# DECISION plan-2026-12-08T223831-e2f26d0e/D-032
# `aoffload_all` is the ONE fan-out of the library: a bounded set of worker hops, joined. Do NOT run
# the calls of a fan-out on a pool of our own or on the default executor (a hop is `to_thread`, so
# each worker reads a copy of the caller's Context and the turn scope with it), do NOT run them
# concurrently in sync mode on a loop that is already running (that blocks it: the sync rule is
# inline, one by one), do NOT start a call after a failure or after `cancelled()` answers True (the
# worker reads both BEFORE its call, so a stop is seen by every call not yet started) and do NOT
# swallow a failure (the first one is re-raised after the join; the others are dropped). See
# decisions.md D-032.
async def aoffload_all(
    calls: Sequence[Callable[[], T]],
    *,
    limit: int,
    cancelled: Callable[[], bool] = lambda: False,
) -> list[T]:
    """Run the plain callables *calls* at most *limit* at a time and join them.

    Interface contract: returns one slot per call, in order: the value of the call, or
    ``NOT_RUN`` for a call that was never started (``cancelled()`` was true, or an earlier call
    raised, when its turn came). The first exception any call raises (``BaseException`` too) stops
    the calls not yet started and is raised after every started call ended. Async mode: each call
    is one ``to_thread`` hop under a semaphore of *limit* inside a ``TaskGroup``; a cancel of the
    await stops the calls not yet started and returns at once while started ones run to their end
    (their late results are dropped, as for ``aoffload``). Sync mode (``SYNC`` set): inline, one by
    one, each in its own copy of the Context, when *limit* or the number of calls is at most 1 or
    when a loop is already running on this thread; otherwise on one private thread that runs its
    own loop with ``SYNC`` cleared. ``limit`` must be at least 1.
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
    # DECISION plan-2026-11-19T025425-51fde95b/D-004: end a suspended step with
    # throw(GeneratorExit), never close(). On Python 3.11 and 3.12 close() on an asend()
    # awaitable leaves the async generator "already running" (fixed in 3.14). Raise the
    # error after this cleanup and outside any finally, so it hides no other error.
    try:
        awaitable.throw(GeneratorExit)
    except (GeneratorExit, StopIteration, StopAsyncIteration):
        pass
    raise SuspendedInSyncModeError(
        f"{awaitable!r} suspended on {suspended_on!r} in sync mode"
    )


def _drive(awaitable: Any) -> Any:
    token = SYNC.set(True)
    try:
        return _step(awaitable)
    finally:
        SYNC.reset(token)


def run_sync(work: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine to completion on the caller's thread with no event loop.

    Returns what it returns and raises what it raises (``KeyboardInterrupt`` and
    ``SystemExit`` too); ``SYNC`` is restored. Anything that is not a coroutine (a test
    double's plain value) is returned as is. Raises :class:`SuspendedInSyncModeError` if
    the coroutine really suspends, after running its cleanup.
    """
    if not inspect.iscoroutine(work):
        return cast(T, work)
    try:
        return cast(T, _drive(work))
    finally:
        if inspect.getcoroutinestate(work) == inspect.CORO_CREATED:
            work.close()  # never started: no "never awaited" warning


def iterate_sync(agen: AsyncGenerator[T, None] | Iterator[T]) -> Iterator[T]:
    """Drive an async generator one ``next()`` at a time on the caller's thread.

    Lazy: nothing runs before the first ``next()``. ``SYNC`` is bound only WHILE a step
    runs, so a consumer may hop Contexts between steps. ``close()`` (or dropping the
    iterator) runs the generator's ``GeneratorExit`` arm and ``finally``. Anything that is
    not an async generator is iterated as is.
    """
    if not isinstance(agen, AsyncGenerator):
        yield from agen
        return
    try:
        while True:
            try:
                item = _drive(agen.asend(None))
            except StopAsyncIteration:
                return
            yield item
    finally:
        _drive(agen.aclose())


class _Stepper:
    """Steps a sync iterator and closes it once no worker step is inside it.

    Interface contract: ``step()`` returns the next item or the ``_DONE`` marker (it raises
    what the iterator raises) and may run inline or on a worker thread; ``close()`` runs on
    any thread, once, and never raises ``ValueError``: a generator cannot be closed while a
    worker is inside it, so a ``close()`` during a step is deferred to the end of that step.
    """

    def __init__(self, it: Iterator[Any]) -> None:
        self._it = it
        self._lock = threading.Lock()
        self._running = False
        self._closing = False
        self._closed = False

    def step(self) -> Any:
        with self._lock:
            if self._closed:
                return _DONE
            self._running = True
        try:
            return next(self._it, _DONE)
        finally:
            with self._lock:
                self._running = False
                deferred = self._closing
            if deferred:
                self._close_iterator()

    def close(self) -> None:
        with self._lock:
            if self._running:
                self._closing = True
                return
            self._closed = True
        self._close_iterator()

    def _close_iterator(self) -> None:
        close = getattr(self._it, "close", None)
        if close is not None:
            close()


async def aiterate(source: Iterable[T] | AsyncIterable[T]) -> AsyncGenerator[T, None]:
    """Iterate a sync or async iterable from async code, closing a sync source on exit.

    An async iterable is iterated natively and ``aclose``d on exit. A sync one is stepped
    inline in sync mode and one ``next`` per worker thread in async mode, so the loop is
    never blocked. A source that is both (litellm's stream wrapper) follows the mode: its
    sync side in sync mode, where there is no loop to run its async side on. A cancel or a
    timeout during a worker step stays that exception at once; the sync source is closed
    when that step ends (a worker is not stopped, as for any ``to_thread`` call).
    """
    if isinstance(source, AsyncIterable) and not (
        SYNC.get() and isinstance(source, Iterable)
    ):
        ait = source.__aiter__()
        try:
            async for item in ait:
                yield item
        finally:
            aclose = getattr(ait, "aclose", None)
            if aclose is not None:
                await aclose()
        return
    # DECISION plan-2026-11-19T025425-51fde95b/D-043: never close a sync source from the loop
    # thread while a worker step is inside it (ValueError "generator already executing" would
    # replace the cancel), and never await that step to end it (a cancel would wait for the
    # source). `_Stepper` defers the close to the end of the step. See decisions.md D-043.
    stepper = _Stepper(iter(source))
    try:
        while True:
            step = (
                stepper.step() if SYNC.get() else await asyncio.to_thread(stepper.step)
            )
            if step is _DONE:
                return
            yield cast(T, step)
    finally:
        stepper.close()


async def acall_stream(
    obj: Any, name: str, /, *args: Any, **kwargs: Any
) -> AsyncGenerator[Any, None]:
    """The stream form of :func:`acall`: yield the chunks of ``obj.<name>(...)``.

    Sync mode: the SYNC method (a patch of it still intercepts), iterated inline. Async mode:
    the ``a`` twin iterated natively, else the sync method on a worker thread, stepped one
    ``next`` per worker call (:func:`aiterate`). Lazy: the call itself runs at the first step.

    Failure: an error the source raises propagates unwrapped, as from ``obj.<name>`` itself.
    A ``break``, a cancel or a close of this generator closes the source (``aclosing``), so a
    provider stream is released; nothing is swallowed.
    """
    if SYNC.get():
        source = getattr(obj, name)(*args, **kwargs)
    else:
        twin = getattr(obj, async_name(name), None)
        source = (
            twin(*args, **kwargs)
            if twin is not None
            else await asyncio.to_thread(getattr(obj, name), *args, **kwargs)
        )
    async with aclosing(aiterate(source)) as items:
        async for item in items:
            yield item


async def asteps(
    bind: Callable[[], AbstractContextManager[Any]],
    source: AsyncGenerator[T, None],
) -> AsyncGenerator[T, None]:
    """Yield what ``source`` yields, entering ``bind()`` only WHILE ``source`` runs a step.

    ``bind`` makes a context manager (a ``ContextVar`` binding: a logger context, the event log
    scope), entered and left inside one step and around the final ``aclose``, never across a
    ``yield``: the asyncgen finalizer runs ``aclose`` in another Context, where a reset of a
    token set elsewhere raises ``ValueError``. Closing this generator closes ``source``.
    """
    # DECISION plan-2026-11-19T193704-f150ec28/D-014
    # Bind per STEP, never across a ``yield`` (probe p7): do NOT hold a ``with bind():`` around
    # the whole generator, even though it reads simpler. A consumer that breaks without
    # ``aclose`` has the finalizer close it in a NEW task, and the token reset raises there.
    try:
        while True:
            with bind():
                try:
                    item = await source.__anext__()
                except StopAsyncIteration:
                    return
            yield item
    finally:
        with bind():
            await source.aclose()
