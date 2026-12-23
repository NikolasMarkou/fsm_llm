"""Thread-pool fan-out with Ctrl-C and SIGTERM handling."""

from __future__ import annotations

import signal
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from typing import Any, TypeVar

T = TypeVar("T")


@contextmanager
def sigterm_as_interrupt() -> Iterator[None]:
    """For the duration of the block, SIGTERM raises ``KeyboardInterrupt``.

    So a SIGTERM takes the Ctrl-C path (queued work cancelled, the partial
    report written) instead of ending the process. The previous handler is
    restored on exit. Outside the main thread nothing is installed, and a
    SIGTERM the process ignores (``SIG_IGN``) stays ignored.
    """
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    ):
        yield
        return

    def _raise_interrupt(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, _raise_interrupt)
    try:
        yield
    finally:
        # ``None``: the old handler was installed from C, so it cannot be put back.
        signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)


def run_interruptible(
    work: Callable[[T], Any],
    items: Iterable[T],
    workers: int,
    on_done: Callable[[T, Future[Any]], None],
) -> bool:
    """Run ``work(item)`` for every item on ``workers`` threads.

    ``on_done(item, future)`` runs on the calling thread, in completion order,
    with a finished future. Returns ``False`` when every item finished, ``True``
    when a ``KeyboardInterrupt`` (Ctrl-C, or SIGTERM on the main thread)
    arrived: queued items are cancelled. Work that is already running cannot be
    stopped: it finishes in the background, unreported. Any other exception
    from ``on_done`` cancels the queue the same way and propagates.
    """
    with sigterm_as_interrupt():
        pool = ThreadPoolExecutor(max_workers=workers)
        finished = False
        try:
            futures = {pool.submit(work, item): item for item in items}
            for future in as_completed(futures):
                on_done(futures[future], future)
            finished = True
        except KeyboardInterrupt:
            return True
        finally:
            pool.shutdown(wait=finished, cancel_futures=not finished)
        return False
