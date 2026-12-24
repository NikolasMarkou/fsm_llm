"""CPU-time stopwatch for tests."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

__all__ = ["CpuTimer", "cpu_timer"]


class CpuTimer:
    """CPU seconds spent inside one ``with cpu_timer():`` block.

    ``elapsed`` reads the seconds so far while the block is open and the final
    total after it closed (a block that raised still sets it).
    """

    def __init__(self, read_clock: Callable[[], float]) -> None:
        self._read = read_clock
        self._start = read_clock()
        self._stop: float | None = None

    @property
    def elapsed(self) -> float:
        end = self._read() if self._stop is None else self._stop
        return end - self._start


@contextmanager
def cpu_timer(*, thread: bool = False) -> Iterator[CpuTimer]:
    """Measure the CPU time of a computation, not the wall time it took."""
    read_clock = time.thread_time if thread else time.process_time
    timer = CpuTimer(read_clock)
    try:
        yield timer
    finally:
        timer._stop = read_clock()
