"""``Progress``: the stage of the call a design session is making.

A build, a change or a try can take a minute or more on a local model. The session sets its
STAGE on this holder and two readers show it: the monitor page polls it while a request runs,
and the CLI chat prints a line when the stage changes. The holder is all they share: a reader
never touches the session, the agent or a lock of either, so reading it can never wait for the
call it describes. Thread-safe: one leaf lock held for a few assignments.
"""

# A stage is a word of ``STAGES`` plus two whole numbers and ``round``, never model or draft text; the holder takes no session lock and no reader calls into the session.

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

__all__ = ["STAGES", "Progress"]

STAGES = (
    "collect",
    "build",
    "edit",
    "repair",
    "judge",
    "run",
)
# fixed words for a terminal (the page has its own table); never longer than a line
LABELS = {
    "collect": "Collecting your requirements",
    "build": "Building the draft",
    "edit": "Writing the change",
    "repair": "Repairing the draft",
    "judge": "Checking the draft",
    "run": "Running the draft",
}


def _whole(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a whole number, not {value!r}")
    return value


def _detail(k: int | None, n: int | None) -> str:
    if k is None and n is None:
        return ""
    if k is None or n is None:
        raise ValueError("k and n are given together")
    return f"round {_whole(k, 'k')} of {_whole(n, 'n')}"


class Progress:
    """The stage holder of one design session.

    A stage is a word of ``STAGES``; ``k`` and ``n`` (whole numbers, given together) become the
    detail ``"round <k> of <n>"`` and nothing else ever does. ``ValueError`` for a stage outside
    the vocabulary or a ``k`` or ``n`` that is not a whole number.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._depth = 0
        self._stage = ""
        self._detail = ""
        self._opened = 0.0
        self._since = 0.0
        self._listeners: list[Callable[[str, str], None]] = []

    def _check(self, stage: str) -> None:
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, not {stage!r}")

    @contextmanager
    def call(
        self,
        stage: str,
        *,
        k: int | None = None,
        n: int | None = None,
    ) -> Iterator[None]:
        """Open a call at ``stage`` (a nested call joins the open one); the holder is empty
        again when the outermost one ends, by any exit."""
        self._check(stage)
        detail = _detail(k, n)
        with self._lock:
            self._depth += 1
            first = self._depth == 1
            if first:
                self._opened = self._since = self._clock()
                self._stage, self._detail = stage, detail
        if first:
            self._tell(stage, detail)
        else:
            self.stage(stage, k=k, n=n)
        try:
            yield
        finally:
            with self._lock:
                self._depth -= 1
                if self._depth == 0:
                    self._stage = self._detail = ""

    def stage(
        self,
        stage: str,
        *,
        k: int | None = None,
        n: int | None = None,
    ) -> None:
        """Move the open call to ``stage``; nothing when no call is open (a late report of a
        worker that outlived its call leaves nothing behind)."""
        self._check(stage)
        detail = _detail(k, n)
        with self._lock:
            if self._depth == 0 or (stage, detail) == (self._stage, self._detail):
                return
            self._stage, self._detail = stage, detail
            self._since = self._clock()
        self._tell(stage, detail)

    def current(self) -> dict[str, Any] | None:
        """``None`` with no call open, else ``{"stage", "detail", "seconds", "stage_seconds"}``:
        the seconds since the call opened and since the stage began, on the injected clock."""
        with self._lock:
            if self._depth == 0:
                return None
            now = self._clock()
            return {
                "stage": self._stage,
                "detail": self._detail,
                "seconds": round(max(0.0, now - self._opened), 1),
                "stage_seconds": round(max(0.0, now - self._since), 1),
            }

    def listen(self, callback: Callable[[str, str], None]) -> Callable[[], None]:
        """Call ``callback(stage, detail)`` on each CHANGE of stage or detail; the returned
        function removes it. It runs on the thread that moved the stage, outside the lock, and
        an exception it raises is dropped (a broken terminal pipe must not end a build)."""
        with self._lock:
            self._listeners.append(callback)

        def stop() -> None:
            with self._lock:
                if callback in self._listeners:
                    self._listeners.remove(callback)

        return stop

    def _tell(self, stage: str, detail: str) -> None:
        with self._lock:
            heard = list(self._listeners)
        for callback in heard:
            try:
                callback(stage, detail)
            except Exception:  # a listener never ends the call it watches
                continue

    # ------------------------------------------------------------------ the builders' hooks

    def agent_round(self, round: int, rounds: int) -> None:
        """``MetaBuilderAgent.stage_hook``: round 0 is the build, a later one a repair round."""
        if round <= 0:
            self.stage("build")
        else:
            self.stage("repair", k=round, n=rounds)

    def lane(self, stage: str, round: int, rounds: int) -> None:
        """``EditLane``'s ``on_stage``: ``edit`` and ``judge`` carry no detail, ``repair`` does."""
        if stage == "repair":
            self.stage("repair", k=round, n=rounds)
        else:
            self.stage(stage)


def line(stage: str, detail: str) -> str:
    """A stage as one line for a terminal: its fixed words and its detail (``Repairing the draft
    (round 1 of 2)``); an unknown stage reads as ``Working``."""
    text = LABELS.get(stage, "Working")
    return f"{text} ({detail})" if detail else text
