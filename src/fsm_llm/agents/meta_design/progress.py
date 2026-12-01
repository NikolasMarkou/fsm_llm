"""
``Progress``: the stage of the call a design session is making (plan 030aea07, step 21).

A build, a change, a try or a question can take a minute or more on a local model. The session
sets the STAGE it is in on this holder, and two readers show it: the monitor page polls
``GET /api/builder/progress/{session_id}`` while a request runs, and the CLI chat prints a line
whenever the stage changes. The holder is the only thing they share: a reader never touches the
session, the agent or a lock of either, so reading it can never wait for the call it describes.

Interface contract
------------------
``STAGES``
  the closed vocabulary: ``collect`` (the requirement chat before a build), ``build`` (the model
  writes the first spec of a build or a workflow or agent change), ``edit`` (the model writes the
  op list of an FSM change), ``repair`` (a repair round, ``round k of n``), ``judge`` (the
  checker reads a result: code, usually a few milliseconds), ``run`` (a try, ``script i of n`` in
  an auto try), ``write`` (the scenario writer of an auto try), ``ask`` and ``ideas``.
``Progress(clock=time.monotonic)``
  ``call(stage, *, k=None, n=None, word="round")`` is a context manager that opens one CALL at its
  first stage: a nested ``call`` (a fix is an edit) joins the outer one, and the holder is empty
  again when the outermost one ends, by any exit. ``stage(stage, *, k=None, n=None,
  word="round")`` moves the open call to another stage; it does nothing when no call is open (a
  late report of a worker that outlived its call cannot leave a stage behind). ``k`` and ``n``
  become the detail ``"<word> <k> of <n>"`` and nothing else ever does: ``word`` is ``round`` or
  ``script``, ``k`` and ``n`` are whole numbers. ``ValueError`` for a stage or a word outside the
  vocabulary and for a ``k`` or ``n`` that is not a whole number (a programmer error).
``current() -> dict | None``
  ``None`` with no call open, else ``{"stage", "detail", "seconds", "stage_seconds"}``: the
  stage, its detail (``""`` for none), the seconds since the call opened and since the stage
  began (both from the injected clock, never a wall-clock time). Cheap and thread-safe: it takes
  one leaf lock held only for a few assignments.
``listen(callback) -> Callable[[], None]``
  ``callback(stage, detail)`` runs on the thread that moved the stage, once for each CHANGE of
  stage or detail (not for a repeat), outside the lock; an exception it raises is dropped (a
  broken pipe on a terminal must not end a build). Returns the function that removes it.
``agent_round(round, rounds)`` and ``lane(stage, round, rounds)``
  the two hooks the builders call (``MetaBuilderAgent.stage_hook`` and ``EditLane``'s
  ``on_stage``); each maps a round number to a stage and sets it.
"""

# DECISION plan-2026-11-30T235344-030aea07/D-030
# A stage is a word of ``STAGES`` and a detail built only from two whole numbers and the word
# ``round`` or ``script``. It is NEVER a message of a model, a finding, an exception or any text
# that came from a draft: the page and a terminal print it without further thought, and a
# progress line that quoted model text would be a second output channel outside every defang rule.
# The holder is read by a route and a CLI listener with no reference to the session, so it takes
# no session or slot lock. Do NOT add a free-text label argument, do NOT let a reader call into
# the session or the agent to ask where it is (the agent is not re-entrant and a busy session is
# exactly the case being read), and do NOT make a stage that is set outside an open call stay.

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
    "write",
    "ask",
    "ideas",
)
_WORDS = ("round", "script")
# fixed words for a terminal (the page has its own table); never longer than a line
LABELS = {
    "collect": "Collecting your requirements",
    "build": "Building the draft",
    "edit": "Writing the change",
    "repair": "Repairing the draft",
    "judge": "Checking the draft",
    "run": "Running the draft",
    "write": "Writing user scripts",
    "ask": "Reading the draft for your question",
    "ideas": "Thinking of more ideas",
}


def _whole(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a whole number, not {value!r}")
    return value


def _detail(k: int | None, n: int | None, word: str) -> str:
    if word not in _WORDS:
        raise ValueError(f"word must be one of {_WORDS}, not {word!r}")
    if k is None and n is None:
        return ""
    if k is None or n is None:
        raise ValueError("k and n are given together")
    return f"{word} {_whole(k, 'k')} of {_whole(n, 'n')}"


class Progress:
    """The stage holder of one design session; see the module contract."""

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
        word: str = "round",
    ) -> Iterator[None]:
        """Open a call at ``stage`` (or join the open one); empty again when the outermost ends."""
        self._check(stage)
        detail = _detail(k, n, word)
        with self._lock:
            self._depth += 1
            first = self._depth == 1
            if first:
                self._opened = self._since = self._clock()
                self._stage, self._detail = stage, detail
        if first:
            self._tell(stage, detail)
        else:
            self.stage(stage, k=k, n=n, word=word)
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
        word: str = "round",
    ) -> None:
        """Move the open call to ``stage``; nothing when no call is open."""
        self._check(stage)
        detail = _detail(k, n, word)
        with self._lock:
            if self._depth == 0 or (stage, detail) == (self._stage, self._detail):
                return
            self._stage, self._detail = stage, detail
            self._since = self._clock()
        self._tell(stage, detail)

    def current(self) -> dict[str, Any] | None:
        """The stage of the open call, else ``None``; see the module contract."""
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
        """Call ``callback(stage, detail)`` on each change; the returned function removes it."""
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
