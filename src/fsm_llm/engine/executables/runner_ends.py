"""``RunEnds`` of a ``Runner``: the end of the runs below an ended or cancelled run.

A spawned run never outlives its spawner: once the spawner's log holds a ``run/end``, or
the run is cancelled by name (``team_cancel``), it ends ``aborted/cancelled`` and so
does every run below it. A run that only STOPS (a set token, a closing Runner, a spent
budget) is not ended: it stays open and a later ``load`` resumes it. Every method reads
or writes the log, so an async caller offloads it.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable
from typing import Any

from fsm_llm.core.codes import Reason, Status
from fsm_llm.engine.api.events import close_run
from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks

from .runner_table import RunTable
from .runner_trees import _spawner_of

__all__ = ["RunEnds"]


def _apart(work: Callable[[], Any]) -> Any:
    """Run *work* in a fresh Context: a tool runs under the turn scope of its own run, and what
    it does to ANOTHER run must not be written into that run's log."""

    def body() -> Any:
        return work()

    return contextvars.Context().run(body)


class RunEnds:
    """The end of the runs below an ended or cancelled run."""

    def __init__(self, table: RunTable, log: EventLog) -> None:
        self._table = table
        self._log = log

    def orphaned(self, parent: str) -> bool:
        """True when *parent* or a run above it has a ``run/end``."""
        above: str | None = parent
        seen: set[str] = set()
        while above is not None and above not in seen:
            seen.add(above)
            try:
                start, end = run_marks(self._log.read(above))
            except Exception as error:
                logger.warning(
                    f"Runner: the log of run {above} is unreadable ({type(error).__name__})"
                )
                return False
            if end is not None:
                return True
            above = _spawner_of(start)
        return False

    # ---- the end ------------------------------------------------------------------------------

    # A spawned run never outlives its spawner's `run/end` and its end is written: never only set its token, and never close a run a leg still holds.
    def stop_run(self, handle: str) -> bool:
        """Have the open run *handle* end ``aborted/cancelled``, and then its children.

        True when no leg of it is running: its ``run/end`` is in the log now. Else
        False: the holder of that leg closes it when it lets go. No new leg of the run
        starts after this.
        """
        with self._table.lock:
            self._table.ending.add(handle)
            host = self._table.hosts.get(handle)
            run = self._table.runs.get(handle)
            tokens = [] if host is None else [host.token]
            # a spawned run's own token; a root's context carries the Runner's, never set here
            if run is not None and run.parent is not None and run.context is not None:
                tokens.append(run.context.cancel)
            busy = host is not None or (run is not None and run.busy)
        for token in tokens:
            token.cancel()
        if busy:
            self.stop_children_of(handle)
            return False
        return self.close_ending(handle)

    def stop_children_of(self, parent: str) -> None:
        """``stop_run`` of every indexed or hosted run *parent* spawned. Never raises."""
        with self._table.lock:
            children = [
                h for h, host in self._table.hosts.items() if host.parent == parent
            ]
            children += [
                h for h, run in self._table.runs.items() if run.parent == parent
            ]
        for child in dict.fromkeys(children):
            try:
                self.stop_run(child)
            except Exception as error:
                logger.warning(
                    f"Runner: the child run {child} is not stopped ({type(error).__name__})"
                )

    def close_ending(self, handle: str) -> bool:
        """Write the ``run/end`` of a run ``stop_run`` marked, once nothing holds it;
        True when it has ended. A log another caller holds leaves the mark for the next
        try."""
        with self._table.lock:
            if handle not in self._table.ending:
                return False
        try:
            start, end = run_marks(self._log.read(handle))
        except Exception as error:
            logger.warning(
                f"Runner: the log of run {handle} is unreadable ({type(error).__name__})"
            )
            return False
        if start is None:  # not started yet: its host closes it, or it never starts
            with self._table.lock:
                if handle not in self._table.hosts:
                    self._table.ending.discard(handle)
            return False
        if end is None:
            fields = {
                "target": start.get("target"),
                "status": Status.ABORTED.value,
                "reason": Reason.CANCELLED.value,
                "template_identity": start.get("template_identity"),
                "instance_identity": start.get("instance_identity"),
            }
            try:
                _apart(lambda: close_run(self._log, handle, **fields))
            except Exception as error:
                logger.warning(
                    f"Runner: the cancelled run {handle} is not closed ({type(error).__name__})"
                )
                return False
        with self._table.lock:
            self._table.ending.discard(handle)
            run = self._table.runs.get(handle)
            if run is not None and not run.busy:
                del self._table.runs[handle]
        parent = _spawner_of(start)
        if parent is not None:
            self._table.owe(handle, parent)
        self.stop_children_of(handle)
        return True

    def leg_over(self, handle: str) -> bool:
        """What the holder of a run calls when its work is done: ``close_ending``, then
        whether the log holds the run's ``run/end`` (its children are stopped then)."""
        if self.close_ending(handle):
            return True
        try:
            ended = run_marks(self._log.read(handle))[1] is not None
        except Exception as error:
            logger.warning(
                f"Runner: the log of run {handle} is unreadable ({type(error).__name__})"
            )
            return False
        if ended:
            with self._table.lock:
                self._table.ending.discard(handle)
            self.stop_children_of(handle)
        return ended
