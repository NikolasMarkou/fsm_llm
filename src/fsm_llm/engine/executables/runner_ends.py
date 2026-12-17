"""``RunEnds`` of a ``Runner``: the end of the runs below a run that ended or was cancelled (plan
b437dce8 step 20).

A spawned run never outlives its spawner: once the spawner's log holds a ``run/end``, or the run is
cancelled by name (``team_cancel``), its ``run/end`` is ``aborted/cancelled``, and so is the end of
every run below it. A run that only STOPS (its token is set, the Runner closes, a budget is spent)
is not ended: it stays open and a later ``load`` resumes it.

Interface contract (module private to ``engine.executables``; ``RunEnds(table, log)`` is a part of
one ``Runner`` and works on its ``RunTable``; every method reads or writes the log, so an async
caller offloads it):

- ``stop_run(handle) -> bool``: have the open run *handle* end ``aborted/cancelled``: now when no
  leg of it is running (True: its ``run/end`` is in the log), else by the holder of that leg when
  it lets go (False; a spawned run's token is set, so the leg stops between its steps). Its
  children follow. From the call on no new leg of the run starts (``RunTable.ending``).
- ``stop_children_of(parent)``: ``stop_run`` of every indexed or hosted run *parent* spawned.
  Never raises an ``Exception``.
- ``close_ending(handle) -> bool``: write the ``run/end`` of a run ``stop_run`` marked, once
  nothing holds it; True when the run has ended. A run it closed leaves the index and its spawner
  is owed ``call_done``. A log another caller holds leaves the mark for the next try.
- ``leg_over(handle) -> bool``: what the holder of a run calls when its work is done:
  ``close_ending``, and whether the log holds the run's ``run/end`` (then its children are
  stopped).
- ``orphaned(parent) -> bool``: whether *parent* or a run above it has a ``run/end``. False for a
  log that cannot be read.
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
    """The end of the runs below an ended or cancelled run (see the module docstring)."""

    def __init__(self, table: RunTable, log: EventLog) -> None:
        self._table = table
        self._log = log

    def orphaned(self, parent: str) -> bool:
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

    # DECISION plan-2026-12-16T004830-b437dce8/D-001
    # A spawned run never outlives its spawner's `run/end`, and the end is WRITTEN. Do NOT only set
    # the child's token (a child that waits is hosted by nobody: it kept its `max_live` slot and
    # `expire`, `notify` and the team tools drove it, model calls included), do NOT close a run a
    # leg still holds (its holder closes it in `leg_over`: a `run/end` under a running leg would
    # be followed by that leg's events), and do NOT mark a run for its end on a cancel token or a
    # close of the Runner (those stops stay resumable). See decisions.md D-001.
    def stop_run(self, handle: str) -> bool:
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
