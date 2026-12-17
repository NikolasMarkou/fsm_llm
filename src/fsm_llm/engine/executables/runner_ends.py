"""``EndsMixin`` of ``Runner``: the tree a spawned run belongs to, and the end of the runs below a
run that ended or was cancelled (plan b437dce8 step 20).

A spawned run never outlives its spawner: once the spawner's log holds a ``run/end``, or the run is
cancelled by name (``team_cancel``), its ``run/end`` is ``aborted/cancelled``, and so is the end of
every run below it. A run that only STOPS (its token is set, the Runner closes, a budget is spent)
is not ended: it stays open and a later ``load`` resumes it.

Interface contract (module private to ``engine.executables``; the host is ``Runner``, ``_lock`` is
its leaf lock and ``_ending`` is read and written under it; every method reads or writes the log,
so an async caller offloads it):

- ``_stop_run(handle) -> bool``: have the open run *handle* end ``aborted/cancelled``: now when no
  leg of it is running (True: its ``run/end`` is in the log), else by the holder of that leg when
  it lets go (False; a spawned run's token is set, so the leg stops between its steps). Its
  children follow. From the call on no new leg of the run starts (``_ending``).
- ``_stop_children_of(parent)``: ``_stop_run`` of every indexed or hosted run *parent* spawned.
  Never raises an ``Exception``.
- ``_close_ending(handle) -> bool``: write the ``run/end`` of a run ``_stop_run`` marked, once
  nothing holds it; True when the run has ended. A run it closed leaves the index and its spawner
  is owed ``call_done``. A log another caller holds leaves the mark for the next try.
- ``_leg_over(handle) -> bool``: what the holder of a run calls when its work is done:
  ``_close_ending``, and whether the log holds the run's ``run/end`` (then its children are
  stopped).
- ``_orphaned(parent) -> bool``: whether *parent* or a run above it has a ``run/end``. False for a
  log that cannot be read.
- ``_root_of(handle, parent=None) -> str``: the root of the tree of the run *handle* (*parent* when
  the caller knows it and the run is not in the log yet), read from the ``run/start`` records.
- ``_forget_roots()``: drop the cached roots of every tree this Runner no longer serves (no
  indexed or hosted run, nothing owed, no start in flight). The cache is re-read from the logs, so
  a later ``_root_of`` of a dropped run still answers. Never waits for a lock that is held.
- ``_member_key(run, member) -> str``: the key of the roster entry of *member* in the memory that
  holds the roster of the tree of the run *run*. The host's memory holds every tree's entries, so
  the key names the tree.
"""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fsm_llm.core.codes import Reason, Status
from fsm_llm.engine.api.events import close_run
from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks

if TYPE_CHECKING:
    from .runner import _Run
    from .runner_children import _Host

__all__ = ["EndsMixin"]


def _apart(work: Callable[[], Any]) -> Any:
    """Run *work* in a fresh Context: a tool runs under the turn scope of its own run, and what
    it does to ANOTHER run must not be written into that run's log."""

    def body() -> Any:
        return work()

    return contextvars.Context().run(body)


def _spawner_of(start: Any) -> str | None:
    """The run that spawned the run of the ``run/start`` *start*, or ``None``."""
    parent = None if start is None else start.get("parent")
    return parent if isinstance(parent, str) and start.get("source") == "run" else None


class EndsMixin:
    """The end of the runs below an ended or cancelled run (see the module docstring)."""

    _lock: threading.Lock
    _runs: dict[str, _Run]
    _hosts: dict[str, _Host]
    _log: EventLog
    _ending: set[str]  # runs that end `aborted/cancelled` as soon as nothing holds them
    _roots: dict[str, str]
    _tree_lock: threading.Lock
    _owed: dict[str, str]
    _starting: int

    if TYPE_CHECKING:

        def _owe(self, child: str, parent: str) -> None: ...

    def _init_ends(self) -> None:
        self._ending = set()
        self._roots = {}
        self._tree_lock = threading.Lock()

    # ---- the tree -----------------------------------------------------------------------------

    def _root_of(self, handle: str, parent: str | None = None) -> str:
        with self._tree_lock:
            known = self._roots.get(handle)
        if known is not None:
            return known
        up = parent
        if up is None:
            up = _spawner_of(run_marks(self._log.read(handle))[0])
        root = handle
        seen = {handle}
        while up is not None and up not in seen:
            root = up
            seen.add(up)
            up = _spawner_of(run_marks(self._log.read(up))[0])
        with self._tree_lock:
            self._roots[handle] = root
        return root

    def _forget_roots(self) -> None:
        # not waited for: a team memory is read and saved under this lock, and the next caller
        # prunes what this one left
        if not self._roots or not self._tree_lock.acquire(blocking=False):
            return
        try:
            with self._lock:
                if self._starting:  # a run being started is not in the index yet
                    return
                live = {*self._runs, *self._hosts, *self._owed, *self._owed.values()}
            kept = {self._roots.get(handle, handle) for handle in live}
            self._roots = {h: root for h, root in self._roots.items() if root in kept}
        finally:
            self._tree_lock.release()

    def _member_key(self, run: str, member: str) -> str:
        return f"{self._root_of(run)}/{member}"

    def _orphaned(self, parent: str) -> bool:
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
    # leg still holds (its holder closes it in `_leg_over`: a `run/end` under a running leg would
    # be followed by that leg's events), and do NOT mark a run for its end on a cancel token or a
    # close of the Runner (those stops stay resumable). See decisions.md D-001.
    def _stop_run(self, handle: str) -> bool:
        with self._lock:
            self._ending.add(handle)
            host = self._hosts.get(handle)
            run = self._runs.get(handle)
            tokens = [] if host is None else [host.token]
            # a spawned run's own token; a root's context carries the Runner's, never set here
            if run is not None and run.parent is not None and run.context is not None:
                tokens.append(run.context.cancel)
            busy = host is not None or (run is not None and run.busy)
        for token in tokens:
            token.cancel()
        if busy:
            self._stop_children_of(handle)
            return False
        return self._close_ending(handle)

    def _stop_children_of(self, parent: str) -> None:
        with self._lock:
            children = [h for h, host in self._hosts.items() if host.parent == parent]
            children += [h for h, run in self._runs.items() if run.parent == parent]
        for child in dict.fromkeys(children):
            try:
                self._stop_run(child)
            except Exception as error:
                logger.warning(
                    f"Runner: the child run {child} is not stopped ({type(error).__name__})"
                )

    def _close_ending(self, handle: str) -> bool:
        with self._lock:
            if handle not in self._ending:
                return False
        try:
            start, end = run_marks(self._log.read(handle))
        except Exception as error:
            logger.warning(
                f"Runner: the log of run {handle} is unreadable ({type(error).__name__})"
            )
            return False
        if start is None:  # not started yet: its host closes it, or it never starts
            with self._lock:
                if handle not in self._hosts:
                    self._ending.discard(handle)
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
        with self._lock:
            self._ending.discard(handle)
            run = self._runs.get(handle)
            if run is not None and not run.busy:
                del self._runs[handle]
        parent = _spawner_of(start)
        if parent is not None:
            self._owe(handle, parent)
        self._stop_children_of(handle)
        return True

    def _leg_over(self, handle: str) -> bool:
        if self._close_ending(handle):
            return True
        try:
            ended = run_marks(self._log.read(handle))[1] is not None
        except Exception as error:
            logger.warning(
                f"Runner: the log of run {handle} is unreadable ({type(error).__name__})"
            )
            return False
        if ended:
            with self._lock:
                self._ending.discard(handle)
            self._stop_children_of(handle)
        return ended
