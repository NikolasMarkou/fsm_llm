"""``TreePolicy``: what a ``Runner`` does with the tree a run belongs to.

A TREE is a run a host started on a ``Runner`` and every run spawned from it, to any depth. A
``Runner`` owns one policy and asks it: ``TreePolicy`` itself for a ``Runner`` without teams, its
subclass ``team.TeamTree`` for ``Runner(team=True)``.

Interface contract (module private to ``engine.executables``; every method but ``new_root_handle``
and ``forget_roots`` may read or write the log, so an async caller offloads it):

- ``root_of(handle, parent=None) -> str``: the root of the tree of the run *handle* (*parent* when
  the caller knows it and the run is not in the log yet), read from the ``run/start`` records and
  cached.
- ``forget_roots(live)``: drop the cached roots of every tree none of the runs *live* returns is
  in (*live* answers ``None`` while a start is in flight: nothing is dropped). The cache is re-read
  from the logs, so a later ``root_of`` of a dropped run still answers. Never waits for a lock that
  is held; *live* is called under the policy's lock.
- ``new_root_handle(executable) -> str | None``: the id a new root run takes when it must be known
  before the run starts, else ``None``.
- ``context_for(context, handle, parent) -> RunContext``: *context* as the run *handle* gets it.
- ``memory_of(run)``: the memory that holds the roster of the tree of the run *run*, or ``None``.
- ``member_key(run, member) -> str``: the key of the roster entry of *member* in that memory.
- ``memory_changed(run)``: what the Runner calls after it wrote to that memory.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Collection
from typing import Any

from fsm_llm.engine.context import RunContext
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks

__all__ = ["TreePolicy"]


def _spawner_of(start: Any) -> str | None:
    """The run that spawned the run of the ``run/start`` *start*, or ``None``."""
    parent = None if start is None else start.get("parent")
    return parent if isinstance(parent, str) and start.get("source") == "run" else None


class TreePolicy:
    """The trees of a ``Runner`` without teams: the host's one memory holds every roster."""

    def __init__(self, log: EventLog, context: RunContext) -> None:
        self._log = log
        self._context = context
        self._roots: dict[str, str] = {}
        self._tree_lock = threading.Lock()

    def root_of(self, handle: str, parent: str | None = None) -> str:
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

    def forget_roots(self, live: Callable[[], Collection[str] | None]) -> None:
        # not waited for: a team memory is read and saved under this lock, and the next caller
        # prunes what this one left
        if not self._roots or not self._tree_lock.acquire(blocking=False):
            return
        try:
            runs = live()
            if runs is None:
                return
            kept = {self._roots.get(handle, handle) for handle in runs}
            self._roots = {h: root for h, root in self._roots.items() if root in kept}
        finally:
            self._tree_lock.release()

    def new_root_handle(self, executable: Any) -> str | None:
        return None

    def context_for(
        self, context: RunContext, handle: str, parent: str | None
    ) -> RunContext:
        return context

    def memory_of(self, run: str) -> Any:
        return self._context.memory

    def member_key(self, run: str, member: str) -> str:
        # the host's memory holds every tree's entries, so the key names the tree
        return f"{self.root_of(run)}/{member}"

    def memory_changed(self, run: str) -> None:
        return None
