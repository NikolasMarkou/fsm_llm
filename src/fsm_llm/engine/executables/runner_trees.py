"""``TreePolicy``: what a ``Runner`` does with the tree a run belongs to.

A TREE is a run a host started on a ``Runner`` and every run spawned from it. The policy
is ``TreePolicy`` itself without teams and ``team.TeamTree`` with ``Runner(team=True)``.
Every method but ``new_root_handle`` and ``forget_roots`` may read or write the log, so
an async caller offloads it.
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
        """The root of the tree of the run *handle*, read from the ``run/start`` records
        and cached (*parent* when the caller knows it and the run is not in the log
        yet)."""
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
        """Drop the cached roots of every tree none of the runs *live* returns is in.

        *live* answers ``None`` while a start is in flight: nothing is dropped then.
        Never waits for a held lock; *live* is called under the policy's lock.
        """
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
        """The id a new root run takes when it must be known before it starts."""
        return None

    def context_for(
        self, context: RunContext, handle: str, parent: str | None
    ) -> RunContext:
        """*context* as the run *handle* gets it."""
        return context

    def memory_of(self, run: str) -> Any:
        """The memory that holds the roster of the tree of *run*, or ``None``."""
        return self._context.memory

    def member_key(self, run: str, member: str) -> str:
        # the host's memory holds every tree's entries, so the key names the tree
        """The key of the roster entry of *member* in that memory."""
        return f"{self.root_of(run)}/{member}"

    def memory_changed(self, run: str) -> None:
        """What the Runner calls after it wrote to that memory."""
        return None
