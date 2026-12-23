"""The builder sessions of the dashboard: who exists, who is busy, what counts against the caps.

``BuilderSessions`` is the slot state machine behind ``routes_builder``. It knows nothing of HTTP
or of what a session object does (the routes parse, call the agent and map a ``SessionRefused`` to
a status); the server holds ONE instance, ``_builder_store``.

Interface contract
------------------
``sessions`` maps a session id to ``(agent, last_used)``, ``busy`` holds the ids with a worker in
flight and ``starting`` the tokens of the starts in flight. All are read and mutated on the event
loop; a check and the change that depends on it share one scope of ``lock()``.

``reserve(*, max_sessions, max_running) -> token``
  take a start slot. ``SessionCapReached`` when the sessions, the running orphans and the starts
  in flight fill ``max_sessions`` even after idle completed sessions were dropped,
  ``RunningCapReached`` when ``max_running`` workers run with no session of their own.
``drop_start(token)``, ``detach_start(token, work)``, ``await commit(token, agent) -> session_id``
  the three ends of a reservation: given back now, given back when the thread behind ``work``
  ends, or turned into a session.
``await claim(session_id, eligible=None) -> agent``
  take the one slot of a session. ``UnknownSession``, ``SessionBusy``, or ``SessionNotEligible``
  when ``eligible`` says no to the stored object (no slot is taken then).
``await release(session_id, agent)``, ``release_when_done(session_id, agent, work)``
  give the slot back and stamp the last use, now or when the thread behind ``work`` ends. A
  session deleted meanwhile stays deleted.
``await lookup(session_id) -> (agent, busy) | None``
  one read of a session; takes no slot.
``await delete(session_id, *, force) -> bool``
  drop a session, true when there was one; ``SessionBusy`` while it is busy, unless ``force``.
``await sweep()``
  drop the idle sessions unused for longer than ``SESSION_TTL_SECONDS``.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from typing import Any

from fsm_llm.logging import logger

SESSION_TTL_SECONDS = 3600.0  # 1 hour since last use


class SessionRefused(Exception):
    """A session or a slot was not given; the subclass says why."""


class UnknownSession(SessionRefused):
    """No session has that id."""


class SessionBusy(SessionRefused):
    """A worker of the session is still running."""


class SessionNotEligible(SessionRefused):
    """The stored object is not of the kind the caller asked for."""


class SessionCapReached(SessionRefused):
    """Every session slot is held."""


class RunningCapReached(SessionRefused):
    """``running`` workers run with no session of their own, the most allowed."""

    def __init__(self, running: int) -> None:
        super().__init__(running)
        self.running = running


class _LoopLock(asyncio.Lock):
    """An asyncio.Lock that remembers its loop (None: made with no loop running)."""

    def __init__(self, loop: asyncio.AbstractEventLoop | None) -> None:
        super().__init__()
        self.owner = loop


class BuilderSessions:
    """The session table of the builder routes; see the module contract."""

    def __init__(self) -> None:
        self.sessions: dict[str, tuple[Any, float]] = {}
        # Session IDs with an in-flight `send` or command: guards against concurrent sends to
        # the same MetaBuilderAgent corrupting its internal state (the agent is not
        # re-entrant). Mutated only under lock().
        self.busy: set[str] = set()
        # Starts in flight, one token each, reserved in the same lock block as the cap check and counted against both bounds until the thread ends (a timed-out start still runs).
        self.starting: set[str] = set()
        # Strong references to fire-and-forget tasks (the loop keeps only weak ones).
        self._background_tasks: set[asyncio.Future[Any]] = set()
        # Initialized lazily to avoid creating an asyncio.Lock before an event loop exists.
        # One per running loop: a contended Lock binds to one loop and raises on another.
        self._lock: _LoopLock | None = None

    def lock(self) -> asyncio.Lock:
        """The lock of the table, made anew for another running loop."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if self._lock is None or self._lock.owner is not loop:
            self._lock = _LoopLock(loop)
        return self._lock

    # ------------------------------------------------------------------ a start

    async def reserve(self, *, max_sessions: int, max_running: int) -> str:
        async with self.lock():
            # A force-deleted build whose worker still runs stays counted against both bounds until its thread ends; a model call cannot be stopped.
            orphans = len(self.busy - self.sessions.keys())
            running = orphans + len(self.starting)
            held = len(self.sessions) + running
            if held >= max_sessions:
                self.evict_completed(held - max_sessions + 1)  # D-025
                if len(self.sessions) + running >= max_sessions:
                    raise SessionCapReached
            if running >= max_running:
                raise RunningCapReached(running)
            token = uuid.uuid4().hex
            self.starting.add(token)  # reserved before the model call
        return token

    def drop_start(self, token: str) -> None:
        self.starting.discard(token)

    def detach_start(self, token: str, work: asyncio.Future[Any]) -> None:
        """The request gave up on a start whose thread runs on: its slot is held until the
        thread ends. No await: callable from an except arm."""

        def _ended(fut: asyncio.Future[Any]) -> None:
            if not fut.cancelled():
                fut.exception()  # retrieved: a late failure is not logged by the loop
            self.starting.discard(token)

        work.add_done_callback(_ended)  # a future already done runs it on the next tick

    async def commit(self, token: str, agent: Any) -> str:
        session_id = f"builder-{uuid.uuid4().hex[:8]}"
        try:
            async with self.lock():
                self.sessions[session_id] = (agent, time.time())
        finally:
            self.starting.discard(token)
        return session_id

    # ------------------------------------------------------------------ the slot of a session

    async def claim(
        self, session_id: str, eligible: Callable[[Any], bool] | None = None
    ) -> Any:
        async with self.lock():
            entry = self.sessions.get(session_id)
            if entry is None:
                raise UnknownSession(session_id)
            if session_id in self.busy:
                raise SessionBusy(session_id)
            if eligible is not None and not eligible(entry[0]):
                raise SessionNotEligible(session_id)
            self.busy.add(session_id)
        return entry[0]

    async def release(self, session_id: str, agent: Any) -> None:
        async with self.lock():
            self.busy.discard(session_id)
            if session_id in self.sessions:
                self.sessions[session_id] = (agent, time.time())

    def release_when_done(
        self, session_id: str, agent: Any, work: asyncio.Future[Any]
    ) -> None:
        def _ended(fut: asyncio.Future[Any]) -> None:
            if not fut.cancelled():
                fut.exception()  # retrieved: a late failure is not logged by the loop
            task = asyncio.ensure_future(self.release(session_id, agent))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

        work.add_done_callback(_ended)

    # ------------------------------------------------------------------ the table

    async def lookup(self, session_id: str) -> tuple[Any, bool] | None:
        async with self.lock():
            entry = self.sessions.get(session_id)
            busy = session_id in self.busy
        return None if entry is None else (entry[0], busy)

    async def delete(self, session_id: str, *, force: bool) -> bool:
        async with self.lock():
            if session_id in self.busy and not force:
                raise SessionBusy(session_id)
            return self.sessions.pop(session_id, None) is not None

    async def sweep(self) -> None:
        now = time.time()
        async with self.lock():
            stale = [
                sid
                for sid, (_, ts) in self.sessions.items()
                if now - ts > SESSION_TTL_SECONDS and sid not in self.busy
            ]
            for sid in stale:
                self.sessions.pop(sid, None)
                logger.debug(f"Cleaned up stale builder session: {sid}")

    # A completed build stays a session until its TTL or a delete and counts against the session cap only; at the cap a start evicts the oldest idle completed ones, never a running one.
    def evict_completed(self, count: int) -> None:
        """Drop up to *count* idle completed sessions, oldest first. The caller holds the
        session lock; an idle agent is not being mutated, so ``is_complete`` is safe."""
        done = sorted(
            (ts, sid)
            for sid, (agent, ts) in self.sessions.items()
            if sid not in self.busy and agent.is_complete() is True
        )
        for _, sid in done[:count]:
            del self.sessions[sid]
            logger.debug(f"Evicted completed builder session at the cap: {sid}")


_builder_store = BuilderSessions()
