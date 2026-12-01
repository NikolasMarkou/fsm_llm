"""
Persistence for agent WorkingMemory.

``fsm_llm.engine.session.FileSessionStore`` persists FSM conversation state but NOT an
agent's :class:`~fsm_llm.memory.WorkingMemory` (only the flat ``context_data``
dict is saved). So even when an agent correctly calls ``remember``, those facts
are lost on process restart. This module closes that gap additively:

- :func:`save_working_memory` / :func:`load_working_memory` — file helpers
  (atomic JSON, lossless for JSON-native buffer values).
- :class:`MemorySessionStore` — a ``SessionStore`` that wraps any base store and
  co-persists a ``WorkingMemory`` per session, so FSM state and working memory
  are saved/restored together through one object.

Nothing imports this by default; it is opt-in.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

from fsm_llm.context.filtering import redacting_json_default
from fsm_llm.engine.session import (
    SESSION_ID_RE,
    FileSessionStore,
    SessionState,
    SessionStore,
)
from fsm_llm.memory import WorkingMemory


def _check_id(session_id: str) -> None:
    """Refuse a session id ``FileSessionStore`` would refuse (path-traversal guard)."""
    if not SESSION_ID_RE.fullmatch(session_id):
        raise ValueError(
            f"invalid session id {session_id!r}: only [A-Za-z0-9_-] allowed"
        )


def save_working_memory(memory: WorkingMemory, path: str) -> None:
    """Atomically write a WorkingMemory snapshot to a JSON file.

    Values are serialised through ``fsm_llm.context.filtering.redacting_json_default``:
    a non-JSON value outside its exact stdlib scalar keep-set is written as
    ``"<redacted:TypeName>"``, NOT as its ``str()`` (a ``set`` or a ``Path``
    does not survive the round trip as usable text).
    """
    target = os.path.expanduser(path)
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # DECISION plan-2026-07-19T191147-4b664252/D-008 [STALE] (re-applies plan-2026-07-18/D-011)
    # Do NOT collapse this back to a fixed `f"{target}.tmp"` name. That shape
    # was measured at 562/1200 (47%) FileNotFoundError under 4 threads saving
    # one session: two writers share the temp path, and the first os.replace
    # consumes it out from under the second. `fsm_llm.engine.session.FileSessionStore.
    # save` is the reference implementation — keep the two in lockstep; this
    # file already regressed that fix once. The finally-with-exists-check (not
    # `except OSError`) is what cleans up on ANY failure, not just OSError.
    # `parent or "."`: the temp file MUST land on the same filesystem as the
    # target or os.replace raises EXDEV. A bare filename means the cwd.
    fd, tmp = tempfile.mkstemp(dir=parent or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            # DECISION plan-2026-09-22T080837-8b258a25/D-008
            # Do NOT use `default=str`: an object's `__str__` (a secret) would
            # reach disk. Share FileSessionStore's hook, never a local copy.
            json.dump(
                memory.to_dict(),
                fh,
                ensure_ascii=False,
                indent=2,
                default=redacting_json_default,
            )
            # Same durability as FileSessionStore.save: without the sync a
            # crash can leave the renamed target empty.
            fh.flush()
            os.fsync(fh.fileno())
        # Windows only: while another writer's os.replace holds the same target, this one
        # raises PermissionError (WinError 5); retry with a short backoff (about 0.3 s in all).
        # POSIX never retries: there PermissionError is a real permission problem. Written out
        # in each of the three save sites on purpose (plan d7719b03, D-010): the anchors of
        # these sites refuse a shared atomic-save helper without a maintainer decision.
        delays = iter(
            (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.05, 0.05, 0.05, 0.05, 0.05)
        )
        while True:
            try:
                os.replace(tmp, target)
                break
            except PermissionError:
                delay = next(delays, None) if sys.platform == "win32" else None
                if delay is None:
                    raise
                time.sleep(delay)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def load_working_memory(path: str) -> WorkingMemory:
    """Load a WorkingMemory snapshot previously written by save_working_memory."""
    with open(os.path.expanduser(path), encoding="utf-8") as fh:
        data = json.load(fh)
    return WorkingMemory.from_dict(data)


class MemorySessionStore(SessionStore):
    """A ``SessionStore`` that co-persists a ``WorkingMemory`` per session.

    Delegates all FSM session-state persistence to a wrapped base store
    (default: a :class:`FileSessionStore`), and stores each session's
    ``WorkingMemory`` as a sibling JSON file under ``<directory>/_memory/``.

    Use :meth:`save_session_with_memory` / :meth:`load_session_with_memory` to
    persist and restore both together.

    Args:
        base: Base store for ``SessionState``. Defaults to a
            ``FileSessionStore(directory)``.
        directory: Root directory. Required when ``base`` is omitted; also the
            location of the ``_memory`` subdir for WorkingMemory snapshots.
            When omitted beside a ``base`` that keeps its files in a directory
            (a ``FileSessionStore``), that directory is used; a ``base`` with
            none needs this argument (``ValueError`` otherwise).
    """

    def __init__(
        self,
        base: SessionStore | None = None,
        directory: str | Path | None = None,
    ) -> None:
        if base is None and directory is None:
            raise ValueError("provide either a base store or a directory")
        self._base = base or FileSessionStore(directory)  # type: ignore[arg-type]
        # The memory snapshots live beside the sessions: under ``directory``,
        # else under the directory of the base store (a ``FileSessionStore``
        # keeps it as ``_dir``). Do NOT fall back to a made-up ./sessions: a
        # custom base store would then write its snapshots elsewhere.
        root = directory if directory is not None else getattr(base, "_dir", None)
        if root is None:
            raise ValueError("provide a directory: the base store has none")
        self._mem_dir = Path(root) / "_memory"

    # --- SessionStore interface (delegates to base) -------------------
    def save(self, session_id: str, state: SessionState) -> None:
        self._base.save(session_id, state)

    def load(self, session_id: str) -> SessionState | None:
        return self._base.load(session_id)

    def delete(self, session_id: str) -> bool:
        removed = self._base.delete(session_id)
        mem_path = self._mem_path(session_id)
        if mem_path.exists():
            mem_path.unlink()
            removed = True
        return removed

    def list_sessions(self) -> list[str]:
        return self._base.list_sessions()

    # --- WorkingMemory co-persistence ---------------------------------
    def _mem_path(self, session_id: str) -> Path:
        _check_id(session_id)
        return self._mem_dir / f"{session_id}.mem.json"

    def save_memory(self, session_id: str, memory: WorkingMemory) -> None:
        """Persist a WorkingMemory for ``session_id``."""
        save_working_memory(memory, str(self._mem_path(session_id)))

    def load_memory(self, session_id: str) -> WorkingMemory | None:
        """Load the WorkingMemory for ``session_id`` (None if absent)."""
        path = self._mem_path(session_id)
        if not path.exists():
            return None
        return load_working_memory(str(path))

    def save_session_with_memory(
        self,
        session_id: str,
        state: SessionState,
        memory: WorkingMemory,
    ) -> None:
        """Persist both FSM session state and working memory atomically-ish."""
        self.save(session_id, state)
        self.save_memory(session_id, memory)

    def load_session_with_memory(
        self, session_id: str
    ) -> tuple[SessionState | None, WorkingMemory | None]:
        """Restore both FSM session state and working memory."""
        return self.load(session_id), self.load_memory(session_id)
