"""Persistence for an agent's ``WorkingMemory``, which ``FileSessionStore`` leaves out.

Opt-in: nothing imports this module by default.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fsm_llm.context.filtering import redacting_json_default
from fsm_llm.engine.session import (
    SESSION_ID_RE,
    FileSessionStore,
    SessionState,
    SessionStore,
)
from fsm_llm.fileio import atomic_write, read_bytes
from fsm_llm.memory import WorkingMemory


def _check_id(session_id: str) -> None:
    """Refuse a session id ``FileSessionStore`` would refuse (path-traversal guard)."""
    if not SESSION_ID_RE.fullmatch(session_id):
        raise ValueError(
            f"invalid session id {session_id!r}: only [A-Za-z0-9_-] allowed"
        )


def save_working_memory(memory: WorkingMemory, path: str) -> None:
    """Atomically write a ``WorkingMemory`` snapshot to a JSON file.

    A value that is not JSON is written as ``"<redacted:TypeName>"``, NOT as its
    ``str()``: a ``set`` or a ``Path`` does not survive the round trip.
    """
    target = os.path.expanduser(path)
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # Never write through a fixed `.tmp` name (two writers share it and one replace consumes it); `fileio.atomic_write` gives each save its own temp file.
    # Never use `default=str` (an object's `__str__`, a secret, would reach disk); share FileSessionStore's hook, never a local copy.
    atomic_write(
        target,
        lambda fh: json.dump(
            memory.to_dict(),
            fh,
            ensure_ascii=False,
            indent=2,
            default=redacting_json_default,
        ),
    )


def load_working_memory(path: str) -> WorkingMemory:
    """Load a ``WorkingMemory`` snapshot written by ``save_working_memory``.

    ``OSError`` for a missing file and for one that is not a regular file (a FIFO).
    """
    raw = read_bytes(
        os.path.expanduser(path), None, regular_only=True, follow_symlinks=True
    )
    return WorkingMemory.from_dict(json.loads(raw.decode("utf-8")))


class MemorySessionStore(SessionStore):
    """A ``SessionStore`` that co-persists a ``WorkingMemory`` per session.

    Session state goes to *base* (default ``FileSessionStore(directory)``); each
    session's ``WorkingMemory`` is a JSON file under ``<directory>/_memory/``.
    *directory* defaults to that of a *base* that has one; a *base* with none needs it
    (``ValueError`` otherwise).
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
        """Persist a ``WorkingMemory`` for *session_id*."""
        save_working_memory(memory, str(self._mem_path(session_id)))

    def load_memory(self, session_id: str) -> WorkingMemory | None:
        """Load the ``WorkingMemory`` of *session_id*, ``None`` if absent."""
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
        """Persist the session state, then the working memory (two writes)."""
        self.save(session_id, state)
        self.save_memory(session_id, memory)

    def load_session_with_memory(
        self, session_id: str
    ) -> tuple[SessionState | None, WorkingMemory | None]:
        """Restore both the session state and the working memory."""
        return self.load(session_id), self.load_memory(session_id)
