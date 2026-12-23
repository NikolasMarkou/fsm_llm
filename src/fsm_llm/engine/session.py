"""
Session persistence for FSM-LLM conversations.

``SessionStore`` is the interface. ``FileSessionStore`` keeps one JSON file per session;
``EventLogSessionStore`` reads a session back from an event log.

Usage::

    from fsm_llm import API, FileSessionStore

    store = FileSessionStore("./sessions")
    api = API.from_file("bot.json", model="gpt-4", session_store=store)
    conv_id, response = api.start_conversation()
    response = api.converse("Hello!", conv_id)  # auto-saved after each turn
    api.save_session(conv_id)  # explicit save
"""

from __future__ import annotations

import abc
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from fsm_llm.context.filtering import redacting_json_default
from fsm_llm.fileio import atomic_write, read_bytes
from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog, EventLogError, EventPayloadError
from fsm_llm.runtime.stores import (
    SessionProjection,
    check_conversation_id,
    fold_session,
    projection_from_legacy_file,
)

# One id rule for _path, list_sessions and ``MemorySessionStore``, matched with
# ``fullmatch``: ``$`` in a ``re.match`` pattern also matches before a trailing
# newline ("abc\n").
SESSION_ID_RE = re.compile(r"[a-zA-Z0-9_\-]+")

# The ``SessionState.metadata`` keys of a session loaded from the event log (the shape is
# documented on ``EventLogSessionStore``; ``SessionState`` itself has no field for them).
METADATA_PROVENANCE = "pipeline_extracted"
METADATA_COMPLETION_CONTEXT = "completion_context"
METADATA_UNKNOWN_TOOL_CALLS = "unknown_tool_calls"
METADATA_LAST_SEQ = "last_seq"


class SessionState(BaseModel):
    """Serializable snapshot of a conversation's state."""

    conversation_id: str
    fsm_id: str
    current_state: str
    context_data: dict[str, Any] = Field(default_factory=dict)
    conversation_history: list[dict[str, str]] = Field(default_factory=list)
    stack_depth: int = Field(
        default=1,
        description=(
            "advisory; written by save_session, never read by restore "
            "(stacks are not restorable; only the root frame is saved)."
        ),
    )
    # The conversation's WorkingMemory (the flat context_data does not carry it):
    # {"buffers": <WorkingMemory.to_dict()>, "hidden_buffers": [name, ...]}.
    # "buffers" also embeds a "_hidden_buffers" list, which
    # agents/memory_persistence.py depends on; a restore passes the outer list
    # explicitly. Default None keeps session files without the field loadable.
    working_memory: dict[str, Any] | None = None
    # `Conversation.summary`, the digest of exchanges trimmed out of
    # `conversation_history`. Default None keeps session files without the field
    # loadable.
    conversation_summary: str | None = None
    saved_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionStore(abc.ABC):
    """Abstract interface for conversation session persistence."""

    @abc.abstractmethod
    def save(self, session_id: str, state: SessionState) -> None:
        """Save the state of session ``session_id``."""
        ...

    @abc.abstractmethod
    def load(self, session_id: str) -> SessionState | None:
        """Load a session's state; None when the store has none for the id."""
        ...

    @abc.abstractmethod
    def delete(self, session_id: str) -> bool:
        """Delete a saved session; True if it existed and was deleted."""
        ...

    @abc.abstractmethod
    def list_sessions(self) -> list[str]:
        """List all saved session IDs."""
        ...

    def exists(self, session_id: str) -> bool:
        """Check whether a session exists in the store (by default through ``load()``)."""
        return self.load(session_id) is not None


class FileSessionStore(SessionStore):
    """File-based session store using JSON files.

    Each session is one JSON file in ``directory``, which is created if it does
    not exist. Thread-safe for distinct session IDs (no locking across files). A
    session id holds only letters, digits, hyphens and underscores (``ValueError``).
    """

    def __init__(self, directory: str | Path) -> None:
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"FileSessionStore initialized at {self._dir}")

    def _path(self, session_id: str) -> Path:
        # Validate session_id to prevent path traversal
        if not SESSION_ID_RE.fullmatch(session_id):
            raise ValueError(
                f"Invalid session_id: {session_id!r}. "
                "Only alphanumeric characters, hyphens, and underscores are allowed."
            )
        return self._dir / f"{session_id}.json"

    def save(self, session_id: str, state: SessionState) -> None:
        """Persist a session via an atomic temp-file write + rename.

        The JSON round trip is lossy for context values that are not JSON-native. A
        tuple loads back as a list. A value whose EXACT type is ``datetime``,
        ``date``, ``time``, ``timedelta``, ``Decimal`` or ``UUID`` is written as its
        ``str()``. Anything else (a set, bytes, a custom object) is written as
        ``"<redacted:TypeName>"`` and its ``str()`` is never called. The file holds
        the FULL context: secret-looking KEYS are removed only from LLM prompts. Keep
        the session directory as private as the data it stores.
        """
        path = self._path(session_id)
        data = state.model_dump()
        # A unique temp name per save: two saves of one id race under auto-save.
        atomic_write(path, json.dumps(data, indent=2, default=redacting_json_default))
        logger.debug(f"Session saved: {session_id}")

    def load(self, session_id: str) -> SessionState | None:
        path = self._path(session_id)
        try:
            if not path.exists():
                return None
            raw = read_bytes(path, None, regular_only=True, follow_symlinks=True)
            data = json.loads(raw.decode("utf-8"))
            return SessionState.model_validate(data)
        except (json.JSONDecodeError, ValueError, OSError, RecursionError) as e:
            # Return None for any unreadable or invalid session, never raise. OSError
            # covers a file deleted between exists() and the read and one that is not
            # regular; RecursionError is a JSON too deep for the parser, not a ValueError.
            logger.warning(f"Failed to load session {session_id}: {e}")
            return None

    def delete(self, session_id: str) -> bool:
        path = self._path(session_id)
        # Unlink directly: an exists()-then-unlink() pair races a concurrent
        # delete. A missing file is False; any other OSError is logged, False.
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        except OSError as e:
            logger.warning(f"Failed to delete session {session_id}: {e}")
            return False
        logger.debug(f"Session deleted: {session_id}")
        return True

    def list_sessions(self) -> list[str]:
        # Only ids _path accepts, so every listed id round-trips through load.
        return [
            p.stem
            for p in self._dir.glob("*.json")
            if SESSION_ID_RE.fullmatch(p.stem) and p.is_file()
        ]

    def exists(self, session_id: str) -> bool:
        path = self._path(session_id)
        try:
            return path.exists()
        except OSError as e:
            logger.warning(f"Failed to check session {session_id}: {e}")
            return False


def session_state_from_projection(
    projection: SessionProjection, *, stack_depth: int = 1
) -> SessionState:
    """The ``SessionState`` of a projection; the log-only parts ride ``metadata``.

    *stack_depth* fills the advisory ``SessionState.stack_depth`` (``fork`` passes the depth of
    the stack it folded; the root-only store leaves 1).
    """
    metadata: dict[str, Any] = {}
    if projection.provenance:
        metadata[METADATA_PROVENANCE] = projection.provenance
    if projection.completion_context:
        metadata[METADATA_COMPLETION_CONTEXT] = projection.completion_context
    if projection.unknown_tool_calls:
        metadata[METADATA_UNKNOWN_TOOL_CALLS] = projection.unknown_tool_calls
    if projection.last_seq:
        metadata[METADATA_LAST_SEQ] = projection.last_seq
    return SessionState(
        conversation_id=projection.conversation_id,
        fsm_id=projection.fsm_id,
        current_state=projection.current_state,
        context_data=projection.context_data,
        conversation_history=projection.conversation_history,
        working_memory=projection.working_memory,
        conversation_summary=projection.conversation_summary,
        stack_depth=stack_depth,
        metadata=metadata,
    )


class EventLogSessionStore(SessionStore):
    """A read-only session store over an ``EventLog``: what a conversation looked like when the
    process that wrote its log stopped.

    Resume with the existing verb: ``API(session_store=EventLogSessionStore(log))
    .restore_session(old_id)`` starts a NEW conversation seeded from the log of *old_id*.

    *legacy_dir*, when given, is a ``FileSessionStore`` directory (created if missing)
    consulted for an id the log has no state for, so old and new sessions restore through
    one path.

    - ``load(id)``: the fold of the log of root conversation *id* (the state of its last
      committed turn, or the pre-turn state of an open one, frame 0 only). The ``metadata``
      holds ``pipeline_extracted`` (provenance), ``completion_context`` (the internal
      values the log carried), ``unknown_tool_calls`` (never retried) and ``last_seq``; a
      key is absent when it is empty. ``None`` when neither the log nor the legacy
      directory knows *id*. Raises ``LogCorruptError`` for a corrupt log,
      ``LogPrivacyError`` for a log written at privacy level ``shape`` (it holds no state)
      and ``EventPayloadError`` for an id outside the log's id rule that no legacy
      directory can hold.
    - ``exists`` and ``list_sessions`` read membership only, never a fold.
    - ``save`` is a no-op (the engine writes the log itself). ``delete`` raises
      ``EventLogError``: the log is append-only.
    """

    def __init__(self, log: EventLog, *, legacy_dir: str | Path | None = None) -> None:
        self._log = log
        self._legacy = None if legacy_dir is None else FileSessionStore(legacy_dir)

    def _projection(self, session_id: str) -> SessionProjection | None:
        try:
            check_conversation_id(session_id)
        except EventPayloadError:
            if self._legacy is None:
                raise
        else:
            projection = fold_session(self._log.read(session_id), self._log.get_json)
            if projection is not None:
                return projection
        if self._legacy is None:
            return None
        try:
            return projection_from_legacy_file(self._legacy._path(session_id))
        except FileNotFoundError:
            return None

    def load(self, session_id: str) -> SessionState | None:
        projection = self._projection(session_id)
        return None if projection is None else session_state_from_projection(projection)

    def exists(self, session_id: str) -> bool:
        """Whether the log (or the legacy directory) has a file for *session_id*.

        Membership, never a fold: a corrupt log or a shape-level log (which ``load``
        refuses) exists. An id outside the log's id rule raises as in ``load``.
        """
        try:
            check_conversation_id(session_id)
        except EventPayloadError:
            if self._legacy is None:
                raise
        else:
            if session_id in self._log.conversation_ids():
                return True
        return self._legacy is not None and self._legacy.exists(session_id)

    def save(self, session_id: str, state: SessionState) -> None:
        """No-op: the log is written by the engine, never by a snapshot."""

    def delete(self, session_id: str) -> bool:
        raise EventLogError(
            "EventLogSessionStore cannot delete: the event log is append-only"
        )

    def list_sessions(self) -> list[str]:
        ids = set(self._log.conversation_ids())
        if self._legacy is not None:
            ids.update(self._legacy.list_sessions())
        return sorted(ids)
