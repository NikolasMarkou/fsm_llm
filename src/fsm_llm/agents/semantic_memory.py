"""
Long-term semantic memory for agents.

``SemanticMemoryStore`` is an embedding-backed fact store: text entries are
embedded once (through core's ``LiteLLMEmbedder``, the same backend
``SemanticToolRegistry`` uses — no new dependencies) and recalled by cosine similarity rather than
substring match. Unlike :class:`fsm_llm.memory.WorkingMemory` (ephemeral,
substring search), it is JSON-persistable so memories survive process restarts
— the missing piece for "Claude-like" cross-session recall.

It is fully additive: nothing in the framework imports it by default. Wire it
into any agent via :func:`create_semantic_memory_tools`, which returns
``remember`` / ``recall`` tools backed by the store.

Example::

    from fsm_llm.agents import ReactAgent, AgentConfig, ToolRegistry
    from fsm_llm.agents.semantic_memory import (
        SemanticMemoryStore, create_semantic_memory_tools,
    )

    store = SemanticMemoryStore(persist_path="~/.agent_memory.json")
    registry = ToolRegistry()
    for t in create_semantic_memory_tools(store):
        registry.register(t)
    agent = ReactAgent(tools=registry, config=AgentConfig(model=model))
    agent.run("Remember that my favorite language is Python.")
    # ... later process ...
    store2 = SemanticMemoryStore.load("~/.agent_memory.json")
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from typing import Annotated, Any

from fsm_llm.llm import DEFAULT_EMBEDDING_MODEL, similarity
from fsm_llm.logging import logger
from fsm_llm.tools import READ_ONLY_ANNOTATIONS, ToolDefinition, require_int_limit, tool

from .semantic_tools import EmbedFn, embedding_backend


class MemoryEntry:
    """A single stored memory: text + optional metadata + cached embedding."""

    __slots__ = ("embedding", "id", "metadata", "text")

    def __init__(
        self,
        id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
        embedding: list[float] | None = None,
    ) -> None:
        self.id = id
        self.text = text
        self.metadata = metadata or {}
        self.embedding = embedding

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "metadata": self.metadata,
            "embedding": self.embedding,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MemoryEntry:
        return cls(
            id=d["id"],
            text=d["text"],
            metadata=d.get("metadata") or {},
            embedding=d.get("embedding"),
        )


def _read_payload(path: str) -> Any | None:
    """The parsed JSON of a store file, or ``None`` for a blank one.

    Raises ``ValueError`` naming *path* for a file that is not valid JSON.
    """
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    if not raw.strip():
        return None
    # DECISION plan-2026-09-29T103145-06a5ec0a/D-026
    # Do NOT degrade a corrupt file to "log a WARNING and start empty": the
    # first add() auto-persists and would overwrite the unreadable file,
    # silently losing every stored memory. Raise and leave the file alone.
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Cannot load semantic memory file {path!r}: {e}. Refusing to "
            "start empty and overwrite it; repair or move the file."
        ) from e


def _recorded_model(data: Any) -> str | None:
    """The embedding model a store payload records, or ``None``.

    ``None`` for a payload that is not a dict, has no ``embedding_model`` key or
    holds a blank or non-string value. Never raises. The one rule shared by the
    constructor, :meth:`SemanticMemoryStore.load` and
    :meth:`SemanticMemoryStore.from_dict`.
    """
    model = data.get("embedding_model") if isinstance(data, dict) else None
    return model if isinstance(model, str) and model else None


class SemanticMemoryStore:
    """Embedding-backed, persistable long-term memory.

    Args:
        embedding_model: Embedding model id of the default
            :class:`fsm_llm.llm.LiteLLMEmbedder`. Any LiteLLM embedding
            provider works (OpenAI, Ollama, Cohere, ...). Default ``None``:
            the model recorded in an existing ``persist_path`` file (as
            :meth:`load` and :meth:`from_dict` do), else
            ``DEFAULT_EMBEDDING_MODEL`` (a file with no recorded model, a
            blank or a missing one). An explicit value always wins; when it
            differs from the recorded one the cached vectors may not match and
            a WARNING says so.
        persist_path: If set, :meth:`add` / :meth:`forget` auto-save to this
            JSON file. Also used as the default path for :meth:`save`. When the
            file already exists it is loaded here (entries, cached embeddings
            and id counter; no embedding call), so a new process continues the
            previous session. A missing or blank file starts empty. A file
            that is not a store written by :meth:`save` raises ``ValueError``
            naming the path, and is left untouched.
        embed_fn: Optional override ``(text) -> list[float]`` used instead of
            the default embedder. Primarily for tests and custom embedding
            backends.
        max_entries: Optional cap on stored entries. When set, :meth:`add`
            evicts the oldest entries (FIFO by insertion order) after appending
            until ``len <= max_entries``. Default ``None`` → unbounded, or
            the cap stored in an existing ``persist_path`` file. An explicit
            value wins over the stored one.
    """

    def __init__(
        self,
        embedding_model: str | None = None,
        persist_path: str | None = None,
        embed_fn: EmbedFn | None = None,
        max_entries: int | None = None,
    ) -> None:
        self._persist_path = os.path.expanduser(persist_path) if persist_path else None
        # DECISION plan-2026-11-06T093029-0068b055/D-018: the persisted file is
        # read BEFORE the embedding backend is built, so an omitted
        # ``embedding_model`` can adopt the model the file recorded (its vectors
        # only compare against that model's queries). Do NOT default the
        # parameter to ``DEFAULT_EMBEDDING_MODEL`` again: a store saved under
        # model A then searched under the new default scores 0.0 everywhere,
        # with only a WARNING that library logging hides. Read the file once;
        # ``_apply_data`` takes the same payload.
        data = None
        if self._persist_path and os.path.exists(self._persist_path):
            data = _read_payload(self._persist_path)
        if embedding_model is None:
            embedding_model = _recorded_model(data) or DEFAULT_EMBEDDING_MODEL
        self._embedding_model = embedding_model
        self._embed_texts = embedding_backend(embedding_model, embed_fn)
        if max_entries is not None:
            max_entries = require_int_limit(
                "max_entries", max_entries, minimum=0, error=ValueError
            )
        self._max_entries = max_entries
        self._entries: list[MemoryEntry] = []
        self._counter = 0
        # Single non-reentrant lock guarding the _counter/_entries mutation +
        # persistence in add/forget/clear/save. It deliberately spans the
        # blocking embedding call inside add() (coarse but safe; documented
        # latency trade-off per plan A6). Non-reentrant, so methods holding it
        # MUST NOT re-acquire it — persistence runs via _save_locked() (the
        # lock-free write body) while the lock is already held.
        self._lock = threading.Lock()
        if data is not None:
            self._apply_data(data, repr(self._persist_path))

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------
    def _embed(self, text: str) -> list[float] | None:
        try:
            return self._embed_texts([text])[0]
        except Exception as e:  # provider down / unsupported → graceful degrade
            logger.warning(f"Memory embedding failed (will store unembedded): {e}")
            return None

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------
    def add(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        entry_id: str | None = None,
    ) -> str:
        """Embed and store a memory entry. Returns its id."""
        if not text or not text.strip():
            raise ValueError("memory text must be non-empty")
        with self._lock:
            self._counter += 1
            eid = entry_id or f"mem-{self._counter}"
            entry = MemoryEntry(
                id=eid,
                text=text.strip(),
                metadata=metadata,
                embedding=self._embed(text),
            )
            self._entries.append(entry)
            # DECISION plan_2026-05-31_f08da86d/D-003 [STALE]: max_entries is a deliberate
            # single-use config knob (charged to the Complexity Budget), NOT a new
            # eviction-policy abstraction. Do NOT generalize this into a pluggable
            # LRU/TTL strategy — default None keeps growth unbounded (prior behavior
            # byte-identical); only FIFO-by-insertion eviction is in scope.
            if self._max_entries is not None:
                while len(self._entries) > self._max_entries:
                    self._entries.pop(0)
            self._maybe_persist_locked()
        return eid

    def search(
        self,
        query: str,
        k: int = 5,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        """Return up to ``k`` most relevant memories as (text, score, metadata).

        ``k < 1`` returns ``[]`` and embeds nothing. Uses cosine similarity over embedded entries. Entries stored without an
        embedding (the provider failed at :meth:`add`) are matched by
        case-insensitive substring instead (score 1.0) and merged into the same
        ranking. When the query itself cannot be embedded every entry uses the
        substring match (so recall still works offline / when the provider is
        down).
        """
        # ``k < 1`` is no result (a slice ``[:-1]`` would give all but the last)
        entries = list(self._entries)
        if k < 1 or not entries:
            return []

        query_emb = self._embed(query)
        if query_emb is None:
            scored = self._substring_search(query, entries)
        else:
            scored = [
                (e, similarity.cosine_similarity(query_emb, e.embedding))
                for e in entries
                if e.embedding is not None
            ]
            scored += self._substring_search(
                query, [e for e in entries if e.embedding is None]
            )
            scored.sort(key=lambda x: x[1], reverse=True)
        return [(e.text, score, e.metadata) for e, score in scored[:k]]

    @staticmethod
    def _substring_search(
        query: str, entries: list[MemoryEntry]
    ) -> list[tuple[MemoryEntry, float]]:
        q = query.lower().strip()
        return [(e, 1.0) for e in entries if q in e.text.lower()]

    def forget(self, entry_id: str) -> bool:
        """Remove an entry by id. Returns True if removed."""
        with self._lock:
            before = len(self._entries)
            self._entries = [e for e in self._entries if e.id != entry_id]
            removed = len(self._entries) < before
            if removed:
                self._maybe_persist_locked()
        return removed

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._maybe_persist_locked()

    def all_entries(self) -> list[MemoryEntry]:
        return list(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "embedding_model": self._embedding_model,
            "counter": self._counter,
            "max_entries": self._max_entries,
            "entries": [e.to_dict() for e in self._entries],
        }

    def _apply_data(self, data: Any, source: str) -> None:
        """Restore entries, id counter and an unset ``max_entries`` from a
        :meth:`to_dict` payload; warn when its embedding model differs from
        this store's. Raises ``ValueError`` naming ``source`` when ``data`` is
        not such a payload. Makes no embedding call."""
        try:
            if not isinstance(data, dict):
                raise TypeError(f"expected a JSON object, got {type(data).__name__}")
            entries = [MemoryEntry.from_dict(d) for d in data.get("entries", [])]
            counter = int(data.get("counter", 0))
            stored_cap = data.get("max_entries")
            cap = None if stored_cap is None else int(stored_cap)
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(
                f"{source} is not a valid SemanticMemoryStore payload: {e}"
            ) from e
        self._entries = entries
        self._counter = counter
        if self._max_entries is None:
            self._max_entries = cap
        # Embedding-mismatch guard: stored vectors were produced by the saved
        # model; comparing them against a different active model's query vectors
        # mixes incompatible vector spaces. Warn (no behavior change on match).
        stored_model = data.get("embedding_model")
        if stored_model and stored_model != self._embedding_model:
            logger.warning(
                "SemanticMemoryStore embedding model mismatch: stored "
                f"'{stored_model}' != active '{self._embedding_model}'; "
                "cached vectors may be incompatible with new query embeddings."
            )

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        persist_path: str | None = None,
        embed_fn: EmbedFn | None = None,
        embedding_model: str | None = None,
    ) -> SemanticMemoryStore:
        """Restore a store from a dict.

        ``embedding_model``: optional ACTIVE model to use for future query
        embeddings. When provided and it differs from the stored model, a
        warning is emitted (the cached vectors came from the stored model and
        are incompatible with a different model's query vectors). When omitted,
        the stored model is reused (prior behavior, no warning).
        ``max_entries`` is restored when present (files written before it was
        stored load unbounded). ``persist_path`` is only the future save
        target: the payload is ``data``, the file is not read.
        """
        active_model = (
            embedding_model
            if embedding_model is not None
            else (_recorded_model(data) or DEFAULT_EMBEDDING_MODEL)
        )
        store = cls(embedding_model=active_model, embed_fn=embed_fn)
        store._persist_path = os.path.expanduser(persist_path) if persist_path else None
        store._apply_data(data, "from_dict data")
        return store

    def save(self, path: str | None = None) -> None:
        """Persist to JSON. Uses ``persist_path`` when ``path`` is omitted."""
        with self._lock:
            self._save_locked(path)

    def _save_locked(self, path: str | None = None) -> None:
        """Lock-free write body. Callers MUST already hold ``self._lock``
        (non-reentrant): used by :meth:`save` and the locked CRUD paths via
        :meth:`_maybe_persist_locked`."""
        target = os.path.expanduser(path) if path else self._persist_path
        if not target:
            raise ValueError("no path provided and persist_path is unset")
        # DECISION plan-2026-07-20T040150-876e7164/D-004 [STALE]
        # Do NOT revert this to a fixed `f"{target}.tmp"` name. `self._lock` is
        # PER-INSTANCE, so two stores sharing one persist_path (two processes,
        # or two stores loaded from one file) have zero mutual exclusion: both
        # open the same temp path and the first os.replace consumes it out from
        # under the second. Measured at 1190/1200 (99.2%) FileNotFoundError in
        # the finding's probe, 196/400 (49%) in the pinned test below.
        # `fsm_llm.engine.session.FileSessionStore.save` is the REFERENCE
        # implementation (D-011); `memory_persistence.save_working_memory` is
        # the second transplant (D-008). Do NOT "DRY this up" into a shared
        # cross-package helper without a maintainer decision -- D-001 declined
        # that explicitly; it is a public-surface call, not a refactor.
        # The `finally`-with-exists-check (NOT `except OSError`) is what cleans
        # up on ANY failure, including a TypeError out of json.dump.
        # `parent or "."`: the temp file MUST land on the target's own
        # filesystem or os.replace raises EXDEV. A bare filename means the cwd.
        # A missing parent is created (mkstemp would raise, and auto-persist
        # would only log it). fsync before os.replace: without it a crash can
        # leave the renamed target empty or truncated.
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=parent or ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)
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

    @classmethod
    def load(
        cls,
        path: str,
        embed_fn: EmbedFn | None = None,
    ) -> SemanticMemoryStore:
        """Load a store from a JSON file (re-uses cached embeddings).

        Same rules as ``SemanticMemoryStore(persist_path=...)`` on an existing
        file (a blank file is an empty store, a corrupt or invalid one raises
        ``ValueError`` naming the path), except that the stored embedding model
        is adopted. A missing file raises ``FileNotFoundError``.
        """
        expanded = os.path.expanduser(path)
        data = _read_payload(expanded)
        store = cls(
            embedding_model=_recorded_model(data) or DEFAULT_EMBEDDING_MODEL,
            embed_fn=embed_fn,
        )
        store._persist_path = expanded
        if data is not None:
            store._apply_data(data, repr(expanded))
        return store

    def _maybe_persist_locked(self) -> None:
        """Auto-persist from a locked CRUD path. Caller holds ``self._lock``;
        uses :meth:`_save_locked` so the non-reentrant lock is not re-acquired."""
        if self._persist_path:
            try:
                self._save_locked()
            except Exception as e:
                logger.warning(f"Memory auto-persist failed: {e}")


def create_semantic_memory_tools(
    store: SemanticMemoryStore,
    top_k: int = 5,
) -> list[ToolDefinition]:
    """Create ``remember`` / ``recall`` tools bound to a SemanticMemoryStore.

    Drop-in analogue of :func:`fsm_llm.agents.memory_tools.create_memory_tools`,
    but backed by embedding-based recall and optional cross-session persistence.

    Returns:
        Two ``ToolDefinition`` objects: ``remember``, ``recall``.
    """

    @tool
    def remember(
        content: Annotated[str, "The fact or information to store in long-term memory"],
    ) -> str:
        """Store a fact in long-term semantic memory for later recall."""
        eid = store.add(content)
        return f"Remembered (id={eid})."

    @tool(annotations=READ_ONLY_ANNOTATIONS)
    def recall(
        query: Annotated[str, "What to search long-term memory for"],
    ) -> str:
        """Recall relevant facts from long-term semantic memory by meaning."""
        results = store.search(query, k=top_k)
        if not results:
            return f"No memories found relevant to '{query}'."
        lines = [f"Found {len(results)} relevant memories:"]
        for text, score, _meta in results:
            lines.append(f"  ({score:.2f}) {text}")
        return "\n".join(lines)

    return [fn._tool_definition for fn in (remember, recall)]
