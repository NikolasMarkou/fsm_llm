"""Long-term semantic memory for agents.

``SemanticMemoryStore`` embeds entries once through core's ``LiteLLMEmbedder`` and
recalls them by cosine similarity. It can be saved as JSON, so memories survive a
restart. ``create_semantic_memory_tools`` gives an agent ``remember`` and ``recall``
tools over a store.
"""

from __future__ import annotations

import errno
import json
import os
import threading
from typing import Annotated, Any

from fsm_llm.context.filtering import redacting_json_default
from fsm_llm.fileio import atomic_write, read_bytes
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

    Raises ``ValueError`` naming *path* for a file that is not valid JSON or not a
    regular file (a FIFO, which a plain ``open`` would wait on).
    """
    try:
        raw = read_bytes(path, None, regular_only=True, follow_symlinks=True).decode(
            "utf-8"
        )
    except OSError as e:
        if e.errno != errno.EINVAL:
            raise
        raise ValueError(
            f"Cannot load semantic memory file {path!r}: not a regular file. "
            "Refusing to start empty and overwrite it; move the file."
        ) from e
    if not raw.strip():
        return None
    # A corrupt file raises and is left alone: never start empty with a WARNING (the first add() auto-persists and would overwrite every stored memory).
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Cannot load semantic memory file {path!r}: {e}. Refusing to "
            "start empty and overwrite it; repair or move the file."
        ) from e


def _recorded_model(data: Any) -> str | None:
    """The embedding model a store payload records, or ``None``.

    ``None`` for a payload that is not a dict or holds no non-blank string there. The
    one rule shared by the constructor, ``load`` and ``from_dict``.
    """
    model = data.get("embedding_model") if isinstance(data, dict) else None
    return model if isinstance(model, str) and model else None


class SemanticMemoryStore:
    """Embedding-backed, persistable long-term memory.

    Args:
        embedding_model: Model of the default embedder. ``None`` takes the model
            recorded in an existing ``persist_path`` file, else
            ``DEFAULT_EMBEDDING_MODEL``.
        persist_path: If set, ``add`` and ``forget`` save to this JSON file. An existing
            file is loaded here; one that is no store raises ``ValueError`` and is left
            untouched.
        embed_fn: Optional ``(text) -> list[float]`` used instead of the embedder.
        max_entries: Optional cap; ``add`` evicts the oldest entries down to it.
    """

    def __init__(
        self,
        embedding_model: str | None = None,
        persist_path: str | None = None,
        embed_fn: EmbedFn | None = None,
        max_entries: int | None = None,
    ) -> None:
        self._persist_path = os.path.expanduser(persist_path) if persist_path else None
        # The persisted file is read BEFORE the embedding backend is built, so an omitted ``embedding_model`` adopts the recorded one: never default it to ``DEFAULT_EMBEDDING_MODEL`` again.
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
        # One non-reentrant lock guards the _counter/_entries mutation and the
        # persistence in add/forget/clear/save. It deliberately spans the blocking
        # embedding call inside add(). Methods holding it MUST NOT re-acquire it:
        # persistence runs via _save_locked() while the lock is already held.
        self._lock = threading.Lock()
        if data is not None:
            self._apply_data(data, repr(self._persist_path))

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------
    def _embed(self, text: str) -> list[float] | None:
        try:
            return self._embed_texts([text])[0]
        except Exception as e:  # provider down or unsupported: store unembedded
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
            # max_entries is one FIFO-by-insertion knob (default None, unbounded): never generalize it into a pluggable LRU/TTL eviction strategy.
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
        """Return up to ``k`` most relevant memories as ``(text, score, metadata)``.

        Entries stored without an embedding, and every entry when the query cannot be
        embedded, are matched by case-insensitive substring instead (score 1.0).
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
        """Restore entries, id counter and an unset ``max_entries`` from a payload.

        ``ValueError`` naming *source* when *data* is no ``to_dict`` payload.
        """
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
        # Stored vectors came from the saved model: comparing them with another
        # model's query vectors mixes incompatible vector spaces, so warn.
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
        """Restore a store from a ``to_dict`` payload.

        *embedding_model* defaults to the stored model; a different one logs a warning,
        because the cached vectors came from the stored model. *persist_path* is only
        the future save target.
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
        """The write body of ``save``. The caller MUST already hold ``self._lock``."""
        target = os.path.expanduser(path) if path else self._persist_path
        if not target:
            raise ValueError("no path provided and persist_path is unset")
        # Save through `fileio.atomic_write`, never a fixed `f"{target}.tmp"` name (two stores sharing one path collide on it); a missing parent is created here.
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        atomic_write(
            target,
            lambda fh: json.dump(
                self.to_dict(),
                fh,
                ensure_ascii=False,
                indent=2,
                default=redacting_json_default,
            ),
        )

    @classmethod
    def load(
        cls,
        path: str,
        embed_fn: EmbedFn | None = None,
    ) -> SemanticMemoryStore:
        """Load a store from a JSON file, re-using its cached embeddings.

        A missing file raises ``FileNotFoundError``.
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
        """Auto-persist from a locked CRUD path. The caller holds ``self._lock``."""
        if self._persist_path:
            try:
                self._save_locked()
            except Exception as e:
                logger.warning(f"Memory auto-persist failed: {e}")


def create_semantic_memory_tools(
    store: SemanticMemoryStore,
    top_k: int = 5,
) -> list[ToolDefinition]:
    """Create ``remember`` and ``recall`` tools bound to *store*.

    ``recall`` returns up to *top_k* memories. The embedding-backed analogue of
    ``create_memory_tools``.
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
