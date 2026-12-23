"""Semantic tool retrieval: a ``ToolRegistry`` that picks tools by embedding.

Embeds through core's ``LiteLLMEmbedder`` or a caller-supplied ``embed_fn``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Sequence

from fsm_llm.llm import DEFAULT_EMBEDDING_MODEL, LiteLLMEmbedder, similarity
from fsm_llm.logging import logger
from fsm_llm.tools import ToolDefinition, ToolRegistry

EmbedFn = Callable[[str], list[float]]
"""A custom embedding backend: one text in, its vector out."""


# The default backend is core's LiteLLMEmbedder and a custom one is a callable ``embed_fn``: no provider SDK import, no Embedder ABC and no per-class embedding code here.
def embedding_backend(
    embedding_model: str, embed_fn: EmbedFn | None
) -> similarity.EmbedTextsFn:
    """The batch embedding function of a semantic store or registry.

    Returns ``texts -> vectors``, in order. Raises ``ValueError`` when *embed_fn* is
    ``None`` and *embedding_model* is empty. The returned function raises whatever the
    backend raises: callers own the degrade path.
    """
    if embed_fn is None:
        return LiteLLMEmbedder(embedding_model).embed
    custom = embed_fn

    def embed_each(texts: Sequence[str]) -> list[list[float]]:
        return [list(custom(text)) for text in texts]

    return embed_each


def _tool_text(tool: ToolDefinition) -> str:
    """The text embedded for a tool."""
    return f"{tool.name}: {tool.description}"


class SemanticToolRegistry(ToolRegistry):
    """A ``ToolRegistry`` with embedding-based semantic retrieval.

    Embeds tool descriptions at registration and retrieves the most relevant tools for a
    query by cosine similarity, through a ``LiteLLMEmbedder`` of ``embedding_model`` or
    through ``embed_fn``. Falls back to the full tool list for fewer than
    ``FALLBACK_THRESHOLD`` tools or when embedding fails.

    Example::

        registry = SemanticToolRegistry(embedding_model="ollama/embeddinggemma-2:740m")
        registry.register_function(search_web, name="search", description="Search")
        tools = registry.retrieve("what is 2+2?", top_k=3)
    """

    # Threshold below which we return all tools instead of embedding
    FALLBACK_THRESHOLD = 10

    def __init__(
        self,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        top_k: int = 5,
        auto_embed: bool = True,
        *,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        super().__init__()
        self._embedding_model = embedding_model
        self._embed_fn = embed_fn
        self._embed_texts = embedding_backend(embedding_model, embed_fn)
        self._default_top_k = top_k
        self._auto_embed = auto_embed
        # `_embeddings` has its OWN non-reentrant lock guarding iteration and mutation, released before `_get_embedding` (a network call): never make either lock an `RLock`.
        self._embeddings_lock = threading.Lock()
        self._embeddings: dict[str, list[float]] = {}

    def _empty_like(self) -> SemanticToolRegistry:
        """The ``subset`` hook: the same settings and the SAME embedding backend."""
        clone = type(self)(
            self._embedding_model,
            self._default_top_k,
            False,
            embed_fn=self._embed_fn,
        )
        clone._embed_texts = self._embed_texts
        return clone

    def subset(self, names: Iterable[str]) -> SemanticToolRegistry:
        """A semantic registry over the named tools only, with their vectors copied."""
        narrowed = super().subset(names)
        assert isinstance(narrowed, SemanticToolRegistry)
        with self._embeddings_lock:
            kept = {
                name: vector
                for name, vector in self._embeddings.items()
                if name in narrowed
            }
        with narrowed._embeddings_lock:
            narrowed._embeddings.update(kept)
        narrowed._auto_embed = self._auto_embed
        return narrowed

    def register(
        self, tool: ToolDefinition, *, replace: bool = False
    ) -> SemanticToolRegistry:
        """Register a tool and, with ``auto_embed``, compute its embedding.

        A refused duplicate (``replace=False``) raises before anything is embedded.
        """
        super().register(tool, replace=replace)
        if self._auto_embed:
            self._embed_tool(tool)
        return self

    def _embed_tool(self, tool: ToolDefinition) -> None:
        """Compute and cache the embedding of a tool's description."""
        text = _tool_text(tool)
        try:
            # `_get_embedding` is a network call: it runs OUTSIDE the lock; only
            # the dict write below is guarded.
            embedding = self._get_embedding(text)
        except Exception as e:
            logger.warning(f"Failed to embed tool '{tool.name}': {e}")
            return
        with self._embeddings_lock:
            self._embeddings[tool.name] = embedding

    def _get_embedding(self, text: str) -> list[float]:
        """The embedding vector of one text (one backend request)."""
        return self._embed_texts([text])[0]

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[ToolDefinition]:
        """Return the *top_k* most relevant tools for *query*, most relevant first.

        Falls back to the full tool list (see the class). ``ValueError`` for *top_k*
        below 1.
        """
        k = self._default_top_k if top_k is None else top_k
        if k < 1:
            raise ValueError(f"top_k must be at least 1, got {k}")
        all_tools = self.list_tools()

        if len(all_tools) < self.FALLBACK_THRESHOLD:
            return all_tools

        with self._embeddings_lock:
            has_embeddings = bool(self._embeddings)
        if not has_embeddings:
            logger.debug("No tool embeddings available, returning all tools")
            return all_tools

        try:
            query_embedding = self._get_embedding(query)
        except Exception as e:
            logger.warning(f"Query embedding failed, returning all tools: {e}")
            return all_tools

        # Lazily embed any registered tool whose embedding is missing (a transient
        # failure at register time). Without this such a tool is unreachable: it is
        # never scored below, and the all-tools fallback only fires when
        # _embeddings is COMPLETELY empty.
        with self._embeddings_lock:
            unembedded = [t for t in all_tools if t.name not in self._embeddings]
        for tool in unembedded:
            # Re-acquires the lock internally; must NOT be called while holding it.
            self._embed_tool(tool)

        # Snapshot under the lock, score outside it: `cosine_similarity` is pure
        # CPU work over vectors that are never mutated in place, so it does not
        # need the lock, and holding it here would block every concurrent
        # `register()` for the duration of the scan.
        with self._embeddings_lock:
            embedding_snapshot = list(self._embeddings.items())

        scores: list[tuple[str, float]] = []
        for tool_name, tool_embedding in embedding_snapshot:
            score = similarity.cosine_similarity(query_embedding, tool_embedding)
            scores.append((tool_name, score))

        scores.sort(key=lambda x: x[1], reverse=True)

        result = []
        for tool_name, _score in scores[:k]:
            try:
                result.append(self.get(tool_name))
            except Exception as e:
                logger.debug(f"Tool '{tool_name}' missing during retrieve: {e}")

        logger.debug(
            f"Semantic retrieval: query='{query[:50]}...', "
            f"top-{k} tools: {[t.name for t in result]}"
        )
        return result

    def rebuild_embeddings(self) -> int:
        """Rebuild all tool embeddings in one batch request; return the number embedded.

        Returns 0 when there are no tools or the batch fails (logged at WARNING).
        """
        with self._embeddings_lock:
            self._embeddings.clear()
        tools = self.list_tools()
        if not tools:
            return 0  # nothing to embed: no backend call (some reject an empty batch)
        try:
            # Network call: runs OUTSIDE the lock, like `_embed_tool`.
            vectors = self._embed_texts([_tool_text(tool) for tool in tools])
        except Exception as e:  # provider down / bad reply: degrade, logged
            logger.warning(f"Failed to embed {len(tools)} tools: {e}")
            return 0
        with self._embeddings_lock:
            for tool, vector in zip(tools, vectors, strict=True):
                self._embeddings[tool.name] = vector
        logger.info(f"Rebuilt embeddings for {len(tools)}/{len(self)} tools")
        return len(tools)

    def to_prompt_description(
        self, query: str | None = None, top_k: int | None = None
    ) -> str:
        """The prompt description; with *query*, of the *top_k* relevant tools only."""
        if query is not None:
            tools = self.retrieve(query, top_k=top_k)
            if not tools:
                return "No tools available."
            lines = ["Available tools:"]
            for tool in tools:
                lines.append(f"- {tool.name}: {tool.description}")
            return "\n".join(lines)
        return super().to_prompt_description()

    @property
    def embedding_model(self) -> str:
        """The configured embedding model."""
        return self._embedding_model

    @property
    def embedded_tool_count(self) -> int:
        """The number of tools with cached embeddings."""
        with self._embeddings_lock:
            return len(self._embeddings)
