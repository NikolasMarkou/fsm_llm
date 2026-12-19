"""Tests for SemanticMemoryStore + create_semantic_memory_tools.

Embeddings are injected via embed_fn so tests are deterministic and need no LLM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents import (
    SemanticMemoryStore,
    create_semantic_memory_tools,
)
from fsm_llm.tools import ToolCall, ToolRegistry


def _fake_embed(text: str) -> list[float]:
    """Toy embedding: counts of a few keywords → a 3-dim vector."""
    t = text.lower()
    return [
        float(t.count("python") + t.count("code")),
        float(t.count("cat") + t.count("dog") + t.count("pet")),
        float(t.count("paris") + t.count("france") + t.count("travel")),
    ]


def _store():
    return SemanticMemoryStore(embed_fn=_fake_embed)


class TestSemanticMemoryStore:
    def test_empty_text_rejected(self):
        with pytest.raises(ValueError):
            _store().add("   ")

    def test_search_empty_store(self):
        assert _store().search("anything") == []

    def test_substring_fallback_when_embedding_unavailable(self):
        # embed_fn returns None -> no embeddings -> substring fallback
        s = SemanticMemoryStore(
            embed_fn=lambda t: (_ for _ in ()).throw(RuntimeError())
        )
        s.add("The capital of France is Paris")
        s.add("Unrelated fact about dogs")
        results = s.search("france")
        assert any("France" in r[0] for r in results)


class TestSemanticMemoryTools:
    def test_recall_empty(self):
        store = _store()
        registry = ToolRegistry()
        for t in create_semantic_memory_tools(store):
            registry.register(t)
        recall = registry.execute(
            ToolCall(tool_name="recall", parameters={"query": "anything"})
        )
        assert "No memories" in recall.result


class _EmbeddingProvider:
    """A fake provider for both embedding bindings (core's and litellm's).

    Answers one ``_fake_embed`` vector per input text in a real
    ``EmbeddingResponse``, or raises when ``fail``. ``requests`` holds the
    keyword arguments of every request.
    """

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.requests: list[dict[str, Any]] = []

    def __call__(self, **params: Any) -> Any:
        from litellm.types.utils import EmbeddingResponse

        self.requests.append(params)
        if self.fail:
            raise ConnectionError("embedding provider down")
        return EmbeddingResponse(
            model=params["model"],
            data=[
                {"object": "embedding", "index": i, "embedding": _fake_embed(t)}
                for i, t in enumerate(params["input"])
            ],
        )


@pytest.fixture
def provider(monkeypatch) -> _EmbeddingProvider:
    """Route core's embedding binding and litellm's module function to a fake."""
    import litellm

    import fsm_llm.llm.providers.embedder

    fake = _EmbeddingProvider()
    monkeypatch.setattr(fsm_llm.llm.providers.embedder, "embedding", fake)
    monkeypatch.setattr(litellm, "embedding", fake)
    return fake


class TestLegacyFileWithoutModel:
    """Plan 0068b055 step 0 (D-015): a file written before ``embedding_model``
    was stored loads with the current default embedder; a stored name wins."""


def _saved_store(path: str, model: str) -> None:
    """A persisted store whose file records ``model`` (stub embedder, 3-wide)."""
    store = SemanticMemoryStore(
        embedding_model=model, persist_path=path, embed_fn=_fake_embed
    )
    store.add("My cat sleeps all day")
    store.add("Paris is my favourite travel spot")


class TestConstructorAdoptsRecordedModel:
    """Plan 0068b055 D-018 (pass-2 concern 3): ``embedding_model`` defaults to
    ``None``; a persisted store reopened through its constructor keeps the model
    its file recorded, like ``load`` and ``from_dict``. An explicit model wins."""

    def test_default_is_none(self):
        import inspect

        default = inspect.signature(SemanticMemoryStore).parameters["embedding_model"]
        assert default.default is None

    def test_invalid_file_still_raises_and_is_left_untouched(self, tmp_path):
        target = tmp_path / "mem.json"
        target.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ValueError, match=r"mem\.json"):
            SemanticMemoryStore(persist_path=str(target), embed_fn=_fake_embed)
        assert target.read_text(encoding="utf-8") == "[1, 2, 3]"


class TestDefaultEmbedder:
    """Plan 944e2692 step 8 (D-005): with no ``embed_fn`` the store embeds
    through core's ``LiteLLMEmbedder`` (its meter counts every request)."""


class TestSemanticStoreLoaders:
    """F-AI-13: ``load`` and the constructor disagreed on a blank file."""

    def test_blank_file_loads_as_an_empty_store(self, tmp_path: Path):
        path = tmp_path / "mem.json"
        path.write_text("  \n", encoding="utf-8")
        embed = lambda text: [1.0]  # noqa: E731
        assert len(SemanticMemoryStore(persist_path=str(path), embed_fn=embed)) == 0
        assert len(SemanticMemoryStore.load(str(path), embed_fn=embed)) == 0

    def test_invalid_payload_names_the_file(self, tmp_path: Path):
        path = tmp_path / "mem.json"
        path.write_text('{"entries": [1]}', encoding="utf-8")
        with pytest.raises(ValueError, match=r"mem\.json"):
            SemanticMemoryStore.load(str(path), embed_fn=lambda text: [1.0])
