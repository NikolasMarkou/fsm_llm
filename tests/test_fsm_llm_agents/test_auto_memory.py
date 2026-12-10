"""Tests for auto-memory: recall-before / remember-after at the run() boundary."""

from __future__ import annotations

from fsm_llm.agents import (
    Agent,
    SemanticMemoryStore,
    ToolRegistry,
    augment_task_with_memories,
    remember_interaction,
    tool,
)


def _fake_embed(text: str) -> list[float]:
    t = text.lower()
    return [
        float(t.count("python") + t.count("language") + t.count("code")),
        float(t.count("cat") + t.count("pet")),
    ]


def _store():
    return SemanticMemoryStore(embed_fn=_fake_embed)


@tool
def noop(query: str) -> str:
    """No-op."""
    return query


def _registry():
    reg = ToolRegistry()
    reg.register(noop._tool_definition)
    return reg


class TestHelpers:
    def test_augment_injects_relevant_memory(self):
        s = _store()
        s.add("My favorite language is Python")
        s.add("I have a pet cat")
        out = augment_task_with_memories("what programming language do I like?", s)
        assert "Python" in out
        assert out.endswith("what programming language do I like?")

    def test_augment_noop_when_empty(self):
        s = _store()
        task = "anything"
        assert augment_task_with_memories(task, s) == task

    def test_augment_survives_search_failure(self):
        class Broken:
            def add(self, *a, **k):
                pass

            def search(self, *a, **k):
                raise RuntimeError("down")

        task = "hello"
        assert augment_task_with_memories(task, Broken()) == task

    def test_remember_interaction_stores(self):
        s = _store()
        remember_interaction(s, "Q?", "the answer")
        assert len(s) == 1

    def test_remember_skips_empty_answer(self):
        s = _store()
        remember_interaction(s, "Q?", "   ")
        assert len(s) == 0


class TestAutoMemoryReactAgent:
    def test_defaults_to_semantic_store(self):
        agent = Agent("auto_memory", _registry(), model="mock/model")
        assert isinstance(agent._callables["memory"], SemanticMemoryStore)
