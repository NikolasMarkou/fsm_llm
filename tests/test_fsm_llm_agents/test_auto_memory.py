"""Tests for auto-memory: recall-before / remember-after at the run() boundary."""

from __future__ import annotations

from fsm_llm.agents import (
    SemanticMemoryStore,
    augment_task_with_memories,
    remember_interaction,
)


def _fake_embed(text: str) -> list[float]:
    t = text.lower()
    return [
        float(t.count("python") + t.count("language") + t.count("code")),
        float(t.count("cat") + t.count("pet")),
    ]


def _store():
    return SemanticMemoryStore(embed_fn=_fake_embed)


class TestHelpers:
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

    def test_remember_skips_empty_answer(self):
        s = _store()
        remember_interaction(s, "Q?", "   ")
        assert len(s) == 0
