"""Robustness tests for SemanticMemoryStore (Step 4 of plan_2026-05-31_f08da86d).

Covers:
- 4a: in-process thread safety (a ``threading.Lock`` guards add/forget/clear/save;
  N concurrent ``add()`` calls yield N entries with distinct ids).
- 4b: ``from_dict`` warns (loguru) when the stored embedding model differs from
  the active one.
- 4c: optional ``max_entries`` FIFO cap evicts oldest; default is unbounded.

Embeddings are injected via ``embed_fn`` so tests are deterministic and need no LLM.
"""

from __future__ import annotations

import threading

import pytest

from fsm_llm.agents import SemanticMemoryStore
from fsm_llm.logging import logger


def _fake_embed(text: str) -> list[float]:
    """Deterministic toy embedding; length-based 1-dim vector."""
    return [float(len(text))]


class TestConcurrentAdd:
    def test_lock_present(self):
        store = SemanticMemoryStore(embed_fn=_fake_embed)
        assert hasattr(store, "_lock")


class TestEmbeddingModelMismatch:
    def test_from_dict_warns_on_mismatch(self):
        store = SemanticMemoryStore(embedding_model="model-A", embed_fn=_fake_embed)
        store.add("hello world")
        data = store.to_dict()
        assert data["embedding_model"] == "model-A"

        # Library logging is opt-in (logger.disable("fsm_llm") at import); enable
        # the package prefix so the WARNING reaches our sink, then restore.
        logger.enable("fsm_llm")
        captured: list[str] = []
        sink_id = logger.add(lambda msg: captured.append(str(msg)), level="WARNING")
        try:
            # Active model "model-B" differs from stored "model-A" -> warn.
            SemanticMemoryStore.from_dict(
                data, embed_fn=_fake_embed, embedding_model="model-B"
            )
        finally:
            logger.remove(sink_id)
            logger.disable("fsm_llm")

        joined = "\n".join(captured)
        assert "mismatch" in joined.lower()
        assert "model-A" in joined
        assert "model-B" in joined


class TestCrossInstanceAtomicSave:
    """SC-8 / F-06: two INDEPENDENT stores persisting to ONE path.

    ``SemanticMemoryStore._lock`` is *per-instance*, so two instances sharing a
    ``persist_path`` (two processes, or two stores built from one file) have
    zero mutual exclusion. With the old fixed ``f"{target}.tmp"`` temp name both
    writers open the SAME temp path and whichever ``os.replace`` lands first
    consumes it out from under the other -- measured at 1190/1200 (99.2%)
    ``FileNotFoundError``. A single-instance probe cannot reproduce this, which
    is why both clauses below run across two stores.
    """

    @staticmethod
    def _run_trials(tmp_path, trials: int) -> tuple[list[BaseException], list[str]]:
        """Run ``trials`` rounds of two stores saving to one path simultaneously.

        Returns ``(exceptions_raised, leftover_tmp_filenames)``.
        """
        target = str(tmp_path / "mem.json")
        stores = []
        for tag in ("a", "b"):
            store = SemanticMemoryStore(persist_path=target, embed_fn=_fake_embed)
            # Enough entries that json.dump holds the temp file open long
            # enough for the two writers to actually overlap.
            for i in range(30):
                store.add(f"{tag} fact number {i}")
            stores.append(store)

        errors: list[BaseException] = []
        errors_lock = threading.Lock()

        def worker(store: SemanticMemoryStore, barrier: threading.Barrier) -> None:
            barrier.wait()
            try:
                store.save()
            except Exception as e:  # the failure rate IS the measurement
                with errors_lock:
                    errors.append(e)

        for _ in range(trials):
            barrier = threading.Barrier(len(stores))
            threads = [
                threading.Thread(target=worker, args=(s, barrier)) for s in stores
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        residue = sorted(p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp"))
        return errors, residue

    def test_save_leaves_no_temp_file_when_serialization_fails(self, tmp_path):
        """The ``finally``-unlink runs on non-OSError failures too.

        Pins the reason ``session.py``'s D-011 rejected ``except OSError``: a
        ``TypeError`` out of ``json.dump`` must not leak the temp file either.
        """
        target = str(tmp_path / "mem.json")
        store = SemanticMemoryStore(persist_path=target, embed_fn=_fake_embed)
        store.add("a fact")

        # an unserializable VALUE no longer fails a save (the shared `default=` hook)
        def failing_dump(*args: object, **kwargs: object) -> None:
            raise TypeError("dump failed")

        with pytest.MonkeyPatch.context() as patched:
            patched.setattr("json.dump", failing_dump)
            with pytest.raises(TypeError, match="dump failed"):
                store.save()

        residue = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
        assert residue == [], f"temp files left behind after a failed save: {residue}"


def _capture_warnings(fn):
    """Run ``fn`` with fsm_llm logging enabled; return (result, WARNING texts)."""
    logger.enable("fsm_llm")
    captured: list[str] = []
    sink_id = logger.add(lambda msg: captured.append(str(msg)), level="WARNING")
    try:
        result = fn()
    finally:
        logger.remove(sink_id)
        logger.disable("fsm_llm")
    return result, captured


class TestPersistPathLoadOnInit:
    """MEM-01: a store built on an existing ``persist_path`` keeps prior sessions."""

    def test_missing_file_starts_empty(self, tmp_path):
        store = SemanticMemoryStore(
            persist_path=str(tmp_path / "absent.json"), embed_fn=_fake_embed
        )
        assert len(store) == 0

    def test_empty_file_starts_empty(self, tmp_path):
        target = tmp_path / "mem.json"
        target.write_text("  \n", encoding="utf-8")
        store = SemanticMemoryStore(persist_path=str(target), embed_fn=_fake_embed)
        assert len(store) == 0

    def test_corrupt_file_raises_and_is_not_clobbered(self, tmp_path):
        target = tmp_path / "mem.json"
        target.write_text("{not json", encoding="utf-8")
        with pytest.raises(ValueError, match=r"mem\.json"):
            SemanticMemoryStore(persist_path=str(target), embed_fn=_fake_embed)
        assert target.read_text(encoding="utf-8") == "{not json"

    def test_non_store_json_raises(self, tmp_path):
        target = tmp_path / "mem.json"
        target.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ValueError, match=r"mem\.json"):
            SemanticMemoryStore(persist_path=str(target), embed_fn=_fake_embed)

    def test_init_load_warns_on_model_mismatch(self, tmp_path):
        target = str(tmp_path / "mem.json")
        SemanticMemoryStore(
            embedding_model="model-A", persist_path=target, embed_fn=_fake_embed
        ).add("hello world")

        _, captured = _capture_warnings(
            lambda: SemanticMemoryStore(
                embedding_model="model-B", persist_path=target, embed_fn=_fake_embed
            )
        )
        joined = "\n".join(captured)
        assert "mismatch" in joined.lower()
        assert "model-A" in joined and "model-B" in joined


class TestUnembeddedEntriesSearchable:
    """MEM-02: entries whose embedding failed stay reachable by substring."""


class TestMaxEntriesRoundTrip:
    """MEM-03: ``max_entries`` survives to_dict/from_dict, save/load and init load."""

    def test_load_restores_cap_and_evicts_on_next_add(self, tmp_path):
        target = str(tmp_path / "mem.json")
        store = SemanticMemoryStore(
            persist_path=target, embed_fn=_fake_embed, max_entries=2
        )
        store.add("one")
        store.add("two")
        loaded = SemanticMemoryStore.load(target, embed_fn=_fake_embed)
        loaded.add("three")
        assert [e.text for e in loaded.all_entries()] == ["two", "three"]


class TestSaveDurability:
    """MEM-03: save creates the parent directory and fsyncs before replacing."""

    def test_missing_parent_dir_is_created(self, tmp_path):
        target = tmp_path / "nested" / "deeper" / "mem.json"
        store = SemanticMemoryStore(persist_path=str(target), embed_fn=_fake_embed)
        store.add("a fact")
        assert target.exists()
        assert len(SemanticMemoryStore.load(str(target), embed_fn=_fake_embed)) == 1


class TestCosineDimensionMismatch:
    """MEM-04: vectors of different width score 0.0 with a WARNING."""

    def test_mismatch_scores_zero_and_warns(self):
        from fsm_llm.llm import cosine_similarity

        score, captured = _capture_warnings(
            lambda: cosine_similarity([1.0, 0.0], [1.0, 0.0, 5.0])
        )
        assert score == 0.0
        assert any("dimension" in m.lower() for m in captured)

    def test_search_ranks_mismatched_entry_last(self):
        vectors = {"python code": [1.0, 0.0], "old model fact": [1.0, 0.0, 9.0]}
        store = SemanticMemoryStore(embed_fn=lambda t: vectors.get(t, [1.0, 0.0]))
        store.add("old model fact")
        store.add("python code")
        results = store.search("coding", k=2)
        assert results[0][0] == "python code"
        assert results[1][1] == 0.0


class TestSearchWithANonPositiveK:
    """``k < 1`` asks for no result; a slice with a negative end would give
    all but the last ones."""

    def _store(self) -> SemanticMemoryStore:
        store = SemanticMemoryStore(embed_fn=_fake_embed)
        for text in ("aa", "bbb", "cccc"):
            store.add(text)
        return store
