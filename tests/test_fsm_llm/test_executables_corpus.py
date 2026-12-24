"""The identity of every built-in FSM: ``tests/fixtures/executables/index.json``.

Regenerate with ``python -m tests.executables_corpus --write`` and review the diff.
"""

from __future__ import annotations

import json

from fsm_llm.agents import fsm_definitions as fd
from fsm_llm.core.definitions import FSMDefinition, definition_digest, fsm_id_of
from tests import executables_corpus as corpus

_CASES = corpus.fsm_cases()


def test_the_index_is_the_recomputed_identity_of_every_case():
    stored = corpus.INDEX_PATH.read_text(encoding="utf-8")
    assert stored == corpus.index_text()
    for case, row in json.loads(stored).items():
        definition = FSMDefinition(**_CASES[case])
        assert row["digest64"] == definition_digest(definition)
        assert row["fsm_id"] == fsm_id_of(definition)


def test_every_exported_builder_has_a_case():
    used = {
        n
        for build, _ in corpus.CASES.values()
        if hasattr(build, "__code__")  # a frozen case is data, not a builder call
        for n in build.__code__.co_names
    }
    builders = {n for n in fd.__all__ if n.startswith("build_")}
    assert builders - used == set()
