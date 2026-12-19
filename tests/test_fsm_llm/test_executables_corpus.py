"""Readable text fixtures of every built-in FSM (plan ace7a8c8, F1.2).

``tests/fixtures/executables/{agents,reasoning}/<case>.json`` hold the canonical
JSON of every full-FSM built-in in insertion order. The hash goldens use
``sort_keys=True`` and show only a changed hash; these show a diff, and they see a
state or key order the hashes cannot. The test only compares: regenerate with
``python -m tests.executables_corpus --write`` and review the diff.
"""

from __future__ import annotations

import json

from fsm_llm.agents import fsm_definitions as fd
from fsm_llm.core.definitions import FSMDefinition, definition_digest, fsm_id_of
from fsm_llm.reasoning.strategy_files import FSM_NAMES
from tests import executables_corpus as corpus

_CASES = corpus.fsm_cases()
_REGENERATE = "regenerate: python -m tests.executables_corpus --write"


def test_the_index_is_the_recomputed_identity_of_every_case():
    stored = corpus.INDEX_PATH.read_text(encoding="utf-8")
    assert stored == corpus.index_text()
    for case, row in json.loads(stored).items():
        definition = FSMDefinition(**_CASES[case])
        assert row["digest64"] == definition_digest(definition)
        assert row["fsm_id"] == fsm_id_of(definition)


def test_every_fixture_is_ascii_and_the_escape_is_exercised():
    paths = [*sorted(corpus.FIXTURES.glob("*/*.json")), corpus.INDEX_PATH]
    raw = {p: p.read_bytes() for p in paths}
    assert [p for p, b in raw.items() if not b.isascii()] == []
    assert any(b"\\u2014" in b for b in raw.values())  # an em dash is written escaped


def test_no_orphan_fixture_and_no_case_without_a_file():
    on_disk = {f"{p.parent.name}/{p.stem}" for p in corpus.FIXTURES.glob("*/*.json")}
    expected = {f"reasoning/{name}" for name in FSM_NAMES} | {
        f"agents/{name}" for name, (_, full) in corpus.CASES.items() if full
    }
    assert on_disk == expected
    assert set(_CASES) == expected


def test_every_exported_builder_has_a_case():
    used = {
        n
        for build, _ in corpus.CASES.values()
        if hasattr(build, "__code__")  # a frozen case is data, not a builder call
        for n in build.__code__.co_names
    }
    builders = {n for n in fd.__all__ if n.startswith("build_")}
    assert builders - used == set()
