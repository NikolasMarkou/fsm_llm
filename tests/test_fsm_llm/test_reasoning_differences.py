"""The request differences of the reasoning port (plan e2f26d0e, step 6.4, D-017).

Three pairs of the scripted solve, one written by the parent commit and one by the graph, in
``tests/fixtures/reasoning_request_pairs.json``. ``tests/reasoning_differences.py`` must account for
every byte of each pair with its named kinds, and for nothing else.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from tests import reasoning_differences as differences

_PAIRS: list[dict[str, Any]] = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "reasoning_request_pairs.json"
    ).read_text(encoding="utf-8")
)


def _ids(pair: dict[str, Any]) -> str:
    return pair["request"].replace(" ", "-")


def test_the_pairs_show_every_kind() -> None:
    assert set().union(*(pair["kinds"] for pair in _PAIRS)) == differences.KINDS


@pytest.mark.parametrize("pair", _PAIRS, ids=_ids)
def test_a_pair_differs_by_its_named_kinds_alone(pair: dict[str, Any]) -> None:
    before = copy.deepcopy(pair)
    assert sorted(differences.explain(pair["parent"], pair["graph"])) == pair["kinds"]
    assert pair == before  # explain edits copies


@pytest.mark.parametrize("pair", _PAIRS, ids=_ids)
def test_a_change_outside_the_kinds_is_unexplained(pair: dict[str, Any]) -> None:
    mutant = copy.deepcopy(pair["graph"])
    mutant["system_prompt"] = mutant["system_prompt"].replace("the", "teh", 1)
    assert "unexplained" in differences.explain(pair["parent"], mutant)


def test_a_trace_with_another_name_is_unexplained() -> None:
    pair = _PAIRS[-1]
    mutant = copy.deepcopy(pair["graph"])
    mutant["context"]["reasoning_trace"][0] = "execute_reasoning"
    assert "unexplained" in differences.explain(pair["parent"], mutant)


def test_equal_requests_have_no_kind() -> None:
    assert differences.explain(_PAIRS[0]["graph"], _PAIRS[0]["graph"]) == frozenset()
