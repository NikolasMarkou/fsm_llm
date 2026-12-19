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


def test_a_trace_with_another_name_is_unexplained() -> None:
    pair = _PAIRS[-1]
    mutant = copy.deepcopy(pair["graph"])
    mutant["context"]["reasoning_trace"][0] = "execute_reasoning"
    assert "unexplained" in differences.explain(pair["parent"], mutant)
