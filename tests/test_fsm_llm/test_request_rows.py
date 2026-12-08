"""The request rows against ``tests/fixtures/request_rows_golden.json``.

A change of a request byte or of an outcome of a row is a failure here. The rows and the command
that writes the golden are in ``request_rows_corpus``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import block_network
from tests.test_fsm_llm import request_rows_corpus as corpus
from tests.test_fsm_llm.request_rows_workflows import NO_MODEL

_ROWS = sorted(corpus.rows())


def _golden() -> dict[str, Any]:
    return json.loads(corpus.GOLDEN.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _offline_network(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    block_network(monkeypatch, request.node)


@pytest.mark.parametrize("name", _ROWS)
def test_row_matches_the_golden(name: str, tmp_path: Path) -> None:
    assert corpus.collect_row(name, tmp_path) == _golden()[name]


def test_the_golden_holds_exactly_the_rows() -> None:
    assert sorted(_golden()) == _ROWS


@pytest.mark.parametrize("name", _ROWS)
def test_the_golden_row_is_not_empty(name: str) -> None:
    """A row that records a refusal or asks the model nothing would pin nothing."""
    row = _golden()[name]
    assert "error" not in row
    assert bool(row["requests"]) is (name not in NO_MODEL)


def test_each_run_reached_its_end() -> None:
    golden = _golden()
    for strategy in corpus.STRATEGIES:
        assert golden[f"reasoning/{strategy}"]["result"]["types"] == [strategy]
    assert golden["synthesis/one_repair_round"]["result"]["rounds"] == 2
    for name in ("meta/workflow", "meta/agent"):
        assert golden[name]["result"]["is_valid"] is True
    for name in ("solve/default", "solve/preferred", "workflow/executable"):
        assert golden[name]["result"]["status"] == "ok"
    for name, row in golden.items():
        if name.startswith("workflow/") and name != "workflow/executable":
            assert row["result"]["status"] == "completed", name
    talk = golden["workflow/conversation"]["result"]["context"]
    assert talk["conversation_talk_ended"] is True
