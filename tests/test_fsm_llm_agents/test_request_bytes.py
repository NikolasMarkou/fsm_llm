"""Every request an agent pattern sends to a model is byte equal to its recorded one.

Rewrite the pattern golden with ``python -m tests.executables_corpus --write`` only for a change
that is meant to move request bytes; the native one is a capture and is never rewritten.
"""

import json
from typing import Any

import pytest

from tests import pattern_runs as runs
from tests.executables_corpus import GRAPH_REQUEST_BYTES_PATH
from tests.test_fsm_llm_agents import test_native_fc_golden as native

_GOLDEN = json.loads(GRAPH_REQUEST_BYTES_PATH.read_text(encoding="utf-8"))
_NATIVE = native._golden()["scenarios"]


def _run(name: str) -> dict[str, Any]:
    return runs.run_graph_row(name) if name in runs.GRAPH_ROWS else runs.run_case(name)


@pytest.mark.parametrize("name", sorted(_GOLDEN))
def test_a_pattern_sends_its_recorded_requests(name: str) -> None:
    run = _run(name)
    assert run["requests"] == _GOLDEN[name]["requests"]
    assert run["outcome"] == _GOLDEN[name]["outcome"]


@pytest.mark.parametrize("name", sorted(_NATIVE))
def test_native_fc_sends_its_recorded_requests(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = native._run_scenario(name, monkeypatch)
    assert captured["requests"] == _NATIVE[name]["requests"]
