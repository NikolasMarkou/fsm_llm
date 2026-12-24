"""The reasoning FSMs as package data (roadmap E3.3 job A).

The nine strategies, the classifier and the orchestrator are ``fsm-llm/executable`` envelopes in
``src/fsm_llm/reasoning/strategies/*.json``. The move is behaviour neutral: ``body.fsm`` of each
file is the E0.1 fixture as decoded text (the fixtures are compared as text, never as bytes, so a
Windows checkout reads the same), the two orders the old tables carried are two explicit tuples,
and the deleted tables stay deleted.
"""

from __future__ import annotations

from pathlib import Path

import fsm_llm
from fsm_llm.reasoning import strategy_files

REPO = Path(__file__).resolve().parents[2]


def test_the_module_under_test_is_this_checkout() -> None:
    assert Path(fsm_llm.__file__).resolve().is_relative_to(REPO / "src")
    assert Path(strategy_files.__file__).resolve().is_relative_to(REPO / "src")
