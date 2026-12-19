"""The reasoning FSMs as package data (plan baa37f40 step 1, D-009, roadmap E3.3 job A).

The nine strategies, the classifier and the orchestrator are ``fsm-llm/executable`` envelopes in
``src/fsm_llm/reasoning/strategies/*.json``. The move is behaviour neutral: ``body.fsm`` of each
file is the E0.1 fixture as decoded text (the fixtures are compared as text, never as bytes, so a
Windows checkout reads the same), the two orders the old tables carried are two explicit tuples,
and the deleted tables stay deleted.
"""

from __future__ import annotations

from pathlib import Path

import fsm_llm
from fsm_llm.reasoning import constants, strategy_files
from fsm_llm.reasoning.strategy_files import (
    load_fsm,
)

REPO = Path(__file__).resolve().parents[2]
STRATEGIES_DIR = REPO / "src" / "fsm_llm" / "reasoning" / "strategies"

#: The order of the former ``ALL_REASONING_FSMS`` and of the former ``STRATEGIES``, written out.
_FSM_ORDER = [
    "orchestrator",
    "classifier",
    "simple_calculator",
    "analytical",
    "deductive",
    "inductive",
    "creative",
    "critical",
    "abductive",
    "analogical",
    "hybrid",
]
_STRATEGY_ORDER = [
    "simple_calculator",
    "analytical",
    "deductive",
    "inductive",
    "creative",
    "critical",
    "hybrid",
    "abductive",
    "analogical",
]


def test_the_module_under_test_is_this_checkout() -> None:
    assert Path(fsm_llm.__file__).resolve().is_relative_to(REPO / "src")
    assert Path(strategy_files.__file__).resolve().is_relative_to(REPO / "src")


class TestTheAnchorMoved:
    def test_the_handler_only_keys_it_guards_are_in_the_file(self) -> None:
        keys = load_fsm("orchestrator")["handler_only_keys"]
        assert list(constants.ORCHESTRATOR_HANDLER_ONLY_KEYS) == keys


class TestTheSolveRunTakesNoSeam:
    """Plan f2de25c6 step 1.1: ``reasoning.solve`` runs through ``asolve``, so the three seams of
    ``FsmInstance.arun`` are refused there, never silently ignored."""
