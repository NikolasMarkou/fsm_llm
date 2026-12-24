"""Golden hashes of the reasoning FSM definitions and strategy tables.

Captured from the code before the prompt sentences, the per-state ``id`` and the
strategy tables were generated from one place (plan 5980fbb7 step 18). A hash
that moves means a prompt, an alias, a description, a merged key or the solution
order changed: update it only on purpose.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from fsm_llm.reasoning.strategy_files import (
    load_fsm,
)


def _hash(value: object) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TestOneStrategyTable:
    """F-RE-02, F-RE-03, F-RE-07: tables derive from one registry."""

    def test_load_fsm_returns_a_copy_and_names_the_missing(self):
        copy = load_fsm("orchestrator")
        copy["states"].clear()
        assert load_fsm("orchestrator")["states"]
        with pytest.raises(KeyError, match="nope"):
            load_fsm("nope")
