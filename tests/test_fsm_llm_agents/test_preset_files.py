"""The react presets as files: what they extend, bind and default.

The presets ``verified_react`` and ``auto_memory`` are the files ``patterns/verified_react.json`` and
``patterns/auto_memory.json``; neither names a handler (``test_memory_steps.py``,
``test_verify_steps.py``).
"""

from __future__ import annotations

import pytest

from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.auto_memory_steps import (
    DEFAULT_RECALL_K,
    DEFAULT_RECALL_MIN_SCORE,
)
from fsm_llm.agents.verify_steps import DEFAULT_MAX_VERIFY_RETRIES


class TestPresets:
    @pytest.mark.parametrize("name", ["verified_react", "auto_memory"])
    def test_a_preset_names_no_handler_and_carries_no_run_block(self, name):
        document = pf.load_document(name)

        assert "run" not in document["body"]

    def test_the_option_defaults_of_the_files_are_those_of_the_steps(self):
        verified = pf.load_envelope("verified_react").body.options
        memory = pf.load_envelope("auto_memory").body.options

        assert verified["max_verify_retries"] == DEFAULT_MAX_VERIFY_RETRIES
        assert memory["recall_k"] == DEFAULT_RECALL_K
        assert memory["recall_min_score"] == DEFAULT_RECALL_MIN_SCORE
        assert memory["auto_remember"] is True
        assert memory["remember_only_on_success"] is False
