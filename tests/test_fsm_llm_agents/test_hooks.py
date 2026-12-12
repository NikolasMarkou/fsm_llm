"""The run hooks of a pattern file and the react presets (plan a555dcfe step 21, D-032).

``Agent.run`` is the one seam: ``before_run`` once, then attempts (each with its own
``HookContext``) whose ``after_run`` hooks may reject with a ``Retry``; ``on_iteration`` hooks run
at every step AFTER the HITL driver and write through a writer that refuses an internal-prefixed key.
The preset ``verified_react`` is the file ``patterns/verified_react.json``; ``patterns/auto_memory.json`` binds no
hook (``test_memory_steps.py``). Census rows: D1 (order against the HITL driver, no grant path, V7 on hooks),
D4 (per-attempt context, nothing kept on the agent).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.auto_memory_steps import (
    DEFAULT_RECALL_K,
    DEFAULT_RECALL_MIN_SCORE,
)
from fsm_llm.agents.run_hooks import (
    HookContext,
)
from fsm_llm.agents.run_hooks import hooks as hook_lib
from fsm_llm.agents.run_hooks.drive import iteration_hook
from fsm_llm.core.definitions.executable import parse_executable
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.executables.namespaces import HANDLERS, namespace_resolver


class TestOnIterationRunsAfterTheBaseStep:
    def test_no_hooks_means_no_context_is_built_per_step(self):
        built: list[HookContext] = []
        hook = iteration_hook(
            MagicMock(),
            [],
            lambda: built.append(HookContext()) or built[-1],
        )

        assert hook is None
        assert built == []


class TestPresets:
    @pytest.mark.parametrize("name", ["verified_react", "auto_memory"])
    def test_a_preset_extends_the_graph_react_and_holds_no_copy_of_its_template(
        self, name
    ):
        # the presets extend the graph ``react``; ``verified_react`` keeps its hook, ``auto_memory`` binds none
        body = pf.load_document(name)["body"]
        react, flat = pf.load_envelope("react"), pf.load_envelope(name)

        assert body["extends"] == "react"
        assert not {"fsm", "variants"} & set(body)
        assert flat.body.fsm == react.body.fsm
        assert flat.body.variants == react.body.variants
        assert flat.requires.executables == ["react"]
        assert flat.body.run.agent_type is None  # the id of the preset names its runs
        added = set(flat.body.options) - set(react.body.options)
        assert added == set(body["options_schema"]["properties"])
        hooks = body.get("run", {}).get("hooks", [])
        assert all(h["hook"] in HANDLERS for h in hooks)
        assert {h.hook for h in flat.body.run.hooks} == {h["hook"] for h in hooks}

    def test_auto_memory_binds_no_hook_and_names_no_handler(self):
        document = pf.load_document("auto_memory")
        envelope = pf.load_envelope("auto_memory")

        assert "run" not in document["body"]
        assert envelope.body.run.hooks == []
        assert envelope.requires.handlers == []

    def test_the_option_defaults_of_the_files_are_those_of_the_hooks_and_classes(self):
        verified = pf.load_envelope("verified_react").body.options
        memory = pf.load_envelope("auto_memory").body.options

        assert verified["max_verify_retries"] == hook_lib.DEFAULT_MAX_VERIFY_RETRIES
        assert memory["recall_k"] == DEFAULT_RECALL_K
        assert memory["recall_min_score"] == DEFAULT_RECALL_MIN_SCORE
        assert memory["auto_remember"] is True
        assert memory["remember_only_on_success"] is False

    def test_a_model_origin_copy_with_hooks_is_refused_by_v7(self):
        name = "verified_react"
        document = pf.load_document(name)

        _, report = load_executable(
            document,
            resolver=namespace_resolver(),
            origin="model",
            allow={
                "tools": [],
                "handlers": [],
                "hooks": [],
                "executables": ["react"],
            },
            bases=lambda n: parse_executable(pf.load_document(n)),
        )

        assert not report.is_valid
        assert any("body.run.hooks" in e for e in report.errors)
