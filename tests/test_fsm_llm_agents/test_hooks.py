"""The run hooks of a pattern file and the react presets (plan a555dcfe step 21, D-032).

``Agent.run`` is the one seam: ``before_run`` once, then attempts (each with its own
``HookContext``) whose ``after_run`` hooks may reject with a ``Retry``; ``on_iteration`` hooks run
at every step AFTER the HITL driver and write through a writer that refuses an internal-prefixed key.
The presets ``verified_react`` and ``auto_memory`` are the files ``patterns/verified_react.json`` and
``patterns/auto_memory.json``. Census rows: D1 (order against the HITL driver, no grant path, V7 on hooks),
D4 (per-attempt context, nothing kept on the agent).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.run_hooks import (
    HookContext,
)
from fsm_llm.agents.run_hooks import hooks as hook_lib
from fsm_llm.agents.run_hooks.drive import iteration_hook
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import parse_executable
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.executables.namespaces import HANDLERS, namespace_resolver
from tests.agent_reads import settings_of


class TestRecallAndRemember:
    def test_a_missing_memory_object_is_a_named_error(self):
        ctx = HookContext()
        for factory in (hook_lib.memory_recall, hook_lib.memory_remember):
            with pytest.raises(AgentError, match="'memory'"):
                factory(ctx, None)


class TestOnIterationRunsAfterTheBaseStep:
    def test_the_reflection_hook_writes_only_agent_feedback_on_its_cadence(self):
        written: list[dict[str, Any]] = []
        ctx = HookContext(config=settings_of(reflect_every_n=2))
        reflect = hook_lib.periodic_reflection(ctx, None)

        for step in (1, 2, 3, 4):
            reflect(step, lambda: {}, written.append)

        assert [list(w) for w in written] == [[ContextKeys.AGENT_FEEDBACK]] * 2

    def test_a_note_that_is_still_pending_is_not_written_again(self):
        """Plan 791517ca step 3: a graph think turn takes several core steps and consumes the feedback only
        at its ``select`` step, so the hook fires twice before a read; the second firing must not repeat
        the note (pending executor feedback of another text is still kept ahead of it)."""
        ctx = HookContext(config=settings_of(reflect_every_n=1))
        reflect = hook_lib.periodic_reflection(ctx, None)
        data: dict[str, Any] = {}

        def write(update: dict[str, Any]) -> None:
            data.update(update)

        reflect(1, lambda: data, write)
        first = data[ContextKeys.AGENT_FEEDBACK]
        reflect(2, lambda: data, write)

        assert data[ContextKeys.AGENT_FEEDBACK] == first

        data[ContextKeys.AGENT_FEEDBACK] = "the tool failed"
        reflect(3, lambda: data, write)

        assert data[ContextKeys.AGENT_FEEDBACK] == f"the tool failed\n{first}"

    def test_no_hooks_means_no_context_is_built_per_step(self):
        built: list[HookContext] = []
        hook = iteration_hook(
            MagicMock(),
            [],
            lambda: built.append(HookContext()) or built[-1],
            skip=hook_lib.NATIVE_HOOKS,
        )

        assert hook is None
        assert built == []


class TestPresets:
    @pytest.mark.parametrize("name", ["verified_react", "auto_memory"])
    def test_a_preset_extends_the_graph_react_and_holds_no_copy_of_its_template(
        self, name
    ):
        # plan 791517ca step 3: the hook presets extend the graph ``react`` and keep their hooks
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
        assert all(h["hook"] in HANDLERS for h in body["run"]["hooks"])
        assert {h.hook for h in flat.body.run.hooks} == {
            h["hook"] for h in body["run"]["hooks"]
        }

    def test_the_option_defaults_of_the_files_are_those_of_the_hooks_and_classes(self):
        verified = pf.load_envelope("verified_react").body.options
        memory = pf.load_envelope("auto_memory").body.options

        assert verified["max_verify_retries"] == hook_lib.DEFAULT_MAX_VERIFY_RETRIES
        assert memory["recall_k"] == hook_lib.DEFAULT_RECALL_K
        assert memory["recall_min_score"] == hook_lib.DEFAULT_RECALL_MIN_SCORE
        assert memory["auto_remember"] is True
        assert memory["remember_only_on_success"] is False

    @pytest.mark.parametrize("name", ["verified_react", "auto_memory"])
    def test_a_model_origin_copy_with_hooks_is_refused_by_v7(self, name):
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
