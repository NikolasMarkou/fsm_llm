"""``MetaBuilderAgent.get_draft`` (plan 030aea07, step 4, D-005) and the ``--strict`` report rule.

``get_draft`` reads the finished build back as a frozen copy (the seam the design session reads).
Driven through ``ScriptedMetaLLM``: no model, no network.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from fsm_llm.agents import MetaDraft
from fsm_llm.agents.definitions import ArtifactType, MetaBuilderConfig
from fsm_llm.agents.meta_builder import MetaBuilderAgent

from .conftest import ScriptedMetaLLM
from .test_meta_fsm import _clean, _hollow


def _agent(llm: ScriptedMetaLLM, **config) -> MetaBuilderAgent:
    config.setdefault("max_repair_rounds", 0)
    return MetaBuilderAgent(MetaBuilderConfig(model="m", **config), llm_interface=llm)


def _built(llm: ScriptedMetaLLM, request: str = "a bot that asks a size"):
    agent = _agent(llm)
    agent.start(request)
    assert agent.send("build it").startswith("Build complete!")
    return agent


class TestGetDraft:
    def test_before_any_build_it_is_none(self):
        agent = _agent(ScriptedMetaLLM())
        assert agent.get_draft() is None
        agent.start("a bot that asks a size")
        assert agent.get_draft() is None  # collecting is not a build

    def test_after_a_build_it_holds_the_artifact_spec_and_requirements(self):
        llm = ScriptedMetaLLM(builds=[_clean()])
        agent = _built(llm)
        draft = agent.get_draft()
        assert isinstance(draft, MetaDraft)
        assert draft.artifact_type is ArtifactType.FSM and draft.is_valid
        assert draft.artifact == agent.get_result().artifact
        assert json.loads(draft.spec) == json.loads(_clean())
        assert draft.requirements == ("a bot that asks a size", "build it")
        assert draft.warnings == () and draft.repair_rounds_used == 0

    def test_a_kept_build_with_warnings_reports_them(self):
        llm = ScriptedMetaLLM(builds=[_hollow()])
        draft = _built(llm).get_draft()
        assert draft is not None and draft.is_valid and draft.warnings

    def test_after_run_it_has_the_artifact_and_no_spec(self):
        llm = ScriptedMetaLLM(builds=[_clean()])
        agent = _agent(llm)
        result = agent.run("a bot that asks a size")
        draft = agent.get_draft()
        assert draft is not None and draft.artifact == result.artifact
        assert draft.spec == "" and draft.requirements == ()

    def test_it_returns_copies_that_cannot_change_the_session(self):
        llm = ScriptedMetaLLM(builds=[_clean()])
        agent = _built(llm)
        draft = agent.get_draft()
        assert draft is not None
        draft.artifact["name"] = "changed"
        draft.artifact["states"].clear()
        with pytest.raises(ValidationError):
            draft.spec = "changed"  # type: ignore[misc]
        again = agent.get_draft()
        assert again is not None and again.artifact["states"]
        assert again.artifact["name"] != "changed"
        assert agent.get_result().artifact["states"]

    def test_it_makes_no_model_call(self):
        llm = ScriptedMetaLLM(builds=[_clean()])
        agent = _built(llm)
        before = len(llm.requests), len(llm.replies)
        agent.get_draft()
        assert (len(llm.requests), len(llm.replies)) == before


class TestStrictInTheReport:
    def test_the_report_names_strict_and_whether_it_failed(self):
        from fsm_llm.agents.meta_output import build_report, strict_failed

        llm = ScriptedMetaLLM(builds=[_hollow()])
        result = _agent(llm).run("a bot with two states")
        assert result.validation_warnings
        assert strict_failed(result, strict=True) and not strict_failed(
            result, strict=False
        )
        assert build_report(result, model=None, saved_to=None, strict=True)[
            "strict"
        ] == {"enabled": True, "failed": True}
        assert build_report(result, model=None, saved_to=None)["strict"] == {
            "enabled": False,
            "failed": False,
        }
