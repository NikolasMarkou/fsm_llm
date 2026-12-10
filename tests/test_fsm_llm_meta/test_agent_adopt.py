"""``MetaBuilderAgent.adopt`` and ``get_draft`` (plan 030aea07, step 4, D-005).

``adopt`` seeds a finished session from a draft (the seam undo, redo and load of the design chat
use), ``get_draft`` reads the draft back as a frozen copy. On a parent with neither method every
row here fails (``AttributeError``). Driven through ``ScriptedMetaLLM``: no model, no network.
"""

from __future__ import annotations

import copy
import json

import pytest
from pydantic import ValidationError

from fsm_llm.agents import MetaDraft
from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.definitions import ArtifactType, MetaBuilderConfig
from fsm_llm.agents.exceptions import MetaBuilderError
from fsm_llm.agents.meta_builder import MetaBuilderAgent

from .conftest import ScriptedMetaLLM, agent_reply, workflow_reply
from .test_meta_fsm import _clean, _fsm_reply, _go, _hollow

_NEUTRAL = MetaDefaults.ADOPT_REQUIREMENT


def _agent(llm: ScriptedMetaLLM, **config) -> MetaBuilderAgent:
    config.setdefault("max_repair_rounds", 0)
    return MetaBuilderAgent(MetaBuilderConfig(model="m", **config), llm_interface=llm)


def _built(llm: ScriptedMetaLLM, request: str = "a bot that asks a size"):
    agent = _agent(llm)
    agent.start(request)
    assert agent.send("build it").startswith("Build complete!")
    return agent


def _draft_of(reply: str, artifact_type: str, request: str) -> MetaDraft:
    llm = ScriptedMetaLLM(intents=[artifact_type], builds=[reply])
    draft = _built(llm, request).get_draft()
    assert draft is not None
    return draft


def _prompt(llm: ScriptedMetaLLM, call: int = -1) -> str:
    return llm.build_requests()[call].messages[0]["content"]


def _two_states() -> str:
    return _fsm_reply(
        ("ask", ("size",), True),
        ("note", ("note",), True),
        ("done", (), True),
        edges=[_go("ask", "note", "size"), _go("note", "done", "note")],
    )


_REPLIES = {
    "fsm": _clean(),
    "workflow": workflow_reply(("a", "reasoning.analytical", "input")),
    "agent": agent_reply(task="Plan: {{request}}"),
}


class TestGetDraft:
    def test_before_any_build_it_is_none(self):
        agent = _agent(ScriptedMetaLLM())
        assert agent.get_draft() is None
        agent.start("a bot that asks a size")
        assert agent.get_draft() is None  # collecting is not a build

    def test_after_a_build_it_holds_the_artifact_spec_and_requirements(self):
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_clean()])
        agent = _built(llm)
        draft = agent.get_draft()
        assert isinstance(draft, MetaDraft)
        assert draft.artifact_type is ArtifactType.FSM and draft.is_valid
        assert draft.artifact == agent.get_result().artifact
        assert json.loads(draft.spec) == json.loads(_clean())
        assert draft.requirements == ("a bot that asks a size", "build it")
        assert draft.warnings == () and draft.repair_rounds_used == 0

    def test_a_kept_build_with_warnings_reports_them(self):
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_hollow()])
        draft = _built(llm).get_draft()
        assert draft is not None and draft.is_valid and draft.warnings

    def test_after_run_it_has_the_artifact_and_no_spec(self):
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_clean()])
        agent = _agent(llm)
        result = agent.run("a bot that asks a size")
        draft = agent.get_draft()
        assert draft is not None and draft.artifact == result.artifact
        assert draft.spec == "" and draft.requirements == ()

    def test_it_returns_copies_that_cannot_change_the_session(self):
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_clean()])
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
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_clean()])
        agent = _built(llm)
        before = len(llm.requests), len(llm.replies)
        agent.get_draft()
        assert (len(llm.requests), len(llm.replies)) == before


class TestAdoptRoundTrip:
    def test_a_draft_adopted_on_an_empty_agent_reads_back_equal(self, subtests):
        for kind in ["fsm", "workflow", "agent"]:
            with subtests.test(kind=kind):
                draft = _draft_of(_REPLIES[kind], kind, f"a {kind} for something")
                agent = _agent(ScriptedMetaLLM())
                assert not agent.is_complete()
                agent.adopt(
                    draft.artifact,
                    artifact_type=draft.artifact_type,
                    spec=draft.spec,
                    requirements=draft.requirements,
                    warnings=draft.warnings,
                    is_valid=draft.is_valid,
                )
                assert agent.is_complete()
                assert agent.get_draft() == draft
                result = agent.get_result()
                assert result.artifact == draft.artifact and result.is_valid
                assert result.artifact_type is draft.artifact_type
                assert agent.get_internal_state()["phase"] == "complete"

    def test_adopt_replaces_the_draft_of_a_real_build(self):
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_clean()])
        agent = _built(llm)
        other = _draft_of(_two_states(), "fsm", "a bot with a note")
        agent.adopt(
            other.artifact,
            artifact_type="fsm",
            spec=other.spec,
            requirements=other.requirements,
        )
        draft = agent.get_draft()
        assert draft is not None and list(draft.artifact["states"]) == [
            "ask",
            "note",
            "done",
        ]
        assert draft.requirements == other.requirements
        assert agent.is_complete()

    def test_it_replaces_a_session_that_was_still_collecting(self):
        agent = _agent(ScriptedMetaLLM(intents=["fsm"]))
        agent.start("a bot that asks a size")
        agent.adopt(json.loads(_clean()), artifact_type=ArtifactType.FSM)
        assert agent.is_complete()
        with pytest.raises(MetaBuilderError, match="already completed"):
            agent.send("more")

    def test_requirements_default_to_the_neutral_line_written_by_code(self):
        agent = _agent(ScriptedMetaLLM())
        agent.adopt({"name": "X"}, artifact_type="fsm")
        draft = agent.get_draft()
        assert draft is not None
        assert draft.requirements == (_NEUTRAL,) and draft.spec == ""
        assert agent._session_data()["requirements"] == [_NEUTRAL]

    def test_an_invalid_draft_is_kept_as_invalid(self):
        agent = _agent(ScriptedMetaLLM())
        agent.adopt({"name": "X"}, artifact_type="fsm", is_valid=False)
        assert agent.is_complete()
        assert agent.get_result().is_valid is False
        draft = agent.get_draft()
        assert draft is not None and draft.is_valid is False

    def test_the_artifact_is_copied_in(self):
        artifact = json.loads(_clean())
        agent = _agent(ScriptedMetaLLM())
        agent.adopt(artifact, artifact_type="fsm")
        artifact["states"].clear()
        draft = agent.get_draft()
        assert draft is not None and draft.artifact["states"]

    def test_it_counts_no_turn_and_makes_no_model_call(self):
        llm = ScriptedMetaLLM()
        agent = _agent(llm, max_turns=1)
        agent.adopt(json.loads(_clean()), artifact_type="fsm")
        agent.adopt(json.loads(_clean()), artifact_type="fsm")
        assert agent._turn_count == 0 and agent.get_result().conversation_turns == 0
        assert llm.requests == [] and llm.replies == []

    def test_a_long_requirement_is_cut_to_the_change_cap(self):
        agent = _agent(ScriptedMetaLLM())
        agent.adopt(
            {"name": "X"},
            artifact_type="fsm",
            requirements=["x" * (MetaDefaults.REFINE_CHANGE_CHARS + 50), ""],
        )
        draft = agent.get_draft()
        assert draft is not None
        assert draft.requirements == ("x" * MetaDefaults.REFINE_CHANGE_CHARS,)

    def test_no_instance_attribute_is_added(self):
        agent = _agent(ScriptedMetaLLM(intents=["fsm"]))
        before = set(vars(agent))
        agent.adopt(json.loads(_clean()), artifact_type="fsm")
        assert set(vars(agent)) == before


class TestAdoptRefusals:
    def _seeded(self) -> tuple[MetaBuilderAgent, MetaDraft]:
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_clean()])
        agent = _built(llm)
        draft = agent.get_draft()
        assert draft is not None
        return agent, draft

    def test_an_oversize_artifact_is_refused_and_the_session_is_unchanged(self):
        agent, draft = self._seeded()
        big = {"name": "x", "text": "y" * MetaDefaults.REFINE_ARTIFACT_CHARS}
        with pytest.raises(MetaBuilderError, match="characters"):
            agent.adopt(big, artifact_type="fsm")
        assert agent.get_draft() == draft and agent.is_complete()

    def test_an_oversize_spec_is_refused_and_the_session_is_unchanged(self):
        agent, draft = self._seeded()
        with pytest.raises(MetaBuilderError, match="spec"):
            agent.adopt(
                {"name": "x"},
                artifact_type="fsm",
                spec="y" * (MetaDefaults.REFINE_ARTIFACT_CHARS + 1),
            )
        assert agent.get_draft() == draft

    def test_an_unknown_type_is_refused_and_the_session_is_unchanged(self):
        agent, draft = self._seeded()
        with pytest.raises(MetaBuilderError, match="Unknown artifact type"):
            agent.adopt({"name": "x"}, artifact_type="spreadsheet")
        assert agent.get_draft() == draft

    def test_bad_lines_and_specs_are_refused_with_the_session_unchanged(self, subtests):
        for kwargs in [
            {"requirements": [3]},
            {"warnings": [None]},
            {"requirements": ["r"] * (MetaDefaults.ADOPT_MAX_ITEMS + 1)},
            {"warnings": ["w"] * (MetaDefaults.ADOPT_MAX_ITEMS + 1)},
            {"spec": 5},
        ]:
            with subtests.test(kwargs=kwargs):
                agent, draft = self._seeded()
                with pytest.raises(MetaBuilderError):
                    agent.adopt({"name": "x"}, artifact_type="fsm", **kwargs)
                assert agent.get_draft() == draft

    def test_an_artifact_that_is_not_json_is_refused(self):
        agent, draft = self._seeded()
        with pytest.raises(MetaBuilderError):
            agent.adopt({"name": object()}, artifact_type="fsm")
        with pytest.raises(MetaBuilderError):
            agent.adopt(["not", "an", "object"], artifact_type="fsm")  # type: ignore[arg-type]
        assert agent.get_draft() == draft

    def test_an_empty_agent_stays_empty_after_a_refusal(self):
        agent = _agent(ScriptedMetaLLM())
        with pytest.raises(MetaBuilderError):
            agent.adopt({"name": "x"}, artifact_type="nope")
        assert not agent.is_complete() and agent.get_draft() is None
        assert agent._api is None


class TestRefineAfterAdopt:
    def test_with_a_spec_the_revision_shows_the_spec_not_the_compiled_artifact(self):
        draft = _draft_of(_clean(), "fsm", "a bot that asks a size")
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_two_states()])
        agent = _agent(llm)
        agent.adopt(
            draft.artifact,
            artifact_type="fsm",
            spec=draft.spec,
            requirements=draft.requirements,
        )
        reply = agent.refine("add a state that asks for a note")
        assert reply.startswith("Refine complete: the change was applied.")
        prompt = _prompt(llm)
        assert prompt.startswith("<task>Revise the FSM below")
        assert json.dumps(json.loads(_clean()), indent=2) in prompt
        assert "initial_state" not in prompt and "field_extractions" not in prompt
        assert "add a state that asks for a note\n[CHANGE REQUEST END]" in prompt
        assert "<requirement>a bot that asks a size\nbuild it</requirement>" in prompt
        assert list(agent.get_result().artifact["states"]) == ["ask", "note", "done"]
        after = agent.get_draft()
        assert after is not None
        assert after.requirements[-1] == "add a state that asks for a note"

    def test_without_a_spec_the_revision_shows_the_compiled_artifact(self):
        draft = _draft_of(_clean(), "fsm", "a bot that asks a size")
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_clean()])
        agent = _agent(llm)
        agent.adopt(draft.artifact, artifact_type="fsm")
        agent.refine("anything")
        prompt = _prompt(llm)
        assert '"initial_state": "ask"' in prompt
        assert f"<requirement>{_NEUTRAL}</requirement>" in prompt

    def test_the_type_stays_the_adopted_one(self):
        draft = _draft_of(_REPLIES["workflow"], "workflow", "a pipeline of steps")
        llm = ScriptedMetaLLM(
            intents=["fsm"],
            builds=[
                workflow_reply(
                    ("a", "reasoning.analytical", "input"),
                    ("b", "reasoning.critical", "a"),
                )
            ],
        )
        agent = _agent(llm)
        agent.adopt(draft.artifact, artifact_type="workflow", spec=draft.spec)
        agent.refine("add a critique step")
        result = agent.get_result()
        assert result.artifact_type is ArtifactType.WORKFLOW and result.is_valid
        assert "reasoning.critical" in json.dumps(result.artifact)

    def test_a_refine_that_fails_leaves_the_adopted_draft(self):
        llm = ScriptedMetaLLM(intents=["fsm"], builds=["not json at all"])
        agent = _agent(llm)
        artifact = json.loads(_clean())
        agent.adopt(copy.deepcopy(artifact), artifact_type="fsm")
        before = agent.get_draft()
        reply = agent.refine("break it")
        assert reply.startswith("The change was not applied")
        assert agent.get_draft() == before and agent.is_complete()

    def test_a_refine_after_adopt_counts_one_turn(self):
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_clean()])
        agent = _agent(llm)
        agent.adopt(json.loads(_clean()), artifact_type="fsm")
        agent.refine("change it")
        assert agent._turn_count == 1
