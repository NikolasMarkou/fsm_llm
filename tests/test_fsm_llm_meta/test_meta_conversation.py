"""MetaBuilderAgent conversations, by behaviour, through the meta FSM and core.

Every test drives the real ``build_meta_builder_fsm()`` on a core ``API``
through the public driver (``start``/``send``/``run``/``run_interactive``)
with a scripted ``LLMInterface`` (``ScriptedMetaLLM``): the build call and
the collect reply (Pass 2) are answered from queues, so each test states which
model calls a conversation makes and what the user sees. The FSM state is read through the core ``API`` the agent drives.

Path under test (D-011 of plan 944e2692, D-017 of plan 156336e1): ``start -> collect``
(or ``-> build`` when the first message asks for it), ``collect -> build``
on a build trigger, ``build -> done`` on a valid artifact else ``-> build_failed``, and
``build_failed -> build | collect``. The artifact type is the caller's.
"""

from __future__ import annotations

import io
import json
import sys
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition, LLMResponseError
from fsm_llm.meta.builder import MetaBuilderAgent
from fsm_llm.meta.builder.session import _with_build_prompt
from fsm_llm.meta.builders.executables import (
    AGENT_CLOSING,
    workflow_targets,
)
from fsm_llm.meta.constants import (
    META_BUILD_CALL_FAILED,
    META_BUILD_PROMPT,
    MetaBuilderStates,
    MetaBuildOutcome,
    MetaContextKeys,
)
from fsm_llm.meta.definitions import ArtifactType, MetaBuilderConfig
from fsm_llm.meta.exceptions import BuilderError, MetaBuilderError, MetaValidationError
from fsm_llm.meta.prompts import build_response_format, build_welcome_message

from .conftest import (
    SCRIPTED_REPLY,
    ScriptedMetaLLM,
    agent_reply,
    assemble_reply,
    meta_registry,
    workflow_reply,
)

S = MetaBuilderStates
K = MetaContextKeys

# ---------------------------------------------------------------------------
# Build replies with real shapes (what a model returns for each schema)
# ---------------------------------------------------------------------------

_FSM_SPEC: dict[str, Any] = {
    "name": "SupportBot",
    "description": "Greets users, records their issue and says goodbye",
    "persona": "A patient support agent",
    "states": [
        {
            "state_id": "greeting",
            "description": "Greet the user",
            "purpose": "Welcome the user and ask how to help",
            "response_instructions": "Greet the user warmly",
        },
        {
            "state_id": "collect_issue",
            "description": "Record the issue",
            "purpose": "Find out what went wrong",
            "extraction_instructions": "Extract the issue as 'issue'",
            "response_instructions": "Confirm the issue back to the user",
        },
        {
            "state_id": "farewell",
            "description": "Say goodbye",
            "purpose": "Close the conversation",
            "response_instructions": "Thank the user and say goodbye",
        },
    ],
    "transitions": [
        {
            "from_state": "greeting",
            "target_state": "collect_issue",
            "description": "The user describes a problem",
        },
        {
            "from_state": "collect_issue",
            "target_state": "farewell",
            "description": "The issue is recorded",
        },
    ],
}

_WORKFLOW_SPEC: dict[str, Any] = {
    "name": "Notes pipeline",
    "description": "Analyses a text, criticises the analysis, then proposes ideas",
    "steps": [
        {"id": "think", "run": "reasoning.analytical", "reads": "input"},
        {"id": "critique", "run": "reasoning.critical", "reads": "think"},
        {"id": "ideas", "run": "reasoning.creative", "reads": "critique"},
    ],
}

_AGENT_SPEC: dict[str, Any] = {
    "name": "Researcher",
    "description": "Plans the research steps and answers the request",
    "extends": "plan_execute",
    "task_template": "Plan the research and answer: {{request}}",
    "options": {"max_replans": 1},
}


def _spec(base: dict[str, Any], **changes: Any) -> str:
    """``base`` with top-level ``changes`` (``None`` drops a key), as JSON."""
    spec = dict(base)
    for key, value in changes.items():
        if value is None:
            spec.pop(key, None)
        else:
            spec[key] = value
    return json.dumps(spec)


def _state(agent: MetaBuilderAgent) -> str:
    api, conversation_id = agent._session()
    return api.get_current_state(conversation_id)


def _data(agent: MetaBuilderAgent) -> dict[str, Any]:
    api, conversation_id = agent._session()
    return api.get_data(conversation_id)


def _build_prompt(request: Any) -> str:
    (message,) = request.messages
    assert message["role"] == "user"
    return message["content"]


# ---------------------------------------------------------------------------
# Interactive build of each artifact kind
# ---------------------------------------------------------------------------


class TestInteractiveBuildPerKind:
    """start -> collect -> (collect) -> build -> done, for each kind."""

    def test_fsm(self):
        llm = ScriptedMetaLLM(builds=[json.dumps(_FSM_SPEC)])
        agent = MetaBuilderAgent(llm_interface=llm)

        assert agent.start("I want a support chatbot") == SCRIPTED_REPLY
        assert _state(agent) == S.COLLECT
        assert agent.send("it greets, records the issue, says goodbye") == (
            SCRIPTED_REPLY
        )
        assert _state(agent) == S.COLLECT
        reply = agent.send("build it")

        assert reply.startswith("Build complete!")
        assert "SupportBot" in reply  # the review presentation
        assert agent.is_complete()
        assert _state(agent) == S.DONE
        # Two collect replies, one build: nothing else.
        assert [r.call_type for r in llm.requests] == ["completion"]
        assert len(llm.replies) == 2
        prompt = _build_prompt(llm.build_requests()[0])
        assert "I want a support chatbot" in prompt
        assert "records the issue" in prompt

        result = agent.get_result()
        assert result.artifact_type == ArtifactType.FSM
        assert result.is_valid and result.success
        assert result.conversation_turns == 2
        definition = FSMDefinition.model_validate(result.artifact)
        assert definition.initial_state == "greeting"
        assert set(definition.states) == {"greeting", "collect_issue", "farewell"}
        assert [t.target_state for t in definition.states["greeting"].transitions] == [
            "collect_issue"
        ]

    def test_workflow(self):
        llm = ScriptedMetaLLM(builds=[json.dumps(_WORKFLOW_SPEC)])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("a data pipeline that loads CSV files", artifact_type="workflow")
        agent.send("then summarise them and wait for approval")
        assert "Build complete!" in agent.send("build it")

        (build,) = llm.build_requests()
        assert build.response_format == build_response_format(
            ArtifactType.WORKFLOW, workflow_targets(meta_registry())
        )
        assert "Design a WORKFLOW" in _build_prompt(build)
        assert "- reasoning.analytical (reads: problem_statement)" in _build_prompt(
            build
        )
        result = agent.get_result()
        assert result.artifact_type == ArtifactType.WORKFLOW
        assert result.is_valid
        fsm = result.artifact["body"]["fsm"]
        states = fsm["states"]
        assert list(states) == ["think", "critique", "ideas", "done", "failed"]
        # Steps are chained in reply order; the first is the initial state.
        assert fsm["initial_state"] == "think"
        assert states["think"]["transitions"][0]["target_state"] == "critique"
        assert states["critique"]["call"]["inputs"] == {
            "problem_statement": {"var": "executable_think_answer"}
        }
        assert states["ideas"]["transitions"][0]["target_state"] == "done"

    def test_agent(self):
        llm = ScriptedMetaLLM(builds=[json.dumps(_AGENT_SPEC)])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start(
            "a research agent that answers questions from the web",
            artifact_type="agent",
        )
        assert "Build complete!" in agent.send("build it")

        result = agent.get_result()
        assert result.artifact_type == ArtifactType.AGENT
        assert result.is_valid
        assert result.artifact["body"] == {
            "extends": "plan_execute",
            "options": {"max_replans": 1},
        }
        assert result.artifact["contract"]["input_templates"] == {
            "task": f"Plan the research and answer: {{{{request}}}} {AGENT_CLOSING}"
        }

    def test_the_type_is_the_callers_and_a_message_never_changes_it(self):
        llm = ScriptedMetaLLM()
        agent = MetaBuilderAgent(llm_interface=llm)

        assert agent.start("a research agent with web search") == SCRIPTED_REPLY
        state = agent.get_internal_state()
        assert state["artifact_type"] == "fsm"  # nothing guesses a type from the words
        assert state["message_count"] == 1
        assert state["turn_count"] == 0  # start is not a send
        assert _state(agent) == S.COLLECT
        assert llm.requests == []  # the first message makes no model call but the reply

    def test_start_takes_the_callers_type_and_refuses_an_unknown_one(self):
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM())
        with pytest.raises(MetaBuilderError, match="Unknown artifact type"):
            agent.start("x", artifact_type="spreadsheet")
        assert agent._api is None  # nothing was started
        agent.start("x", artifact_type=ArtifactType.AGENT)
        assert agent.get_internal_state()["artifact_type"] == "agent"

    def test_start_without_a_message_makes_no_model_call(self):
        llm = ScriptedMetaLLM()
        agent = MetaBuilderAgent(llm_interface=llm)
        welcome = agent.start()
        for kind in ("FSM", "Workflow", "Agent"):
            assert kind in welcome
        assert llm.requests == [] and llm.replies == []
        assert _state(agent) == S.START

        # The first send is then the first message.
        agent.send("a research agent")
        assert agent.get_internal_state()["artifact_type"] == "fsm"
        assert _state(agent) == S.COLLECT


# ---------------------------------------------------------------------------
# The agent pattern: an enum of the build schema
# ---------------------------------------------------------------------------


class TestAgentBaseFromTheBuildSchema:
    def test_the_enum_is_in_the_request(self):
        llm = ScriptedMetaLLM(builds=[_spec(_AGENT_SPEC, options={})])
        result = MetaBuilderAgent(llm_interface=llm).run(
            "an agent that plans research steps and answers", artifact_type="agent"
        )

        # The base pattern rides the one build call.
        (build,) = llm.build_requests()
        schema = build.response_format["json_schema"]["schema"]
        assert schema["properties"]["extends"]["enum"] == ["plan_execute"]
        assert {"extends", "task_template"} <= set(schema["required"])
        assert result.artifact["body"] == {"extends": "plan_execute"}
        assert result.is_valid

    def test_a_missing_base_is_an_invalid_build_never_a_guess_from_the_request(self):
        llm = ScriptedMetaLLM(builds=[_spec(_AGENT_SPEC, extends=None)])
        result = MetaBuilderAgent(llm_interface=llm).run(
            "a debate agent for web research", artifact_type="agent"
        )
        assert result.is_valid is False
        assert result.validation_errors.count("The pattern to extend is required") == 1
        assert not any("Unknown pattern" in e for e in result.validation_errors)

    def test_an_unknown_base_is_an_invalid_build_that_names_the_valid_ones(self):
        llm = ScriptedMetaLLM(builds=[_spec(_AGENT_SPEC, extends="supervisor")])
        result = MetaBuilderAgent(llm_interface=llm).run(
            "an agent for web research", artifact_type="agent"
        )
        assert result.is_valid is False
        assert any(
            "Unknown pattern 'supervisor'" in e and "plan_execute" in e
            for e in result.validation_errors
        )


# ---------------------------------------------------------------------------
# A switch word changes nothing (plan 156336e1 step 7, D-017)
# ---------------------------------------------------------------------------


class TestNoTypeSwitch:
    def test_a_switch_word_is_collected_and_the_type_stays(self):
        llm = ScriptedMetaLLM(builds=[json.dumps(_FSM_SPEC)])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("I want a support chatbot")
        reply = agent.send("actually make it a research agent with web search")
        assert reply == SCRIPTED_REPLY
        assert _state(agent) == S.COLLECT
        assert agent.get_internal_state()["artifact_type"] == "fsm"

        assert "Build complete!" in agent.send("build it")
        (build,) = llm.build_requests()
        assert "Design a FSM" in _build_prompt(build)
        assert "research agent with web search" in _build_prompt(build)
        assert agent.get_result().artifact_type == ArtifactType.FSM

    def test_the_failed_builds_errors_stay_for_the_next_collect_reply(self):
        llm = ScriptedMetaLLM(builds=[_spec(_FSM_SPEC, states=[], transitions=[])])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("I want a support chatbot")
        failed = agent.send("build it")
        assert "At least one state is required" in failed
        assert _state(agent) == S.BUILD_FAILED

        agent.send("actually make it a data pipeline instead")
        assert _state(agent) == S.COLLECT
        assert agent.get_internal_state()["artifact_type"] == "fsm"
        assert "At least one state is required" in llm.replies[-1].system_prompt


# ---------------------------------------------------------------------------
# Failed build, more details, second build
# ---------------------------------------------------------------------------


class TestBuildRetry:
    def test_invalid_build_then_details_then_a_valid_build(self):
        llm = ScriptedMetaLLM(
            builds=[
                _spec(_FSM_SPEC, states=[], transitions=[]),
                json.dumps(_FSM_SPEC),
            ],
        )
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("I want a support chatbot")

        failed = agent.send("build it")
        assert failed.startswith("I couldn't complete the build yet:")
        assert "  - At least one state is required" in failed
        assert "say 'build it' again" in failed
        assert not agent.is_complete()
        assert _state(agent) == S.BUILD_FAILED
        assert _data(agent)[K.BUILD_OUTCOME] == MetaBuildOutcome.INVALID

        # The details go back to collect (build_failed -> collect, p900) and
        # its reply sees the validation errors.
        assert agent.send("greeting, collect_issue and farewell") == SCRIPTED_REPLY
        assert _state(agent) == S.COLLECT
        assert "At least one state is required" in llm.replies[-1].system_prompt

        assert "Build complete!" in agent.send("build it")
        assert _state(agent) == S.DONE
        first, second = llm.build_requests()
        # build entry cleared build_reply: the retry is a new model call, with
        # the details in its requirement.
        assert "collect_issue and farewell" not in _build_prompt(first)
        assert "collect_issue and farewell" in _build_prompt(second)
        assert agent.get_result().is_valid

    def test_build_again_straight_from_build_failed(self):
        llm = ScriptedMetaLLM(
            builds=[_spec(_FSM_SPEC, name=""), json.dumps(_FSM_SPEC)],
        )
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("I want a support chatbot")
        assert "FSM name is required" in agent.send("build it")
        # build_failed -> build (p10): no collect reply in between.
        replies_before = len(llm.replies)
        assert "Build complete!" in agent.send("build it")
        assert len(llm.replies) == replies_before
        assert len(llm.build_requests()) == 2

    def test_every_build_reply_gets_a_fresh_builder(self):
        """D-029 18.3: a retry assembles the new reply alone; nothing of the
        failed reply survives."""
        llm = ScriptedMetaLLM(
            builds=[
                _spec(_AGENT_SPEC, extends=None, name="First"),
                _spec(_AGENT_SPEC, options={}, name="Second"),
            ],
        )
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("an agent for web research", artifact_type="agent")
        assert "The pattern to extend is required" in agent.send("build it")
        assert "Build complete!" in agent.send("build it")
        artifact = agent.get_result().artifact
        assert artifact["name"] == "Second" and artifact["body"] == {
            "extends": "plan_execute"
        }


# ---------------------------------------------------------------------------
# Outages
# ---------------------------------------------------------------------------


class TestOutages:
    def test_run_raises_builder_error_chained_from_core(self):
        outage = LLMResponseError("provider unreachable")
        llm = ScriptedMetaLLM(builds=[outage])
        agent = MetaBuilderAgent(llm_interface=llm)
        with pytest.raises(BuilderError, match="provider unreachable") as excinfo:
            agent.run("a support chatbot")
        assert excinfo.value.__cause__ is outage
        assert not agent.is_complete()

    def test_send_records_the_failed_call_and_keeps_the_session_open(self):
        llm = ScriptedMetaLLM(
            builds=[LLMResponseError("provider unreachable"), json.dumps(_FSM_SPEC)],
        )
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("I want a support chatbot")

        reply = agent.send("build it")
        assert "The build call failed" in reply
        assert "provider unreachable" in reply
        assert "say 'build it' again" in reply
        assert not agent.is_complete()
        # D-023: the failure is the build state's result, so the FSM's own
        # edge took the session to build_failed.
        assert _state(agent) == S.BUILD_FAILED
        data = _data(agent)
        assert data[K.BUILD_REPLY]["kind"] == META_BUILD_CALL_FAILED
        assert data[K.BUILD_REPLY]["calls"] == []
        assert data[K.BUILD_OUTCOME] == MetaBuildOutcome.INVALID
        assert data[K.VALIDATION_ERRORS] == [data[K.BUILD_REPLY]["text"]]

        assert "Build complete!" in agent.send("build it")
        assert len(llm.build_requests()) == 2

    def test_collect_reply_outage_gives_the_canned_reply(self):
        llm = ScriptedMetaLLM(
            replies=[SCRIPTED_REPLY, LLMResponseError("provider unreachable")],
        )
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("a data pipeline that loads CSV files", artifact_type="workflow")

        reply = agent.send("it also writes a report")
        assert reply.endswith(_SENTENCE)
        assert "WORKFLOW" in reply
        assert not agent.is_complete()
        # The turn was rolled back, the requirement is kept: the next turn
        # carries both details.
        assert _state(agent) == S.COLLECT
        agent.send("and emails it")
        assert _data(agent)[K.REQUIREMENTS] == [
            "a data pipeline that loads CSV files",
            "it also writes a report",
            "and emails it",
        ]


# ---------------------------------------------------------------------------
# Session lifecycle: run vs send vs run_interactive, limits
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_run_builds_at_once_and_completes_even_when_invalid(self):
        llm = ScriptedMetaLLM(builds=[_spec(_FSM_SPEC, states=[], transitions=[])])
        agent = MetaBuilderAgent(llm_interface=llm)
        result = agent.run("a support chatbot, build it")

        # start -> build in one turn: no collect reply, one build call.
        assert llm.replies == []
        assert [r.call_type for r in llm.requests] == ["completion"]
        assert agent.is_complete()
        assert result.is_valid is False and result.success is False
        assert "At least one state is required" in result.validation_errors
        assert agent.get_result() is result
        # run is not a session: there is nothing to send to afterwards.
        with pytest.raises(MetaBuilderError, match="not been started"):
            agent.send("more")

    def test_send_after_completion_raises(self):
        llm = ScriptedMetaLLM(builds=[json.dumps(_FSM_SPEC)])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("I want a support chatbot")
        agent.send("build it")
        with pytest.raises(MetaBuilderError, match="already completed"):
            agent.send("one more state")
        assert len(llm.build_requests()) == 1

    def test_second_start_raises(self):
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM())
        agent.start()
        with pytest.raises(MetaBuilderError, match="already been started"):
            agent.start("again")

    def test_send_before_start_raises(self):
        llm = ScriptedMetaLLM()
        with pytest.raises(MetaBuilderError, match="not been started"):
            MetaBuilderAgent(llm_interface=llm).send("hello")
        assert llm.requests == []

    def test_max_turns(self):
        llm = ScriptedMetaLLM()
        agent = MetaBuilderAgent(
            config=MetaBuilderConfig(max_turns=2), llm_interface=llm
        )
        agent.start("I want a support chatbot")
        agent.send("it greets users")
        agent.send("and says goodbye")
        replies = len(llm.replies)
        with pytest.raises(MetaBuilderError, match=r"Maximum turns \(2\) exceeded"):
            agent.send("and records issues")
        assert len(llm.replies) == replies  # the refused turn made no call
        assert _data(agent)[K.REQUIREMENTS] == [
            "I want a support chatbot",
            "it greets users",
            "and says goodbye",
        ]

    def test_build_trigger_needs_the_whole_message_or_a_build_phrase(self):
        llm = ScriptedMetaLLM()
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("I want a support chatbot")
        agent.send("ok so it should greet people")  # "ok" inside: no build
        assert _state(agent) == S.COLLECT
        assert llm.build_requests() == []

    def test_run_interactive_until_complete(self, monkeypatch, capsys):
        llm = ScriptedMetaLLM(builds=[json.dumps(_FSM_SPEC)])
        inputs = iter(["a support chatbot", "   ", "build it"])
        monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
        agent = MetaBuilderAgent(llm_interface=llm)

        result = agent.run_interactive()

        out = capsys.readouterr().out
        assert "Workflow" in out  # the welcome text
        assert SCRIPTED_REPLY in out
        assert "Build complete!" in out
        assert result.is_valid
        assert result.artifact_type == ArtifactType.FSM
        # The blank line was skipped: two sends, not three.
        assert result.conversation_turns == 2

    def test_run_interactive_eof_returns_the_unfinished_result(
        self, monkeypatch, capsys
    ):
        llm = ScriptedMetaLLM()
        inputs = iter(["I want a support chatbot"])

        def _input(prompt: str = "") -> str:
            try:
                return next(inputs)
            except StopIteration:
                raise EOFError from None

        monkeypatch.setattr("builtins.input", _input)
        agent = MetaBuilderAgent(llm_interface=llm)

        result = agent.run_interactive()

        assert "Session ended by user." in capsys.readouterr().out
        assert not agent.is_complete()
        assert result.is_valid is False
        assert result.validation_errors == ["Builder was not initialized"]
        assert llm.build_requests() == []


# ---------------------------------------------------------------------------
# get_internal_state: the keys the monitor's builder page reads
# ---------------------------------------------------------------------------


class TestInternalStateForTheMonitor:
    _KEYS = frozenset(
        {
            "phase",
            "turn_count",
            "is_complete",
            "started",
            "message_count",
            "builder_progress",
            "builder_summary",
            "artifact_preview",
            "validation_errors",
            "is_valid",
        }
    )

    def test_through_a_failed_and_a_valid_build(self):
        llm = ScriptedMetaLLM(
            builds=[_spec(_FSM_SPEC, states=[], transitions=[]), json.dumps(_FSM_SPEC)],
        )
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("I want a support chatbot")

        state = agent.get_internal_state()
        assert self._KEYS | {"artifact_type"} <= set(state)
        assert state["phase"] == "collecting"
        assert state["artifact_type"] == "fsm"
        assert state["builder_progress"] is None  # no build yet

        agent.send("build it")
        state = agent.get_internal_state()
        assert state["phase"] == "collecting"
        assert state["turn_count"] == 1
        progress = state["builder_progress"]
        assert set(progress) == {
            "percentage",
            "completed",
            "total_required",
            "missing",
            "warnings",
            "repair_rounds_used",
            "repair_seconds",
        }
        assert progress["percentage"] < 100
        assert progress["missing"]
        assert "At least one state is required" in state["validation_errors"]
        assert state["is_valid"] is False
        assert state["artifact_preview"]["name"] == "SupportBot"
        assert "SupportBot" in state["builder_summary"]

        agent.send("build it")
        state = agent.get_internal_state()
        assert state["phase"] == "complete"
        assert state["is_complete"] is True
        assert state["is_valid"] is True
        assert state["validation_errors"] == []
        assert state["builder_progress"]["percentage"] == 100
        assert set(state["artifact_preview"]["states"]) == {
            "greeting",
            "collect_issue",
            "farewell",
        }
        # The state is JSON (the monitor sends it over HTTP).
        json.dumps(state)


# ---------------------------------------------------------------------------
# The workflow step-type enum (c1d5bfbc/D-010) on the conversation path
# ---------------------------------------------------------------------------


class TestWorkflowRunEnumInSession:
    def test_enum_reaches_the_session_build_request(self):
        llm = ScriptedMetaLLM(
            builds=[
                _spec(
                    _WORKFLOW_SPEC,
                    steps=[{"id": "load", "run": "teleport", "reads": "input"}],
                )
            ],
        )
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("a data pipeline that loads CSV files", artifact_type="workflow")
        reply = agent.send("build it")

        (build,) = llm.build_requests()
        run = build.response_format["json_schema"]["schema"]["properties"]["steps"][
            "items"
        ]["properties"]["run"]
        assert run["enum"] == [t.id for t in workflow_targets(meta_registry())]
        # A model that ignores the enum gets an invalid build, not a crash.
        assert "teleport" in reply
        assert not agent.is_complete()


# ---------------------------------------------------------------------------
# The build prompt closes every collect reply (D-024, D-025 of plan 944e2692)
# ---------------------------------------------------------------------------

_SENTENCE = "Say 'build it' when you're ready."
_NO_PROMPT = "A support bot with three states. Should it escalate to a human?"


class TestCollectReplyEndsWithTheBuildPrompt:
    """Step 13 live probe (qwen3.5:4b): 6 of 18 collect replies ended with the
    build prompt even with the sentence last in the instructions; the old
    driver's canned collect text always did. The driver now appends it."""

    def test_a_reply_without_the_sentence_gets_it_once_as_a_final_line(self):
        llm = ScriptedMetaLLM(replies=[_NO_PROMPT, _NO_PROMPT])
        agent = MetaBuilderAgent(llm_interface=llm)
        first = agent.start("I want a support chatbot")
        second = agent.send("it should greet the user first")
        for reply in (first, second):
            assert reply == f"{_NO_PROMPT}\n{_SENTENCE}"
            assert reply.count("build it") == 1
        assert _state(agent) == S.COLLECT

    def test_a_reply_that_already_ends_with_it_is_unchanged(self, subtests):
        for reply in [
            f"Noted. {_SENTENCE}",
            f"Noted. {_SENTENCE}  \n",
            "Noted. Say 'build it' when you're ready!",
            "Noted. Say ‘build it’ when you’re ready.",
            "Noted. **Say 'build it' when you're ready.**",
            "Noted. say 'build it' when you're  ready",
        ]:
            with subtests.test(reply=reply):
                llm = ScriptedMetaLLM(replies=[reply])
                agent = MetaBuilderAgent(llm_interface=llm)
                assert agent.start("I want a support chatbot") == reply

    def test_never_doubled_over_a_session(self):
        llm = ScriptedMetaLLM(replies=[_NO_PROMPT, f"Noted. {_SENTENCE}", _NO_PROMPT])
        agent = MetaBuilderAgent(llm_interface=llm)
        replies = [
            agent.start("I want a support chatbot"),
            agent.send("it should greet the user first"),
            agent.send("and record the issue"),
        ]
        for reply in replies:
            assert reply.endswith(_SENTENCE)
            assert reply.count(_SENTENCE) == 1

    def test_build_failed_and_done_replies_are_untouched(self):
        llm = ScriptedMetaLLM(
            builds=[_spec(_FSM_SPEC, name=""), json.dumps(_FSM_SPEC)],
            replies=[_NO_PROMPT],
        )
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("I want a support chatbot")
        failed = agent.send("build it")
        assert _state(agent) == S.BUILD_FAILED
        assert failed.startswith("I couldn't complete the build yet:")
        assert failed.endswith("then say 'build it' again.")
        assert _SENTENCE not in failed
        done = agent.send("build it")
        assert _state(agent) == S.DONE
        assert done.startswith("Build complete!")
        assert done.endswith("The artifact JSON has been generated.")
        assert _SENTENCE not in done

    def test_history_keeps_the_model_reply(self):
        """D-025: the appended line is driver UI text; core's history holds
        what the model wrote (no core API rewrites a stored reply)."""
        llm = ScriptedMetaLLM(replies=[_NO_PROMPT, _NO_PROMPT])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("I want a support chatbot")
        agent.send("it should greet the user first")
        api, conversation_id = agent._session()
        system = [
            e["system"]
            for e in api.get_conversation_history(conversation_id)
            if "system" in e
        ]
        assert system == [_NO_PROMPT, _NO_PROMPT]


_QUIZ_SPEC: dict[str, Any] = {
    "name": "Quiz",
    "description": "Asks one question and ends",
    "states": [
        {"state_id": "q1", "description": "Ask", "purpose": "Ask a question"},
        {"state_id": "end", "description": "End", "purpose": "Say goodbye"},
    ],
    "transitions": [
        {"from_state": "q1", "target_state": "end", "description": "Answered"}
    ],
}


_GOOD_JSON = json.dumps(_QUIZ_SPEC)


def _assemble(text: str) -> tuple[str, list[str]]:
    outcome, errors, _ = assemble_reply(ArtifactType.FSM, text)
    return outcome, errors


class TestBuildReplyReadsTheCoreJsonLadder:
    """F-AM-03 + F-XD-20: the reply is read by ``extract_json_from_text``."""

    def test_a_good_spec_in_prose_is_a_valid_build(self, subtests):
        for case_id, reply in zip(
            ["bare", "braces-before-fence", "two-objects", "braces-after"],
            [
                _GOOD_JSON,
                f"Sure, {{here}} you go:\n```json\n{_GOOD_JSON}\n```",
                f"{_GOOD_JSON} {json.dumps({'extra': 1})}",
                f"{_GOOD_JSON}\nLet me know if {{anything}} is wrong.",
            ],
            strict=True,
        ):
            with subtests.test(msg=case_id, reply=reply):
                assert _assemble(reply) == ("valid", [])

    def test_text_with_no_spec_is_an_invalid_build(self, subtests):
        """Core's last rung may read a phantom ``{"message": ...}``: still invalid."""
        for reply in [
            "I could not do that.",
            'I think the "message": "hello" is fine',
            "[1, 2]",
        ]:
            with subtests.test(reply=reply):
                outcome, errors = _assemble(reply)
                assert outcome == "invalid"
                assert errors


class TestAFailedStartLeavesTheSessionUsable:
    """F-AM-07: an internal fault in ``start_conversation`` is retryable."""

    def _fail_once(self, monkeypatch):
        real = API.start_conversation
        calls = {"n": 0}

        def flaky(self, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom")
            return real(self, *args, **kwargs)

        monkeypatch.setattr(API, "start_conversation", flaky)

    def test_start_can_be_retried(self, monkeypatch):
        self._fail_once(monkeypatch)
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM())
        with pytest.raises(RuntimeError, match="boom"):
            agent.start()
        assert agent.start() == build_welcome_message()
        assert agent.send("a quiz bot") == _with_build_prompt(SCRIPTED_REPLY)

    def test_send_still_says_not_started(self, monkeypatch):
        self._fail_once(monkeypatch)
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM())
        with pytest.raises(RuntimeError):
            agent.start()
        with pytest.raises(MetaBuilderError, match="not been started"):
            agent.send("hello")

    def test_run_closes_the_api_when_start_fails(self, monkeypatch):
        self._fail_once(monkeypatch)
        closed: list[bool] = []
        real_close = API.close
        monkeypatch.setattr(
            API, "close", lambda self: (closed.append(True), real_close(self))[1]
        )
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM())
        with pytest.raises(RuntimeError, match="boom"):
            agent.run("a quiz bot")
        assert closed == [True]


_GOOD_FSM = json.dumps(
    {
        "name": "Quiz",
        "description": "Asks one question and ends",
        "states": [
            {"state_id": "q1", "description": "Ask", "purpose": "Ask a question"},
            {"state_id": "end", "description": "End", "purpose": "Say goodbye"},
        ],
        "transitions": [
            {"from_state": "q1", "target_state": "end", "description": "Answered"}
        ],
    }
)


_GOOD_WORKFLOW = workflow_reply(
    ("load", "reasoning.analytical", "input"), name="Ingest"
)


_GOOD_AGENT = agent_reply("plan_execute", "Research: {{request}}", name="Researcher")


_GOOD = {"fsm": _GOOD_FSM, "workflow": _GOOD_WORKFLOW, "agent": _GOOD_AGENT}


# (artifact type, malformed reply, a field the error must name)
_MALFORMED: list[tuple[str, dict[str, Any], str]] = [
    (
        "fsm",
        {"name": "B", "states": [{"state_id": "a"}], "transitions": None},
        "transitions",
    ),
    ("fsm", {"name": "B", "states": None}, "states"),
    ("fsm", {"name": "B", "states": ["greet", "end"], "transitions": []}, "states.0"),
    (
        "fsm",
        {"name": "B", "states": [{"state_id": "a", "description": None}]},
        "states.0.description",
    ),
    ("fsm", {"name": 5, "states": [{"state_id": "a"}]}, "name"),
    (
        "fsm",
        {
            "name": "B",
            "states": [{"state_id": "a"}],
            "transitions": [{"from_state": 1}],
        },
        "transitions.0.from_state",
    ),
    ("workflow", {"name": "W", "steps": None}, "steps"),
    ("workflow", {"name": "W", "steps": ["load"]}, "steps.0"),
    ("workflow", {"name": "W", "steps": [{"id": "s", "run": 3}]}, "steps.0.run"),
    ("agent", {"name": "A", "extends": "plan_execute", "options": None}, "options"),
    ("agent", {"name": "A", "extends": "plan_execute", "options": ["x"]}, "options"),
    ("agent", {"name": ["A"], "extends": "plan_execute"}, "name"),
    ("agent", {"name": "A", "extends": 7}, "extends"),
]


_MALFORMED_IDS = [f"{kind}-{field}" for kind, _, field in _MALFORMED]


class TestMalformedBuildReplyIsAValidationError:
    def test_send_lands_in_build_failed_and_the_session_stays_usable(self, subtests):
        for case_id, (kind, reply, field) in zip(
            _MALFORMED_IDS, _MALFORMED, strict=True
        ):
            with subtests.test(msg=case_id, kind=kind, reply=reply, field=field):
                llm = ScriptedMetaLLM(builds=[json.dumps(reply), _GOOD[kind]])
                agent = MetaBuilderAgent(llm_interface=llm)
                agent.start("something to build", artifact_type=kind)

                failed = agent.send("build it")
                assert failed.startswith("I couldn't complete the build yet:")
                assert f"Build reply field '{field}'" in failed
                assert _state(agent) == S.BUILD_FAILED
                assert not agent.is_complete()
                assert _data(agent)[K.BUILD_OUTCOME] == MetaBuildOutcome.MALFORMED

                # A detail is a collect turn (no build call) ...
                assert agent.send("add more detail please") == SCRIPTED_REPLY
                assert _state(agent) == S.COLLECT
                assert len(llm.build_requests()) == 1
                # ... and the next build is a fresh model call that can succeed.
                assert agent.send("build it").startswith("Build complete!")
                assert agent.is_complete() and _state(agent) == S.DONE
                assert agent.get_result().is_valid

    def test_run_raises_its_documented_error(self, subtests):
        for case_id, (kind, reply, field) in zip(
            _MALFORMED_IDS, _MALFORMED, strict=True
        ):
            with subtests.test(msg=case_id, kind=kind, reply=reply, field=field):
                llm = ScriptedMetaLLM(builds=[json.dumps(reply)])
                agent = MetaBuilderAgent(llm_interface=llm)
                with pytest.raises(MetaValidationError) as excinfo:
                    agent.run("something to build", artifact_type=kind)
                assert any(f"'{field}'" in e for e in excinfo.value.errors)
                assert not agent.is_complete()

    def test_an_assembly_bug_routes_to_build_failed_too(self, monkeypatch):
        """Anything the handler raises (here a planted bug) is a failed build
        in ``send`` and ``BuilderError`` in ``run``, never a stuck session."""

        def broken(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("assembly bug")

        monkeypatch.setattr("fsm_llm.meta.builder.judge.assemble_reply", broken)
        llm = ScriptedMetaLLM(builds=[_GOOD_FSM, _GOOD_FSM])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("a quiz bot")
        reply = agent.send("build it")
        assert "could not be assembled" in reply
        assert _state(agent) == S.BUILD_FAILED
        assert agent.send("one more state") == SCRIPTED_REPLY

        with pytest.raises(BuilderError, match="assembly bug"):
            MetaBuilderAgent(llm_interface=llm).run("a quiz bot")

    def test_cli_prints_no_traceback(self, monkeypatch, capsys):
        import fsm_llm.meta.cli as cli

        bad = json.dumps(
            {"name": "B", "states": [{"state_id": "a"}], "transitions": None}
        )
        llm = ScriptedMetaLLM(builds=[bad])

        class Injected(MetaBuilderAgent):
            def __init__(self, config: Any = None, **kw: Any) -> None:
                super().__init__(config, llm_interface=llm, **kw)

        monkeypatch.setattr(cli, "MetaBuilderAgent", Injected)
        monkeypatch.setattr(sys, "stdin", io.StringIO("a greeting bot\nbuild it\n"))
        assert cli.main(["--model", "gpt-4o-mini"]) == 1
        captured = capsys.readouterr()
        assert "Build reply field 'transitions'" in captured.out
        assert "validation errors" in captured.err
        assert "Traceback" not in captured.out + captured.err


class TestNoSessionStateBesideTheFSM:
    def test_no_mirrored_fields_on_the_agent(self):
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM())
        agent.start("a research agent", artifact_type="agent")
        for name in ("_builder", "_artifact_type", "_complete", "_build_error"):
            assert not hasattr(agent, name), name

    def test_a_failed_builds_states_do_not_leak_into_the_retry(self):
        """Pass 6 concern 2 (probe3): build 1 returns ask/score with no edges,
        build 2 a valid q1 -> end; the retry used to keep ask/score and fail
        with orphaned states forever."""
        bad = json.dumps(
            {
                "name": "Quiz",
                "description": "d",
                "states": [
                    {"state_id": "ask", "description": "A", "purpose": "A"},
                    {"state_id": "score", "description": "B", "purpose": "B"},
                ],
                "transitions": [],
            }
        )
        llm = ScriptedMetaLLM(builds=[bad, _GOOD_FSM])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("a quiz bot")
        assert agent.send("build it").startswith("I couldn't complete the build")
        assert agent.send("build it").startswith("Build complete!")
        assert set(agent.get_result().artifact["states"]) == {"q1", "end"}

    def test_completion_is_the_done_state(self):
        llm = ScriptedMetaLLM(builds=[_GOOD_FSM])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("a quiz bot")
        assert not agent.is_complete()
        agent.send("build it")
        assert _state(agent) == S.DONE
        assert agent.is_complete()
        assert agent.get_internal_state()["phase"] == "complete"

    def test_build_outputs_live_in_context(self):
        llm = ScriptedMetaLLM(builds=[_GOOD_FSM])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("a quiz bot")
        agent.send("build it")
        data = _data(agent)
        assert data[K.ARTIFACT_TYPE] == "fsm"
        assert set(data[K.ARTIFACT]["states"]) == {"q1", "end"}
        assert data[K.BUILD_PROGRESS]["percentage"] == 100
        assert "Quiz" in data[K.BUILD_SUMMARY]
        state = agent.get_internal_state()
        assert state["artifact_preview"] == data[K.ARTIFACT]
        assert state["builder_progress"] == data[K.BUILD_PROGRESS]


class TestStartNeverBuilds:
    def test_start_collects_only(self, subtests):
        for message in ["ok", "build it", "Build a quiz bot and just generate it"]:
            with subtests.test(message=message):
                llm = ScriptedMetaLLM(builds=[_GOOD_FSM])
                agent = MetaBuilderAgent(llm_interface=llm)
                reply = agent.start(message)
                assert reply == SCRIPTED_REPLY
                assert llm.build_requests() == []
                assert _state(agent) == S.COLLECT
                assert not agent.is_complete()
                # The next trigger builds.
                assert agent.send("build it").startswith("Build complete!")

    def test_the_monitor_start_route_returns_no_artifact_and_send_works(
        self, monkeypatch
    ):
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        import fsm_llm.meta.builder as meta_module
        from fsm_llm.monitor.server import (
            app,
            builder_sessions,
            configure,
        )

        llm = ScriptedMetaLLM(builds=[_GOOD_FSM])

        class Injected(MetaBuilderAgent):
            def __init__(self, config: Any = None, **kw: Any) -> None:
                super().__init__(config, llm_interface=llm, **kw)

        monkeypatch.setattr(meta_module, "MetaBuilderAgent", Injected)
        configure()
        client = TestClient(app)
        try:
            started = client.post("/api/builder/start", json={"artifact_type": "fsm"})
            assert started.status_code == 200
            body = started.json()
            assert body["is_complete"] is False
            assert "artifact" not in body
            assert llm.build_requests() == []

            sent = client.post(
                "/api/builder/send",
                json={"session_id": body["session_id"], "message": "build it"},
            )
            assert sent.status_code == 200
            assert sent.json()["is_complete"] is True
            assert set(sent.json()["artifact"]["states"]) == {"q1", "end"}
        finally:
            builder_sessions._builder_store.sessions.clear()
            builder_sessions._builder_store.busy.clear()


class TestBuildPromptNeverDoubled:
    def test_a_reply_carrying_the_sentence_is_unchanged(self, subtests):
        for reply in [
            "Great. Say 'build it' when you're ready.",
            'Great. Say "build it" when you\'re ready.',
            "Great. Say “build it” when you’re ready.",
            "Great. Say ‘build it’ when you’re ready.",
            "Great. Say 'build it' when you are ready.",
            "Great. **Say 'build it' when you're ready.**",
            "Say 'build it' when you're ready.\n\nAlso, which tools should it use?",
            'Say "build it" when you\'re ready. Which tools should it use?',
        ]:
            with subtests.test(reply=reply):
                assert _with_build_prompt(reply) == reply

    def test_a_reply_without_it_gets_it_once_as_the_last_line(self, subtests):
        for reply in [
            "Which tools should it use?",
            "Say 'build' when you're ready.",  # not the sentence
            "",
        ]:
            with subtests.test(reply=reply):
                out = _with_build_prompt(reply)
                assert out.endswith(META_BUILD_PROMPT)
                assert out.count("build it") == 1

    def test_the_canned_fallback_ends_with_the_one_sentence(self):
        from fsm_llm.core.definitions import LLMResponseError

        llm = ScriptedMetaLLM(replies=[LLMResponseError("down")])
        reply = MetaBuilderAgent(llm_interface=llm).start(
            "a data pipeline", artifact_type="workflow"
        )
        assert reply.endswith(META_BUILD_PROMPT) and "WORKFLOW" in reply
        assert reply.count("build it") == 1


class TestKeywordHints:
    def test_build_trigger_with_a_negation_guard(self, subtests):
        for message, build in [
            ("don't build it yet, I want to add a scoring state", False),
            ("Don’t build it yet", False),
            ("do not build", False),
            ("please do not build it now", False),
            ("I don't like the name, build it", True),
            ("great, build it", True),
            ("rebuild it", True),
            ("ok", True),
        ]:
            with subtests.test(message=message, build=build):
                normalized = " ".join(message.replace("’", "'").split()).lower()
                assert MetaBuilderAgent._is_build_trigger(normalized) is build

    def test_a_negated_build_phrase_in_a_session_does_not_build(self):
        llm = ScriptedMetaLLM(builds=[_GOOD_FSM])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("a quiz bot")
        agent.send("Don't build it yet, I want to add a scoring state")
        assert llm.build_requests() == []
        assert _state(agent) == S.COLLECT


class TestNegationGovernsOnlyItsBuildPhrase:
    """Review round 2 (pass 9 W3, D-044 of plan 944e2692; RED on 1be35d7).

    Any negation earlier in the clause blocked the build phrase, so five
    ordinary build requests that built at e1f63a9 stopped building. A
    negation now blocks the phrase only when it governs it.
    """

    def test_pass9_false_negatives_build_again(self, subtests):
        for message in [
            "it's not perfect but build it",
            "please don't change anything and build it",
            "not a problem build it",
            "don't forget to build it",
            "why not build it",
        ]:
            with subtests.test(message=message):
                normalized = " ".join(message.split()).lower()
                assert MetaBuilderAgent._is_build_trigger(normalized) is True

    def test_a_governing_negation_still_blocks(self, subtests):
        for message in [
            "don't build it yet",
            "do not build",
            "do not build it",
            "do not ever build it",
            "never build it",
            "please don't just rebuild it",
        ]:
            with subtests.test(message=message):
                normalized = " ".join(message.split()).lower()
                assert MetaBuilderAgent._is_build_trigger(normalized) is False

    def test_a_session_builds_on_a_message_with_an_earlier_negation(self):
        llm = ScriptedMetaLLM(builds=[_GOOD_FSM])
        agent = MetaBuilderAgent(llm_interface=llm)
        agent.start("a quiz bot")
        agent.send("It's not perfect but build it")
        assert len(llm.build_requests()) == 1
        assert agent.is_complete()


# ---------------------------------------------------------------------------
# The repair loop in a session (plan 276ef57a, step 3, D-016)
# ---------------------------------------------------------------------------

from .test_meta_fsm import _bad, _clean, _hollow


def _repairing(llm: ScriptedMetaLLM, rounds: int = 2) -> MetaBuilderAgent:
    return MetaBuilderAgent(
        MetaBuilderConfig(model="m", max_repair_rounds=rounds), llm_interface=llm
    )


class TestRepairInTheSession:
    def test_a_build_turn_repairs_and_completes(self):
        llm = ScriptedMetaLLM(builds=[_bad(1), _clean()])
        agent = _repairing(llm)
        agent.start("a bot that asks a size")
        assert agent.send("build it").startswith("Build complete!")
        assert _state(agent) == S.DONE
        assert len(llm.build_requests()) == 2
        result = agent.get_result()
        assert result.is_valid and result.repair_rounds_used == 1
        assert result.repair_seconds >= 0.0
        assert [m["role"] for m in llm.build_requests()[1].messages] == [
            "user",
            "assistant",
            "user",
        ]

    def test_a_user_build_after_a_repaired_one_starts_with_no_history(self):
        llm = ScriptedMetaLLM(builds=[_bad(1), _bad(2), _bad(3), _clean()])
        agent = _repairing(llm)
        agent.start("a bot that asks a size")
        failed = agent.send("build it")
        assert failed.startswith("I couldn't complete the build yet:")
        assert "gone3" in failed and _state(agent) == S.BUILD_FAILED
        assert len(llm.build_requests()) == 3  # the call and its two rounds
        assert agent.send("build it").startswith("Build complete!")
        fourth = llm.build_requests()[3]
        assert [m["role"] for m in fourth.messages] == ["user"]  # nothing carried over
        assert agent.get_result().repair_rounds_used == 0

    def test_an_outage_in_a_round_leaves_the_session_in_build_failed_with_the_last_build(
        self,
    ):
        llm = ScriptedMetaLLM(builds=[_bad(1), LLMResponseError("down"), _clean()])
        agent = _repairing(llm)
        agent.start("a bot that asks a size")
        failed = agent.send("build it")
        assert failed.startswith("I couldn't complete the build yet:")
        assert "gone1" in failed  # the last build's errors, not the outage
        assert _state(agent) == S.BUILD_FAILED and not agent.is_complete()
        assert len(llm.build_requests()) == 2
        assert agent.send("build it").startswith("Build complete!")  # still usable

    def test_a_first_call_outage_is_recorded_as_before(self):
        llm = ScriptedMetaLLM(builds=[LLMResponseError("down"), _clean()])
        agent = _repairing(llm)
        agent.start("a bot that asks a size")
        assert "The build call failed" in agent.send("build it")
        assert _state(agent) == S.BUILD_FAILED
        assert agent.send("build it").startswith("Build complete!")

    def test_warnings_repaired_in_the_session_end_in_done(self):
        llm = ScriptedMetaLLM(builds=[_hollow(), _clean()])
        agent = _repairing(llm)
        agent.start("a bot that asks a size")
        assert agent.send("build it").startswith("Build complete!")
        assert agent.get_result().validation_warnings == []

    def test_the_monitor_view_reports_a_repaired_build_as_valid(self):
        llm = ScriptedMetaLLM(builds=[_hollow(), _hollow(), _hollow()])
        agent = _repairing(llm)
        agent.start("a bot that asks a size")
        agent.send("build it")
        state = agent.get_internal_state()
        assert state["is_valid"] and state["phase"] == "complete"
        assert state["builder_progress"]["repair_rounds_used"] == 2
