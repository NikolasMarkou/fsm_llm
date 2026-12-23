"""MetaBuilderAgent conversations, by behaviour, through the meta FSM and core.

Every test drives the real ``build_meta_builder_fsm()`` on a core ``API``
through the public driver (``start``/``send``/``run``/``run_interactive``)
with a scripted ``LLMInterface`` (``ScriptedMetaLLM``): the build call and
the collect reply (Pass 2) are answered from queues, so each test states which
model calls a conversation makes and what the user sees. The FSM state is read through the core ``API`` the agent drives.

Path under test: ``start -> collect`` (or ``-> request`` when the first message asks for the
build), ``collect -> request`` on a build trigger, ``request -> build -> judge``, then
``judge -> done`` on a valid artifact, ``-> build`` while a repair round is open, else
``-> build_failed``, and ``build_failed -> request | collect``. The artifact type is the caller's.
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
from fsm_llm.meta.builders.executables import (
    AGENT_CLOSING,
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

from .conftest import (
    SCRIPTED_REPLY,
    ScriptedMetaLLM,
    agent_reply,
    assemble_reply,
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
        # the collect prompt lists the context in insertion order: its bytes hold this one
        collect = llm.replies[0].system_prompt
        assert collect.index('"requirements":') < collect.index('"artifact_type":')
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

    def test_start_takes_the_callers_type_and_refuses_an_unknown_one(self):
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM())
        with pytest.raises(MetaBuilderError, match="Unknown artifact type"):
            agent.start("x", artifact_type="spreadsheet")
        assert agent._api is None  # nothing was started
        agent.start("x", artifact_type=ArtifactType.AGENT)
        assert agent.get_internal_state()["artifact_type"] == "agent"


# ---------------------------------------------------------------------------
# The agent pattern: an enum of the build schema
# ---------------------------------------------------------------------------


class TestAgentBaseFromTheBuildSchema:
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
        # entering build blanked its own record: the retry is a new model call,
        # with the details in its requirement.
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
        # build_failed -> request (p20): no collect reply in between.
        replies_before = len(llm.replies)
        assert "Build complete!" in agent.send("build it")
        assert len(llm.replies) == replies_before
        assert len(llm.build_requests()) == 2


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
        # The failure is the build state's result, so the document's own
        # edge took the session to build_failed.
        assert _state(agent) == S.BUILD_FAILED
        data = _data(agent)
        assert data[K.BUILD_REPLY]["kind"] == META_BUILD_CALL_FAILED
        assert data[K.BUILD_REPLY]["calls"] == []
        assert data[K.BUILD_OUTCOME] == MetaBuildOutcome.INVALID
        assert data[K.VALIDATION_ERRORS] == [data[K.BUILD_REPLY]["text"]]

        assert "Build complete!" in agent.send("build it")
        assert len(llm.build_requests()) == 2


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


# ---------------------------------------------------------------------------
# The build prompt closes every collect reply (D-024, D-025 of plan 944e2692)
# ---------------------------------------------------------------------------

_SENTENCE = "Say 'build it' when you're ready."
_NO_PROMPT = "A support bot with three states. Should it escalate to a human?"


class TestCollectReplyEndsWithTheBuildPrompt:
    """Step 13 live probe (qwen3.5:4b): 6 of 18 collect replies ended with the
    build prompt even with the sentence last in the instructions; the old
    driver's canned collect text always did. The driver now appends it."""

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
        """Anything the judge primitive raises (here a planted bug) is a failed build
        in ``send`` and ``BuilderError`` in ``run``, never a stuck session. The engine keeps
        the text of a tool's exception out of its record, so the error names the reason."""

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

        with pytest.raises(BuilderError, match=r"could not be assembled \(unexpected"):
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


class TestBuildPromptNeverDoubled:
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


class TestNegationGovernsOnlyItsBuildPhrase:
    """Review round 2 (pass 9 W3, D-044 of plan 944e2692; RED on 1be35d7).

    Any negation earlier in the clause blocked the build phrase, so five
    ordinary build requests that built at e1f63a9 stopped building. A
    negation now blocks the phrase only when it governs it.
    """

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


# ---------------------------------------------------------------------------
# The repair loop in a session (plan 276ef57a, step 3, D-016)
# ---------------------------------------------------------------------------

from .test_meta_fsm import _bad, _clean


def _repairing(llm: ScriptedMetaLLM, rounds: int = 2) -> MetaBuilderAgent:
    return MetaBuilderAgent(
        MetaBuilderConfig(model="m", max_repair_rounds=rounds), llm_interface=llm
    )


class TestRepairInTheSession:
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
