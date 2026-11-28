from __future__ import annotations

"""Tests for MetaBuilderAgent — agentic architecture."""

import json
import socket

import pytest

from fsm_llm.agents.constants import META_BUILD_PROMPT
from fsm_llm.agents.definitions import (
    ArtifactType,
    MetaBuilderConfig,
    MetaBuilderResult,
)
from fsm_llm.agents.exceptions import (
    BuilderError,
    MetaBuilderError,
    MetaValidationError,
)
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.agents.meta_builder.hints import _normalize_message
from fsm_llm.agents.meta_prompts import artifact_schema
from fsm_llm.core.definitions import AgentError, CompletionResponse, LLMResponseError

from .conftest import ScriptedMetaLLM


class TestOfflineNetworkGuard:
    """E4: the meta conftest refuses TCP, loopback included."""

    def test_connect_to_loopback_refused(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(ConnectionRefusedError, match="network blocked"):
                client.connect(server.getsockname())
        finally:
            client.close()
            server.close()


class TestSchemaEchoRejection:
    """DECISION plan_2026-05-30_26c9510a/D-001 [STALE] — a JSON-schema echo must be
    rejected, not silently assembled into an empty 'Unnamed FSM' stub."""

    def test_detects_schema_echo(self):
        # The exact shape observed in the meta_from_spec eval failure.
        assert MetaBuilderAgent._is_schema_echo(
            {"type": "object", "properties": {}, "required": []}
        )
        assert MetaBuilderAgent._is_schema_echo({"properties": {"name": {}}})
        assert MetaBuilderAgent._is_schema_echo({"$schema": "...", "type": "object"})

    def test_concrete_specs_are_not_echoes(self):
        assert not MetaBuilderAgent._is_schema_echo(
            {"name": "Bot", "states": [{"state_id": "start"}]}
        )
        assert not MetaBuilderAgent._is_schema_echo(
            {"name": "Flow", "steps": [{"step_id": "s1"}]}
        )
        assert not MetaBuilderAgent._is_schema_echo(
            {"name": "Agent", "tools": [{"name": "search"}]}
        )

    def test_run_raises_on_schema_echo(self):
        # The build call echoes a schema.
        echo = json.dumps({"type": "object", "properties": {}, "required": ["name"]})
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM(builds=[echo]))
        with pytest.raises(MetaValidationError, match="JSON schema"):
            agent.run("build a bot")


class TestMetaAgentInit:
    def test_default_config(self):
        agent = MetaBuilderAgent()
        assert agent.meta_config.temperature == 0.7
        assert agent.meta_config.max_turns == 50

    def test_custom_config(self):
        config = MetaBuilderConfig(model="gpt-4o", max_turns=10)
        agent = MetaBuilderAgent(config=config)
        assert agent.meta_config.model == "gpt-4o"

    def test_removed_output_path_is_rejected(self):
        """output_path was removed; since D-012 of plan 06a5ec0a the configs are
        extra="forbid", so an old caller gets an error naming the key."""
        from pydantic import ValidationError

        assert "output_path" not in MetaBuilderConfig.model_fields
        with pytest.raises(ValidationError, match="output_path"):
            MetaBuilderConfig(output_path="x")

    def test_initial_state(self):
        agent = MetaBuilderAgent()
        assert not agent.is_complete()
        assert agent.get_internal_state()["started"] is False
        assert agent.get_internal_state()["builder_progress"] is None


class TestMetaAgentLifecycle:
    def test_send_before_start_raises(self):
        agent = MetaBuilderAgent()
        with pytest.raises(MetaBuilderError, match="not been started"):
            agent.send("hello")

    def test_get_result_before_complete_raises(self):
        agent = MetaBuilderAgent()
        with pytest.raises(MetaBuilderError, match="not complete"):
            agent.get_result()


class TestTypeDetection:
    """The keyword type the driver writes as ``keyword_type`` (used when the
    classification gives no type)."""

    def test_fsm_aliases(self):
        agent = MetaBuilderAgent()
        for text in [
            "build a chatbot",
            "create an FSM",
            "conversation bot",
            "state machine for support",
        ]:
            result = agent._detect_type_fallback(text)
            assert result == ArtifactType.FSM, f"'{text}' should resolve to FSM"

    def test_workflow_aliases(self):
        agent = MetaBuilderAgent()
        for text in [
            "build a workflow",
            "data pipeline",
            "automation process",
            "ETL steps",
        ]:
            result = agent._detect_type_fallback(text)
            assert result == ArtifactType.WORKFLOW, (
                f"'{text}' should resolve to WORKFLOW"
            )

    def test_agent_aliases(self):
        agent = MetaBuilderAgent()
        for text in [
            "build an agent with tools",
            "react pattern",
            "research agent",
        ]:
            result = agent._detect_type_fallback(text)
            assert result == ArtifactType.AGENT, f"'{text}' should resolve to AGENT"

    def test_unknown_defaults_to_fsm(self):
        agent = MetaBuilderAgent()
        assert (
            agent._detect_type_fallback("build something amazing") == ArtifactType.FSM
        )

    def test_just_build_defaults_to_fsm(self):
        agent = MetaBuilderAgent()
        assert agent._detect_type_fallback("just build it") == ArtifactType.FSM


class TestBuildTrigger:
    """Test that build trigger phrases are detected."""

    def test_build_triggers(self):
        for phrase in ["build it", "go", "done", "approve", "yes", "lgtm"]:
            assert MetaBuilderAgent._is_build_trigger(phrase), (
                f"'{phrase}' should trigger build"
            )

    def test_non_triggers(self):
        for phrase in ["add a state", "I want 3 states", "change the name"]:
            assert not MetaBuilderAgent._is_build_trigger(phrase), (
                f"'{phrase}' should not trigger build"
            )


class TestInternalState:
    def test_initial_state(self):
        agent = MetaBuilderAgent()
        state = agent.get_internal_state()
        assert state["phase"] == "collecting"
        assert state["turn_count"] == 0
        assert state["builder_summary"] is None


class TestMetaAgentOutput:
    def test_output_module_imports(self):
        from fsm_llm.agents.meta_output import (
            format_artifact_json,
            format_summary,
            save_artifact,
        )

        assert callable(format_artifact_json)
        assert callable(format_summary)
        assert callable(save_artifact)

    def test_format_artifact_json(self):
        from fsm_llm.agents.meta_output import format_artifact_json

        result = format_artifact_json({"name": "test", "states": {}})
        assert '"name": "test"' in result

    def test_format_summary(self):
        from fsm_llm.agents.meta_output import format_summary

        result = MetaBuilderResult(
            artifact_type=ArtifactType.FSM,
            artifact={"name": "Bot"},
            is_valid=True,
            conversation_turns=5,
        )
        summary = format_summary(result)
        assert "fsm" in summary
        assert "Bot" in summary
        assert "5" in summary

    def test_save_artifact(self, tmp_path):
        from fsm_llm.agents.meta_output import save_artifact

        artifact = {"name": "test", "states": {}}
        path = save_artifact(artifact, tmp_path / "test.json")
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert '"name": "test"' in content

    def test_save_artifact_resolves_dotdot_segments(self, tmp_path):
        """save_artifact trusts its caller and writes to the resolved path."""
        from fsm_llm.agents.meta_output import save_artifact

        artifact = {"name": "test", "states": {}}
        raw = tmp_path / "a" / "b" / ".." / ".." / "out" / "test.json"
        path = save_artifact(artifact, raw)
        expected = (tmp_path / "out" / "test.json").resolve()
        assert path == expected
        assert ".." not in path.parts
        assert expected.exists()
        assert '"name": "test"' in expected.read_text(encoding="utf-8")


class TestMetaAgentImports:
    def test_main_imports(self):
        import fsm_llm.agents

        assert hasattr(fsm_llm.agents, "MetaBuilderAgent")
        assert hasattr(fsm_llm.agents, "FSMArtifactBuilder")
        assert hasattr(fsm_llm.agents, "WorkflowArtifactBuilder")
        assert hasattr(fsm_llm.agents, "AgentArtifactBuilder")
        assert hasattr(fsm_llm.agents, "ArtifactType")
        assert hasattr(fsm_llm.agents, "MetaBuilderConfig")
        assert hasattr(fsm_llm.agents, "MetaBuilderResult")
        assert hasattr(fsm_llm.agents, "MetaBuilderError")
        assert hasattr(fsm_llm.agents, "create_builder_tools")
        assert hasattr(fsm_llm.agents, "create_fsm_tools")

    def test_version(self):
        from fsm_llm.agents import __version__

        assert isinstance(__version__, str)


class TestBuildResult:
    """The result is read from the conversation's context (D-029 18.3)."""

    def test_build_result_from_a_valid_build(self):
        from fsm_llm.agents.meta_builders import FSMArtifactBuilder

        builder = FSMArtifactBuilder()
        builder.set_overview("Bot", "A bot")
        builder.add_state("start", "Start", "Begin")
        builder.set_initial_state("start")
        result = MetaBuilderAgent()._result_from(
            {
                "artifact_type": "fsm",
                "artifact": builder.to_dict(),
                "build_outcome": "valid",
                "validation_errors": [],
            }
        )
        assert result.artifact_type == ArtifactType.FSM
        assert result.is_valid and result.success
        assert "Bot" in result.artifact_json
        assert result.final_context["artifact_type"] == "fsm"

    def test_build_result_with_no_build(self):
        result = MetaBuilderAgent()._result_from({})
        assert result.success is False
        assert result.is_valid is False


@pytest.mark.usefixtures("offline_llm")
class TestStartSendFlow:
    """Test the turn-by-turn conversation flow."""

    def test_start_with_message_detects_type(self):
        agent = MetaBuilderAgent()
        response = agent.start("build me a chatbot")
        # The canned reply names the keyword type; the failed turn was rolled
        # back, so the conversation has no type yet (no mirror on the agent).
        assert "FSM" in response
        assert "artifact_type" not in agent.get_internal_state()
        assert agent.get_internal_state()["started"] is True

    def test_start_without_message_shows_welcome(self):
        agent = MetaBuilderAgent()
        response = agent.start()
        assert "FSM" in response
        assert "Workflow" in response
        assert "Agent" in response


class TestCreateBuilder:
    def test_creates_fsm_builder(self):
        from fsm_llm.agents.meta_builders import FSMArtifactBuilder

        agent = MetaBuilderAgent()
        builder = agent._create_builder(ArtifactType.FSM)
        assert isinstance(builder, FSMArtifactBuilder)

    def test_creates_workflow_builder(self):
        from fsm_llm.agents.meta_builders import WorkflowArtifactBuilder

        agent = MetaBuilderAgent()
        builder = agent._create_builder(ArtifactType.WORKFLOW)
        assert isinstance(builder, WorkflowArtifactBuilder)

    def test_creates_agent_builder(self):
        from fsm_llm.agents.meta_builders import AgentArtifactBuilder

        agent = MetaBuilderAgent()
        builder = agent._create_builder(ArtifactType.AGENT)
        assert isinstance(builder, AgentArtifactBuilder)


class TestFewShotFSMExample:
    """Step 25 (META-06): the FSM few-shot example in the extraction prompt is
    a valid FSM. A model that copies it must get a loadable definition with
    its transition kept (the example once pointed at an undeclared state)."""

    def test_copied_example_builds_a_loadable_fsm(self):
        import re

        from fsm_llm.core.definitions import FSMDefinition

        class _EchoExample(ScriptedMetaLLM):
            def complete(self, request):
                if request.call_type == "classification":
                    return super().complete(request)
                self.requests.append(request)
                prompt = request.messages[-1]["content"]
                match = re.search(r"Example:\n(\{.*\})\n", prompt)
                assert match, prompt
                return CompletionResponse(kind="final", text=match.group(1))

        llm = _EchoExample()
        result = MetaBuilderAgent(llm_interface=llm).run("a greeter")

        prompt = llm.build_requests()[0].messages[-1]["content"]
        spec = json.loads(re.search(r"Example:\n(\{.*\})\n", prompt).group(1))
        declared = {s["state_id"] for s in spec["states"]}
        for trans in spec["transitions"]:
            assert trans["from_state"] in declared
            assert trans["target_state"] in declared

        assert result.is_valid
        assert result.validation_errors == []
        definition = FSMDefinition.model_validate(result.artifact)
        edges = [
            (sid, t.target_state)
            for sid, state in definition.states.items()
            for t in state.transitions
        ]
        assert edges == [
            (t["from_state"], t["target_state"]) for t in spec["transitions"]
        ]


class TestLlmCallProviderFailure:
    """F-03 / SC-10 — a provider failure of the build call used to be turned
    into ``""``, making a total outage indistinguishable from a model that
    answered with nothing. It must raise ``BuilderError`` (an ``AgentError``
    subclass) chained from core's ``LLMResponseError`` (which chains the
    provider exception).

    DECISION plan-2026-07-20T040150-876e7164/D-006 [STALE].
    """

    def test_provider_failure_raises_builder_error_chained(self, monkeypatch):
        provider_error = RuntimeError("provider unreachable")

        def _explode(**kwargs):
            raise provider_error

        # The one send binding of core's LLM layer: classifier and build call.
        monkeypatch.setattr("fsm_llm.llm.providers.litellm.completion", _explode)
        agent = MetaBuilderAgent(config=MetaBuilderConfig(model="gpt-4o-mini"))
        with pytest.raises(BuilderError) as excinfo:
            agent.run("design an FSM")

        # Wraps to the package root, never to core's FSMError surface (I-5).
        assert isinstance(excinfo.value, AgentError)
        assert isinstance(excinfo.value.__cause__, LLMResponseError)
        assert excinfo.value.__cause__.__cause__ is provider_error

    def test_provider_failure_does_not_return_a_result(self):
        """The exact inverse defect: the un-fixed source returned a stub."""
        llm = ScriptedMetaLLM(builds=[LLMResponseError("provider unreachable")])
        agent = MetaBuilderAgent(llm_interface=llm)
        result = None
        try:
            result = agent.run("design an FSM")
        except BuilderError:
            pass
        assert result is None, "provider failure must not be reported as an answer"
        assert not agent.is_complete()

    def test_empty_answer_is_an_invalid_build_not_an_error(self):
        """`""` keeps its one true meaning — the model answered with nothing.
        Pins that the fix did not turn a legitimate empty answer into an error."""
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM(builds=[""]))
        result = agent.run("say nothing")
        assert result.is_valid is False
        assert agent.is_complete()

    @pytest.mark.usefixtures("offline_llm")
    def test_collect_response_fallback_survives_the_raise(self):
        """A-5 census pin (decisions.md D-007 of 876e7164). A provider failure of
        the collect reply keeps the session open with the canned reply."""
        agent = MetaBuilderAgent()
        reply = agent.start("I want a support bot")

        assert reply.endswith(META_BUILD_PROMPT)
        assert reply.strip() != ""
        assert not agent.is_complete()


class TestWorkflowStepTypeEnum:
    """DECISION plan-2026-09-24T091842-c1d5bfbc/D-010: the workflow extraction
    schema constrains ``step_type`` to ``WorkflowArtifactBuilder.VALID_STEP_TYPES`` at
    extraction time, and the enum survives into the ``response_format`` that
    is actually sent (and into Ollama's ``format`` grammar)."""

    @staticmethod
    def _step_type_prop(schema: dict) -> dict:
        return schema["properties"]["steps"]["items"]["properties"]["step_type"]

    def test_schema_step_type_is_the_valid_set(self):
        from fsm_llm.agents.meta_builders import WorkflowArtifactBuilder

        prop = self._step_type_prop(artifact_schema(ArtifactType.WORKFLOW))
        assert prop["type"] == "string"
        assert prop["enum"] == sorted(WorkflowArtifactBuilder.VALID_STEP_TYPES)

    def test_enum_reaches_response_format_and_ollama_format(self, monkeypatch):
        from litellm.llms.ollama.chat.transformation import OllamaChatConfig

        from fsm_llm.agents.meta_builders import WorkflowArtifactBuilder

        sent: list[dict] = []
        spec = {
            "name": "Flow",
            "description": "A flow",
            "workflow_id": "wf1",
            "steps": [
                {
                    "step_id": "s1",
                    "step_type": "auto_transition",
                    "name": "Start",
                    "description": "Begin",
                }
            ],
        }

        class _Msg:
            content = json.dumps(spec)

        class _Choice:
            message = _Msg()

        class _Resp:
            choices = (_Choice(),)

        def _completion(**kwargs):
            sent.append(kwargs)
            if kwargs["response_format"]["json_schema"]["name"] != "artifact_spec":
                raise RuntimeError("classifier offline: keyword type is used")
            return _Resp()

        monkeypatch.setattr("fsm_llm.llm.providers.litellm.completion", _completion)
        agent = MetaBuilderAgent(
            config=MetaBuilderConfig(model="ollama_chat/qwen3.5:4b")
        )
        result = agent.run("build a flow")
        assert result.artifact_type == ArtifactType.WORKFLOW

        builds = [
            kw
            for kw in sent
            if kw["response_format"]["json_schema"]["name"] == "artifact_spec"
        ]
        assert len(builds) == 1
        response_format = builds[0]["response_format"]
        schema = response_format["json_schema"]["schema"]
        expected = sorted(WorkflowArtifactBuilder.VALID_STEP_TYPES)
        assert self._step_type_prop(schema)["enum"] == expected

        mapped = OllamaChatConfig().map_openai_params(
            {"response_format": response_format},
            {},
            "qwen3.5:4b",
            False,
        )
        assert self._step_type_prop(mapped["format"])["enum"] == expected


_FSM_SPEC = json.dumps(
    {
        "name": "Bot",
        "description": "A support bot",
        "states": [
            {"state_id": "start", "description": "Greet", "purpose": "Greet"},
            {"state_id": "end", "description": "Bye", "purpose": "Close"},
        ],
        "transitions": [
            {"from_state": "start", "target_state": "end", "description": "Done"}
        ],
    }
)


class TestRunsThroughCore:
    """Plan 944e2692 step 11 (D-011): ``MetaBuilderAgent`` drives the meta FSM
    on a core ``API``. Every model call goes through the conversation's LLM
    interface (an injected one included); the agent makes no call of its own.
    On the parent commit an injected ``llm_interface`` was ignored and every
    call went to ``litellm.completion``."""

    @pytest.fixture
    def provider_calls(self, monkeypatch) -> list[dict]:
        calls: list[dict] = []

        def _record(**kwargs):
            calls.append(kwargs)
            raise RuntimeError("no provider call expected")

        monkeypatch.setattr("litellm.completion", _record)
        monkeypatch.setattr("fsm_llm.llm.providers.litellm.completion", _record)
        return calls

    def test_run_sends_every_call_to_the_injected_interface(self, provider_calls):
        from fsm_llm.agents.meta_prompts import (
            build_artifact_prompt,
            build_response_format,
        )

        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_FSM_SPEC])
        task = "A support bot that greets users"
        result = MetaBuilderAgent(llm_interface=llm).run(task)

        assert provider_calls == []
        assert [r.call_type for r in llm.requests] == ["classification", "completion"]
        assert llm.replies == []  # no state on the run path speaks
        assert task in json.dumps(llm.requests[0].messages)
        (build,) = llm.build_requests()
        assert build.messages == [
            {"role": "user", "content": build_artifact_prompt(ArtifactType.FSM, task)}
        ]
        assert build.response_format == build_response_format(ArtifactType.FSM)
        assert build.tools is None
        assert result.is_valid
        assert result.artifact["name"] == "Bot"

    def test_session_sends_every_call_to_the_injected_interface(self, provider_calls):
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_FSM_SPEC])
        agent = MetaBuilderAgent(llm_interface=llm)

        reply = agent.start("I want a support chatbot")
        assert reply == "Noted. Say 'build it' when you're ready."
        assert agent.send("with a greeting and a goodbye") == reply
        assert "Build complete!" in agent.send("build it")

        assert provider_calls == []
        assert [r.call_type for r in llm.requests] == ["classification", "completion"]
        assert len(llm.replies) == 2  # the two collect replies (Pass 2)
        assert agent.is_complete()
        assert agent.get_result().is_valid

    def test_config_timeout_reaches_the_interface(self):
        agent = MetaBuilderAgent(config=MetaBuilderConfig(timeout_seconds=42.0))
        agent.start()
        assert agent._api is not None
        assert agent._api.llm_interface.timeout == 42.0

    @pytest.mark.parametrize("kwarg", ["model", "temperature", "max_tokens", "hitl"])
    def test_config_owned_and_misplaced_kwargs_are_refused(self, kwarg):
        with pytest.raises(TypeError, match=kwarg):
            MetaBuilderAgent(**{kwarg: 1})

    def test_module_has_no_direct_litellm_use(self):
        from pathlib import Path

        from fsm_llm.agents import meta_builder

        # ``meta_builder`` is a package since step 90 of plan d454fd62:
        # ``inspect.getsource`` of it reads only the facade, so read every module.
        modules = sorted(Path(meta_builder.__file__).parent.glob("*.py"))
        assert {p.stem for p in modules} >= {
            "__init__",
            "agent",
            "assembly",
            "handlers",
            "hints",
            "results",
            "runs",
            "session",
            "specs",
        }
        for path in modules:
            assert "litellm" not in path.read_text(encoding="utf-8"), path.name
        assert not hasattr(MetaBuilderAgent, "_llm_call")


class TestMetaBuilderThroughCreateAgent:
    """F-AB-01: a plain AgentConfig reaching the meta pattern becomes a
    MetaBuilderConfig; unset fields keep the meta defaults."""

    def test_create_agent_plain_config_becomes_meta_config(self):
        from fsm_llm.agents import create_agent
        from fsm_llm.agents.definitions import AgentConfig

        agent = create_agent("meta_builder", config=AgentConfig(model="x"))
        assert isinstance(agent.meta_config, MetaBuilderConfig)
        assert agent.meta_config.model == "x"
        assert agent.meta_config.max_turns == 50
        assert agent.meta_config.temperature == 0.7
        assert agent.meta_config.max_tokens == 4096

    def test_explicit_plain_fields_are_kept(self):
        from fsm_llm.agents.definitions import AgentConfig

        agent = MetaBuilderAgent(
            config=AgentConfig(model="x", temperature=0.2, max_tokens=100)
        )
        assert agent.meta_config.temperature == 0.2
        assert agent.meta_config.max_tokens == 100
        assert agent.meta_config.max_turns == 50

    def test_meta_config_is_kept_as_is(self):
        config = MetaBuilderConfig(model="x", max_turns=3)
        assert MetaBuilderAgent(config=config).meta_config is config

    def test_builder_start_and_send_do_not_raise_attribute_error(self):
        from fsm_llm.agents import ConfiguredAgentBuilder

        agent = (
            ConfiguredAgentBuilder().set_pattern("meta_builder").set_model("m").build()
        )
        assert agent.meta_config.temperature == 0.7
        assert agent.meta_config.max_tokens == 4096
        agent.start()
        agent.send("a chatbot")

    def test_builder_accepts_max_turns_and_keeps_explicit_temperature(self):
        from fsm_llm.agents import ConfiguredAgentBuilder

        agent = (
            ConfiguredAgentBuilder()
            .set_pattern(" Meta_Builder ")
            .set_temperature(0.2)
            .set_config_option("max_turns", 3)
            .build()
        )
        assert agent.meta_config.max_turns == 3
        assert agent.meta_config.temperature == 0.2
        assert agent.meta_config.max_tokens == 4096

    def test_create_agent_meta_builder_with_prompt_cache_is_refused(self):
        """F-AM-05: the plain config's non-default unread field reaches
        ``from_agent_config`` and is refused (the parent accepted and ignored it)."""
        from pydantic import ValidationError

        from fsm_llm.agents import create_agent
        from fsm_llm.agents.definitions import AgentConfig

        with pytest.raises(ValidationError, match="enable_prompt_cache"):
            create_agent(
                "meta_builder", config=AgentConfig(model="x", enable_prompt_cache=True)
            )

    def test_configured_builder_default_meta_build_still_works(self):
        """Guard: the meta-builder refusal compares values, never ``model_fields_set``
        (a host may set an unread field at its default); the builder still builds."""
        from fsm_llm.agents import ConfiguredAgentBuilder

        agent = (
            ConfiguredAgentBuilder()
            .set_pattern("meta_builder")
            .set_model("m")
            .set_config_option("max_turns", 3)
            .build()
        )
        assert agent.meta_config.max_turns == 3
        assert agent.meta_config.enable_prompt_cache is False

    def test_builder_other_patterns_still_reject_max_turns(self):
        from fsm_llm.agents import ConfiguredAgentBuilder
        from fsm_llm.core.definitions import BuildError

        with pytest.raises(BuildError):
            (
                ConfiguredAgentBuilder()
                .set_pattern("react")
                .set_config_option("max_turns", 3)
                .build()
            )


def _trigger(message: str) -> bool:
    return MetaBuilderAgent._is_build_trigger(_normalize_message(message))


class TestTriggersTolerateTrailingPunctuation:
    """F-AM-01: "Done." builds as "done" does."""

    @pytest.mark.parametrize(
        "message",
        ["Done.", "ok!", "make it.", "go!", "ship it!", "finish.", "approve.",
         "Yes!!", "lgtm...", "ok ?", "build now!"],
    )  # fmt: skip
    def test_a_trigger_with_trailing_punctuation_builds(self, message):
        assert _trigger(message)

    @pytest.mark.parametrize(
        "message",
        ["don't build it yet", "done with the first state, thanks.", "no.",
         "okay then", "go on and add a state.", "yes, but add a state!"],
    )  # fmt: skip
    def test_punctuation_does_not_turn_other_messages_into_triggers(self, message):
        assert not _trigger(message)


_AGENT_MODULE_OF = {
    "HintsMixin": "hints",
    "HandlersMixin": "handlers",
    "AssemblyMixin": "assembly",
    "RunMixin": "runs",
    "SessionMixin": "session",
    "ResultsMixin": "results",
}
_METHODS_OF = {
    "hints": ["_is_build_trigger", "_is_type_switch", "_detect_type_fallback", "_turn_hints"],
    "handlers": ["_create_api", "_enter_classify", "_resolve_artifact_type", "_write_build_request", "_judge_build_reply"],
    "assembly": ["_assemble_reply", "_assemble_fsm", "_assemble_workflow", "_assemble_agent", "_set_agent_type", "_is_schema_echo", "_create_builder"],
    "runs": ["run", "_advance_build", "_build_loop", "_repair_text", "_keep_build"],
    "session": ["start", "send", "_session", "_session_data", "_turn", "_build_turn", "_record_failed_build", "_collect_fallback"],
    "results": ["is_complete", "get_result", "get_internal_state", "run_interactive", "_result_from"],
}  # fmt: skip


class TestMetaBuilderAgentPackageLayout:
    """``agents/meta_builder.py`` is a package at the same dotted path (step 90 of
    plan d454fd62): ``MetaBuilderAgent`` is a shell over six mixins."""

    def test_the_facade_exports_exactly_the_two_public_names(self):
        import fsm_llm.agents.meta_builder as facade

        assert facade.__all__ == ["MetaBuilderAgent", "MetaBuilderConfig"]
        assert facade.MetaBuilderAgent is MetaBuilderAgent
        assert facade.MetaBuilderConfig is MetaBuilderConfig
        namespace: dict = {}
        exec("from fsm_llm.agents.meta_builder import *", namespace)
        assert {"MetaBuilderAgent", "MetaBuilderConfig"} <= set(namespace)
        assert "_normalize_message" not in namespace

    def test_the_agent_is_a_shell_over_six_mixins_each_in_its_module(self):
        mro = MetaBuilderAgent.__mro__
        assert MetaBuilderAgent.__module__ == "fsm_llm.agents.meta_builder.agent"
        mixins = mro[1:-2]
        assert [c.__name__ for c in mixins] == list(_AGENT_MODULE_OF)
        for cls in mixins:
            assert cls.__module__ == (
                f"fsm_llm.agents.meta_builder.{_AGENT_MODULE_OF[cls.__name__]}"
            ), cls.__name__
        surface = mro[-2]
        assert surface.__name__ == "_MetaBuilderSurface"
        # the declarations are for mypy only: a runtime no-op
        assert [n for n in vars(surface) if not n.startswith("__")] == []

    def test_the_shell_defines_only_its_constructor(self):
        public = {n for n in vars(MetaBuilderAgent) if not n.startswith("__")}
        assert public == set()
        assert "__init__" in vars(MetaBuilderAgent)

    def test_every_method_is_defined_by_the_mixin_that_owns_it(self):
        import importlib

        for module, names in _METHODS_OF.items():
            mixin = next(
                getattr(
                    importlib.import_module(f"fsm_llm.agents.meta_builder.{module}"), c
                )
                for c, m in _AGENT_MODULE_OF.items()
                if m == module
            )
            assert {n for n in vars(mixin) if not n.startswith("__")} == set(names), (
                module
            )

    def test_a_private_name_is_imported_from_its_module_not_the_facade(self):
        import fsm_llm.agents.meta_builder as facade
        from fsm_llm.agents.meta_builder import hints, names, session, specs

        assert hints._normalize_message is _normalize_message
        assert hints._TYPE_ALIASES["workflow"] == "workflow"
        assert callable(session._with_build_prompt)
        assert specs._SPEC_MODELS[ArtifactType.FSM].__name__ == "_FSMSpec"
        assert names._TYPE_VALUES == {"fsm", "workflow", "agent"}
        for name in (
            "_normalize_message",
            "_TYPE_ALIASES",
            "_with_build_prompt",
            "_S",
            "_K",
            "API",
            "logger",
        ):
            assert not hasattr(facade, name), name

    def test_every_decision_anchor_sits_with_the_code_it_constrains(self):
        from pathlib import Path

        import fsm_llm.agents.meta_builder as facade

        root = Path(facade.__file__).parent
        for module, token in (
            ("hints", "944e2692/D-044"),
            ("handlers", "944e2692/D-023"),
            ("handlers", "944e2692/D-035"),
            ("assembly", "26c9510a/D-001"),
            ("runs", "876e7164/D-006"),
            ("session", "944e2692/D-025"),
            ("session", "944e2692/D-023"),
        ):
            assert token in (root / f"{module}.py").read_text(encoding="utf-8"), (
                module,
                token,
            )

    def test_a_log_record_is_named_after_its_module(self):
        from loguru import logger

        names: list[str] = []
        logger.enable("fsm_llm")
        sink = logger.add(lambda m: names.append(m.record["name"]), level="DEBUG")
        try:
            MetaBuilderAgent._resolve_artifact_type({})
            MetaBuilderAgent._write_build_request({"artifact_type": "fsm"})
            MetaBuilderAgent._assemble_reply(
                MetaBuilderAgent._create_builder(ArtifactType.FSM),
                ArtifactType.FSM,
                "no json at all",
                "",
            )
        finally:
            logger.remove(sink)
            logger.disable("fsm_llm")
        assert [n for n in names if n.startswith("fsm_llm.agents.")] == [
            "fsm_llm.agents.meta_builder.handlers",
            "fsm_llm.agents.meta_builder.handlers",
            "fsm_llm.agents.meta_builder.assembly",
        ]


class TestHandlersAndAssemblyOnContexts:
    """What the handlers and the assembly do on a context, with no conversation
    (the old suite reached them only through whole sessions): each edge below was
    found by a mutation that only the step-90 differential saw."""

    def test_the_classify_entry_stashes_the_type_and_clears_the_build(self):
        delta = MetaBuilderAgent._enter_classify(
            {
                "artifact_type": "workflow",
                "artifact": {"a": 1},
                "build_reply": {"kind": "final"},
                "requirements": ["keep"],
            }
        )
        assert delta == {
            "artifact": None,
            "build_reply": None,
            "_previous_artifact_type": "workflow",
        }

    def test_the_classify_exit_prefers_the_classified_then_the_previous_then_the_keyword(
        self,
    ):
        resolve = MetaBuilderAgent._resolve_artifact_type
        assert resolve({"artifact_type": "agent"}) == {
            "artifact_type": "agent",
            "_previous_artifact_type": None,
        }
        both = {
            "artifact_type": "unknown",
            "_previous_artifact_type": "workflow",
            "keyword_type": "agent",
        }
        assert resolve(both)["artifact_type"] == "workflow"
        assert (
            resolve({"keyword_type": "agent", "_previous_artifact_type": "x"})[
                "artifact_type"
            ]
            == "agent"
        )
        assert resolve({"keyword_type": "x"})["artifact_type"] == "fsm"
        # the stash is spent: it is cleared on every exit
        assert resolve(both)["_previous_artifact_type"] is None
        assert resolve({})["_previous_artifact_type"] is None

    def test_a_duplicate_tool_name_is_added_once_and_the_first_description_wins(self):
        builder = MetaBuilderAgent._create_builder(ArtifactType.AGENT)
        spec = {
            "name": "A",
            "description": "d",
            "agent_type": "react",
            "tools": [
                {"name": "web", "description": "first"},
                {"name": "web", "description": "second"},
                {"name": "read", "description": "third"},
            ],
        }
        outcome, errors = MetaBuilderAgent._assemble_reply(
            builder, ArtifactType.AGENT, json.dumps(spec), ""
        )
        assert [t["name"] for t in builder.to_dict()["tools"]] == ["web", "read"]
        assert builder.to_dict()["tools"][0]["description"] == "first"
        assert errors == []
        assert outcome == "valid"

    def test_without_a_reply_pattern_the_first_pattern_in_alphabetical_order_named_wins(
        self,
    ):
        builder = MetaBuilderAgent._create_builder(ArtifactType.AGENT)
        MetaBuilderAgent._set_agent_type(builder, None, "a react agent or a debate")
        assert builder.to_dict()["agent_type"] == "debate"
        MetaBuilderAgent._set_agent_type(builder, None, "use the plan execute pattern")
        assert builder.to_dict()["agent_type"] == "plan_execute"
        # a bad pattern in the reply falls back to the requirement
        builder = MetaBuilderAgent._create_builder(ArtifactType.AGENT)
        MetaBuilderAgent._set_agent_type(builder, "nonsense", "a reflexion agent")
        assert builder.to_dict()["agent_type"] == "reflexion"

    def test_a_session_with_an_api_and_no_conversation_id_is_refused(self):
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM())
        agent._api = object()  # type: ignore[assignment]
        with pytest.raises(MetaBuilderError):
            agent._session()
        assert agent._session_data() == {}

    def test_a_field_of_the_wrong_type_is_reported_with_its_path(self):
        builder = MetaBuilderAgent._create_builder(ArtifactType.FSM)
        outcome, errors = MetaBuilderAgent._assemble_reply(
            builder,
            ArtifactType.FSM,
            json.dumps({"name": "Bot", "states": [{"state_id": 5}]}),
            "",
        )
        assert outcome == "malformed"
        assert errors == [
            "Build reply field 'states.0.state_id': Input should be a valid string"
        ]
        outcome, errors = MetaBuilderAgent._assemble_reply(
            builder, ArtifactType.FSM, json.dumps({"states": ["x"]}), ""
        )
        assert errors == ["Build reply field 'states.0': Input should be an object"]
