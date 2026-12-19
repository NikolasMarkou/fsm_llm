from __future__ import annotations

"""Tests for MetaBuilderAgent — agentic architecture."""

import json
import socket

import pytest

from fsm_llm.core.definitions import AgentError, LLMResponseError
from fsm_llm.meta.builder import MetaBuilderAgent, assembly
from fsm_llm.meta.builder.hints import _normalize_message
from fsm_llm.meta.constants import META_BUILD_PROMPT
from fsm_llm.meta.definitions import ArtifactType, MetaBuilderConfig
from fsm_llm.meta.exceptions import BuilderError, MetaBuilderError, MetaValidationError

from .conftest import (
    ScriptedMetaLLM,
    assemble_reply,
    workflow_reply,
)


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

    def test_run_raises_on_schema_echo(self):
        # The build call echoes a schema.
        echo = json.dumps({"type": "object", "properties": {}, "required": ["name"]})
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM(builds=[echo]))
        with pytest.raises(MetaValidationError, match="JSON schema"):
            agent.run("build a bot")


class TestMetaAgentInit:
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


class TestBuildTrigger:
    """Test that build trigger phrases are detected."""


class TestInternalState:
    def test_initial_state(self):
        agent = MetaBuilderAgent()
        state = agent.get_internal_state()
        assert state["phase"] == "collecting"
        assert state["turn_count"] == 0
        assert state["builder_summary"] is None


class TestBuildResult:
    """The result is read from the conversation's context (D-029 18.3)."""


@pytest.mark.usefixtures("offline_llm")
class TestStartSendFlow:
    """Test the turn-by-turn conversation flow."""


class TestFewShotFSMExample:
    """Step 25 (META-06): the FSM few-shot example in the extraction prompt is
    a valid FSM. A model that copies it must get a loadable definition with
    its transition kept (the example once pointed at an undeclared state)."""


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


class TestWorkflowRunEnum:
    """DECISION plan-2026-09-24T091842-c1d5bfbc/D-010: the response format constrains ``run`` to the
    ids of the allow-list (the grammar that steers a small model off an id that is not allowed),
    and the enum survives into the ``response_format`` that is actually sent (and into Ollama's
    ``format`` grammar)."""

    @staticmethod
    def _run_prop(schema: dict) -> dict:
        return schema["properties"]["steps"]["items"]["properties"]["run"]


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

    def test_config_timeout_reaches_the_interface(self):
        agent = MetaBuilderAgent(config=MetaBuilderConfig(timeout_seconds=42.0))
        agent.start()
        assert agent._api is not None
        assert agent._api.llm_interface.timeout == 42.0

    def test_config_owned_and_misplaced_kwargs_are_refused(self, subtests):
        for kwarg in ["model", "temperature", "max_tokens", "hitl"]:
            with subtests.test(kwarg=kwarg):
                with pytest.raises(TypeError, match=kwarg):
                    MetaBuilderAgent(**{kwarg: 1})


class TestMetaBuilderConstruction:
    """``MetaBuilderAgent(config=)`` takes a ``MetaBuilderConfig`` (plan f2de25c6 D-016: a plain
    ``AgentSettings`` is refused, see ``test_standalone_models.py``). It is no agent pattern:
    ``create_agent`` does not build it (plan b437dce8 D-017)."""

    def test_start_and_send_do_not_raise_attribute_error(self):
        agent = MetaBuilderAgent(config=MetaBuilderConfig(model="m"))
        agent.start()
        agent.send("a chatbot")


def _trigger(message: str) -> bool:
    return MetaBuilderAgent._is_build_trigger(_normalize_message(message))


class TestTriggersTolerateTrailingPunctuation:
    """F-AM-01: "Done." builds as "done" does."""


_AGENT_MODULE_OF = {
    "HintsMixin": "hints",
    "HandlersMixin": "handlers",
    "RunMixin": "runs",
    "SessionMixin": "session",
    "ResultsMixin": "results",
}
_METHODS_OF = {
    "hints": ["_is_build_trigger", "_turn_hints"],
    "handlers": ["_create_api", "_targets_for", "_lookup", "_write_build_request", "_judge_build_reply"],
    "runs": ["arun", "run", "_advance_build", "_build_loop", "_repair_text", "_keep_build"],
    "session": ["start", "send", "_session", "_session_data", "_turn", "_build_turn", "_record_failed_build", "_collect_fallback"],
    "results": ["is_complete", "get_result", "get_draft", "get_internal_state", "run_interactive", "_result_from"],
}  # fmt: skip


class TestMetaBuilderAgentPackageLayout:
    """``meta/builder.py`` is a package at the same dotted path (step 90 of
    plan d454fd62): ``MetaBuilderAgent`` is a shell over five mixins."""

    def test_every_decision_anchor_sits_with_the_code_it_constrains(self):
        from pathlib import Path

        import fsm_llm.meta.builder as facade

        root = Path(facade.__file__).parent
        for module, token in (
            ("hints", "944e2692/D-044"),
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
            MetaBuilderAgent._write_build_request({"artifact_type": "fsm"})
            assembly.assemble_reply(ArtifactType.FSM, "no json at all")
        finally:
            logger.remove(sink)
            logger.disable("fsm_llm")
        assert [n for n in names if n.startswith("fsm_llm.meta.")] == [
            "fsm_llm.meta.builder.handlers",
            "fsm_llm.meta.builder.assembly",
        ]


class TestHandlersAndAssemblyOnContexts:
    """What the handlers and the assembly do on a context, with no conversation
    (the old suite reached them only through whole sessions): each edge below was
    found by a mutation that only the step-90 differential saw."""

    def test_a_repeated_step_id_is_an_error_and_the_first_step_stays(self):
        reply = workflow_reply(
            ("web", "reasoning.analytical", "input"),
            ("web", "reasoning.critical", "input"),
            ("read", "reasoning.creative", "web"),
        )
        outcome, errors, draft = assemble_reply(ArtifactType.WORKFLOW, reply)
        states = draft.document["body"]["fsm"]["states"]
        assert [s for s in states if s not in ("done", "failed")] == ["web", "read"]
        assert states["web"]["call"]["target"] == "reasoning.analytical"
        assert len(errors) == 1 and errors[0].startswith("Step #1 'web':")
        assert outcome == "invalid"

    def test_a_session_with_an_api_and_no_conversation_id_is_refused(self):
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM())
        agent._api = object()  # type: ignore[assignment]
        with pytest.raises(MetaBuilderError):
            agent._session()
        assert agent._session_data() == {}
