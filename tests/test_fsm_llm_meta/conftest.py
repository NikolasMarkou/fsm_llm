from __future__ import annotations

import functools
import json
from typing import Any

import pytest

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.definitions import ArtifactType, MetaBuilderConfig
from fsm_llm.agents.meta_builder.assembly import AssemblyMixin
from fsm_llm.agents.meta_builders import FSMArtifactBuilder
from fsm_llm.agents.meta_builders.executables import (
    Draft,
    agent_bases,
    bases_lookup,
    default_registry,
    workflow_targets,
)
from fsm_llm.core.definitions import (
    CompletionRequest,
    CompletionResponse,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.llm import LLMInterface
from tests.conftest import block_network

SCRIPTED_REPLY = "Noted. Say 'build it' when you're ready."


class ScriptedMetaLLM(LLMInterface):
    """A scripted ``LLMInterface`` for the meta-builder FSM's two call kinds.

    Contract (shared by every meta test file that drives the FSM):

    - ``builds``: answers to every ``complete`` call (the build), in
      order: a reply text, or an exception instance the call raises. An
      exhausted queue raises ``IndexError`` (an unexpected build call).
    - ``replies``: answers to ``generate_response`` (Pass 2, the collect
      reply), in order: a text or an exception instance. An exhausted queue
      answers ``SCRIPTED_REPLY``.

    Every request is recorded: ``requests`` (``complete``), ``replies`` and
    ``reply_script`` (``generate_response``).
    """

    def __init__(
        self,
        *,
        builds: list[Any] | None = None,
        replies: list[Any] | None = None,
    ) -> None:
        self.builds = list(builds or [])
        self.reply_script = list(replies or [])
        self.requests: list[CompletionRequest] = []
        self.replies: list[ResponseGenerationRequest] = []

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.requests.append(request)
        build = self.builds.pop(0)
        if isinstance(build, BaseException):
            raise build
        return CompletionResponse(kind="final", text=build)

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        self.replies.append(request)
        reply = self.reply_script.pop(0) if self.reply_script else SCRIPTED_REPLY
        if isinstance(reply, BaseException):
            raise reply
        return ResponseGenerationResponse(message=reply, message_type="response")

    def build_requests(self) -> list[CompletionRequest]:
        return list(self.requests)


@pytest.fixture(autouse=True)
def _offline_network(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Refuse IPv4/IPv6 connects (``tests.conftest.block_network``)."""
    block_network(monkeypatch, request.node)


def _offline_completion(*args, **kwargs):
    raise RuntimeError("offline")


@pytest.fixture(autouse=True)
def _single_build_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows written for one build call keep their single call: a config that does not set
    ``max_repair_rounds`` has none here (the product default is 2). The rows of the repair
    loop set it explicitly (plan 276ef57a, step 3)."""
    monkeypatch.setattr(MetaDefaults, "MAX_REPAIR_ROUNDS", 0)


@pytest.fixture
def offline_llm(monkeypatch):
    """Make every LLM call from MetaBuilderAgent fail at once, with no network.

    Every call of the agent goes through core's LLM layer, whose one send
    binding is ``fsm_llm.llm.providers.litellm.completion`` (bound at import, so patching
    ``litellm.completion`` would not reach it). The agent then gives its canned
    collect replies.
    """
    monkeypatch.setattr("fsm_llm.llm.providers.litellm.completion", _offline_completion)


@pytest.fixture
def fsm_builder() -> FSMArtifactBuilder:
    """Fresh FSM builder."""
    return FSMArtifactBuilder()


@functools.cache
def meta_registry() -> ExecutableRegistry:
    """The built-in executables (patterns, presets, strategies), loaded once per process."""
    return default_registry()


def assemble_reply(
    artifact_type: ArtifactType,
    text: str,
    roles: RoleFacts | None = None,
) -> tuple[str, list[str], Draft]:
    """One build reply assembled over the built-in allow-lists, as the judge does:
    ``(outcome, errors, draft)`` with ``errors`` the items the assembly refused, then the errors
    of the assembled document (empty for a malformed reply, which assembles nothing)."""
    registry = meta_registry()
    targets = (
        workflow_targets(registry)
        if artifact_type == ArtifactType.WORKFLOW
        else agent_bases(registry)
        if artifact_type == ArtifactType.AGENT
        else ()
    )
    lookup = bases_lookup(registry) if artifact_type == ArtifactType.AGENT else None
    outcome, errors, draft = AssemblyMixin._assemble(
        artifact_type, text, roles, targets, lookup
    )
    return outcome, [*errors, *draft.errors], draft


def workflow_reply(*steps: tuple[str, str, str], name: str = "Flow") -> str:
    """A scripted workflow build reply: ``steps`` are ``(id, run, reads)``."""
    return json.dumps(
        {
            "name": name,
            "description": "d",
            "steps": [{"id": i, "run": r, "reads": x} for i, r, x in steps],
        }
    )


def agent_reply(
    extends: str = "plan_execute",
    task: str = "Plan this: {{request}}",
    options: dict[str, Any] | None = None,
    name: str = "Planner",
) -> str:
    """A scripted agent build reply."""
    return json.dumps(
        {
            "name": name,
            "description": "d",
            "extends": extends,
            "task_template": task,
            "options": options or {},
        }
    )


@pytest.fixture
def populated_fsm_builder() -> FSMArtifactBuilder:
    """FSM builder with some states and transitions already added."""
    b = FSMArtifactBuilder()
    b.set_overview("GreetingBot", "A simple greeting bot", persona="Friendly assistant")
    b.add_state("greeting", "Greet the user", "Welcome the user and ask their name")
    b.add_state(
        "ask_name",
        "Ask for name",
        "Extract user name",
        extraction_instructions="Extract the user's name",
        response_instructions="Greet them by name",
    )
    b.add_state("farewell", "Say goodbye", "End the conversation")
    b.add_transition("greeting", "ask_name", "User responds to greeting")
    b.add_transition(
        "ask_name",
        "farewell",
        "Name has been collected",
        conditions=[
            {"description": "Name is set", "logic": {"has_context": "user_name"}}
        ],
    )
    return b


@pytest.fixture
def meta_config() -> MetaBuilderConfig:
    """Default test config."""
    return MetaBuilderConfig(
        model="gpt-4o-mini",
        temperature=0.5,
        max_tokens=1000,
        max_turns=20,
    )
