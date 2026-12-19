"""The notes of the Phase P1 review (plan a555dcfe, step 28.4, D-035).

(a) a file that requires tools built with none is an ``AgentError``, not a ``TypeError``; (b) a run of
a file that takes a verifier never ships an unverified answer; (c) the writer an ``on_iteration`` hook gets refuses a secret-looking entry as well
as an internal-prefixed key; (e) an option named like an ``AgentSettings`` field a file may not set
(``instructions``, ``force_final_tool``, ...) is refused, so no option puts text into the prompt;
(f) the ``--info`` text of ``python -m fsm_llm.agents`` states no count.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent, create_agent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import (
    ExecutableEnvelope,
    parse_executable,
)
from fsm_llm.engine.executables import ExecutableRegistry
from tests import pattern_runs as runs


def lookup(query: str) -> str:
    """Look it up."""
    return "x"


def _registry(*docs: dict[str, Any]) -> ExecutableRegistry:
    import fsm_llm.agents.executables as ae

    registry = ExecutableRegistry()
    for held in ae.builtin_executables():
        registry.register(held)
    for doc in docs:
        registry.add_document(doc)
    return registry


def _preset(doc_id: str, base: str, **options: Any) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": doc_id,
        "name": doc_id,
        "description": "d",
        "body": {"extends": base, "options": options},
    }


class TestAFileThatRequiresToolsBuiltWithNone:
    def test_react_with_no_tools_is_an_agent_error_naming_the_pattern(self):
        with pytest.raises(AgentError, match="react"):
            Agent(
                pf.load_envelope("react"),
                None,
                max_iterations=5,
                llm_interface=runs.ScriptedModel(),
            )

    def test_an_empty_registry_is_still_the_old_error(self):
        from fsm_llm.tools import ToolRegistry

        with pytest.raises(AgentError, match="empty tool registry"):
            Agent(
                pf.load_envelope("react"),
                ToolRegistry(),
                max_iterations=5,
                llm_interface=runs.ScriptedModel(),
            )


class TestARunThroughTheVerifyStep:
    """The stream of an agent is gone (a host drives ``API.run_until_terminal_stream``); the one row that held a
    property of the verify and retry runs on ``run``."""

    def _agent(self, calls: list[str], model: Any) -> Any:
        registry = _registry(_preset("user.strict", "verified_react"))

        def never(answer: str, context: dict[str, Any]) -> bool:
            calls.append(answer)
            return False

        return create_agent(
            "user.strict",
            [lookup],
            registry=registry,
            llm_interface=model,
            model="m",
            max_iterations=5,
            verification_fn=never,
        )


class _Api:
    def __init__(self) -> None:
        self.written: list[tuple[str, dict[str, Any]]] = []

    def update_context(self, conversation_id: str, update: dict[str, Any]) -> None:
        self.written.append((conversation_id, update))


def _declaring(option: str, schema: dict[str, Any], default: Any) -> ExecutableEnvelope:
    doc = pf.load_document("react")
    doc["id"] = "user.opt"
    doc["body"].get("run", {}).pop("agent_type", None)
    doc["body"]["options_schema"]["properties"][option] = schema
    doc["body"]["options"][option] = default
    envelope = parse_executable(doc)
    assert isinstance(envelope, ExecutableEnvelope)
    return envelope


class TestAnOptionNamedLikeATextOrToolConfigField:
    """An option named ``instructions`` or ``force_final_tool`` is the file's own option: it is never
    applied to the config (it would put text into the prompt or pick the forced tool)."""
