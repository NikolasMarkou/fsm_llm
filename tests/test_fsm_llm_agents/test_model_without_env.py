"""A model set on the builder, or an LLM factory on a context, needs no LLM_MODEL.

Plan bae35b90 step 1: ``ConfiguredAgentBuilder.set_model`` and
``create_agent(system_prompt=, context=RunContext(llm_factory=...))`` used to
raise ``ModelNotConfiguredError`` when ``LLM_MODEL`` was unset.
"""

from __future__ import annotations

import pytest

from fsm_llm.agents import ConfiguredAgentBuilder, create_agent, tool
from fsm_llm.engine.context import RunContext
from fsm_llm.testing import ScriptedLLM


@tool
def _noop(query: str) -> str:
    """No-op tool."""
    return query


@pytest.fixture(autouse=True)
def _no_model_env(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)


class TestBuilderSetModelWithoutEnv:
    def test_readme_chain_builds_with_set_model_only(self):
        agent = (
            ConfiguredAgentBuilder()
            .set_pattern("react")
            .add_tool(_noop)
            .set_model("ollama_chat/qwen3.5:4b")
            .build()
        )
        assert agent.config.model == "ollama_chat/qwen3.5:4b"

    def test_meta_builder_branch_takes_the_model_too(self):
        agent = (
            ConfiguredAgentBuilder()
            .set_pattern("meta_builder")
            .set_model("ollama_chat/qwen3.5:4b")
            .build()
        )
        assert agent.meta_config.model == "ollama_chat/qwen3.5:4b"


class TestCreateAgentContextFactoryWithoutEnv:
    def test_system_prompt_with_only_an_llm_factory(self):
        calls: list[int] = []

        def factory():
            calls.append(1)
            return ScriptedLLM()

        context = RunContext(llm_factory=factory)
        agent = create_agent("react", [_noop], system_prompt="x", context=context)
        assert agent.config.instructions == "x"
