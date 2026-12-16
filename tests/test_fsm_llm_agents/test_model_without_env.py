"""A model named on the config, or an LLM factory on a context, needs no LLM_MODEL.

Plan bae35b90 step 1: ``create_agent(system_prompt=, context=RunContext(llm_factory=...))``
used to raise ``ModelNotConfiguredError`` when ``LLM_MODEL`` was unset.
"""

from __future__ import annotations

import pytest

from fsm_llm.agents import create_agent, tool
from fsm_llm.engine.context import RunContext
from fsm_llm.testing import ScriptedLLM


@tool
def _noop(query: str) -> str:
    """No-op tool."""
    return query


@pytest.fixture(autouse=True)
def _no_model_env(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)


class TestAConfigModelWithoutEnv:
    def test_the_named_model_is_the_model(self):
        agent = create_agent("react", [_noop], model="ollama_chat/qwen3.5:4b")
        assert agent.config.model == "ollama_chat/qwen3.5:4b"

    def test_meta_builder_takes_the_model_too(self):
        from fsm_llm.meta import MetaBuilderAgent, MetaBuilderConfig

        agent = MetaBuilderAgent(
            config=MetaBuilderConfig(model="ollama_chat/qwen3.5:4b")
        )
        assert agent.meta_config.model == "ollama_chat/qwen3.5:4b"


class TestCreateAgentContextFactoryWithoutEnv:
    def test_instructions_with_only_an_llm_factory(self):
        calls: list[int] = []

        def factory():
            calls.append(1)
            return ScriptedLLM()

        context = RunContext(llm_factory=factory)
        agent = create_agent("react", [_noop], instructions="x", context=context)
        assert agent.config.instructions == "x"
