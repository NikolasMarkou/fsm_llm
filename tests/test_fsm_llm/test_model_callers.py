"""Callers of the model resolution after ``resolve_model`` stopped defaulting.

Step 14 of plan d454fd62 (D-005): ``Classifier``, ``HierarchicalClassifier`` and
``Agent`` resolve the model only through ``resolve_model`` and raise
``ModelNotConfiguredError`` when nothing is set; an agent, an agent builder
and ``create_agent`` that hold an injected ``llm_interface`` need no model;
the meta artifact builder's ``_config_problems`` (documented "never raises")
reports a missing model as a problem instead of raising.
"""

from __future__ import annotations

import pytest

from fsm_llm import Classifier, HierarchicalClassifier, ModelNotConfiguredError
from fsm_llm.agents import ToolRegistry, create_agent, tool
from fsm_llm.constants import ENV_LLM_MODEL
from fsm_llm.core.definitions import (
    ClassificationSchema,
    HierarchicalSchema,
    IntentDefinition,
)
from fsm_llm.llm import CompletionRequest, CompletionResponse
from fsm_llm.testing import MockLLM2Interface


@pytest.fixture
def unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_LLM_MODEL, raising=False)


def _schema(*names: str) -> ClassificationSchema:
    return ClassificationSchema(
        intents=[
            IntentDefinition(name=n, description=f"the {n} intent") for n in names
        ],
        fallback_intent=names[0],
    )


def _hierarchical() -> HierarchicalSchema:
    return HierarchicalSchema(
        domain_schema=_schema("sales", "support"),
        intent_schemas={"support": _schema("buy", "browse")},
    )


@tool
def _noop(query: str) -> str:
    """No-op tool."""
    return query


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_noop._tool_definition)
    return registry


class _Double(MockLLM2Interface):
    """A test double that, like a real interface, names no model, and
    implements ``complete`` so that a ``Classifier`` accepts it."""

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        return CompletionResponse(text="{}")


class TestClassifierResolvesThroughResolveModel:
    def test_unset_raises(self, unset):
        with pytest.raises(ModelNotConfiguredError):
            Classifier(_schema("a", "b"))

    def test_hierarchical_unset_raises(self, unset):
        with pytest.raises(ModelNotConfiguredError):
            HierarchicalClassifier(_hierarchical())

    def test_explicit_wins_over_env(self, monkeypatch):
        monkeypatch.setenv(ENV_LLM_MODEL, "env/model")
        assert Classifier(_schema("a", "b"), model="arg/model").model == "arg/model"

    def test_an_injected_interface_needs_no_model(self, unset):
        classifier = Classifier(_schema("a", "b"), llm_interface=_Double())
        assert classifier.model is None


class TestAnAgentRaisesWhenUnset:
    def test_unset_raises(self, unset):
        with pytest.raises(ModelNotConfiguredError):
            create_agent("react", [_noop])


class TestMetaDocumentsNameNoModel:
    """The agent artifact is a preset document: it has no model field to leave unset."""
