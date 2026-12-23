"""One model resolution rule and one home for the LLM default numbers."""

from __future__ import annotations

import pytest

from fsm_llm import API, ModelNotConfiguredError
from fsm_llm.constants import ENV_LLM_MODEL
from fsm_llm.llm import (
    PLACEHOLDER_MODEL,
    resolve_model,
)

_FSM = {
    "name": "m",
    "description": "d",
    "initial_state": "a",
    "states": {
        "a": {
            "id": "a",
            "description": "start",
            "conversation": {
                "purpose": "p",
            },
            "transitions": [{"target_state": "b", "description": "go", "priority": 1}],
        },
        "b": {
            "id": "b",
            "description": "end",
            "conversation": {
                "purpose": "p",
            },
        },
    },
}


class TestResolveModel:
    def test_explicit_wins_over_env(self, monkeypatch):
        monkeypatch.setenv(ENV_LLM_MODEL, "env-model")
        assert resolve_model("given") == "given"


class TestThePlaceholderIsNotAModel:
    """Re-review of the gate-1 fixes, concern 8: ``PLACEHOLDER_MODEL`` is the
    sentinel an agent config holds when its model is owned by an injected
    interface. Used where a model is resolved it counts as unset, so a config
    that outlived its interface fails with the no-model error, not with the
    provider's "LLM Provider NOT provided"."""

    def test_api_refuses_it_as_a_model(self, monkeypatch):
        monkeypatch.delenv(ENV_LLM_MODEL, raising=False)
        with pytest.raises(ModelNotConfiguredError):
            API.from_definition(_FSM, model=PLACEHOLDER_MODEL)
