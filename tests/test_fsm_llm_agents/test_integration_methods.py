from __future__ import annotations

"""Tests for cross-module integration methods."""

import pytest

from fsm_llm.tools import ToolRegistry


def _noop(params):
    """No-op tool function."""
    return "ok"


class TestToClassificationSchema:
    """Tests for ToolRegistry.to_classification_schema() producing valid schema."""

    def test_schema_has_fallback(self):
        """Generated schema should have a 'none' fallback intent."""
        registry = ToolRegistry()
        registry.register_function(_noop, name="search", description="Search")

        schema = registry.to_classification_schema()
        assert schema["fallback_intent"] == "none"
        intent_names = [i["name"] for i in schema["intents"]]
        assert "none" in intent_names

    def test_schema_no_duplicate_none(self):
        """Registering a tool named 'none' is now blocked (reserved name)."""
        registry = ToolRegistry()
        registry.register_function(_noop, name="search", description="Search")

        with pytest.raises(ValueError, match="reserved"):
            registry.register_function(_noop, name="none", description="No tool")


class TestReasoningIntegrationKeysUniqueness:
    """Tests that ReasoningIntegrationKeys values are globally unique."""
