"""Tests for the ``verified_react`` preset: verify-and-retry; the reflection note is a form of ``react``."""

from __future__ import annotations

import pytest

from fsm_llm.agents import Agent, ToolRegistry, tool


@tool
def noop(query: str) -> str:
    """No-op."""
    return query


def _registry():
    reg = ToolRegistry()
    reg.register(noop._tool_definition)
    return reg


class TestConstruction:
    def test_invalid_retries(self):
        with pytest.raises(Exception):
            Agent("verified_react", _registry(), max_verify_retries=-1)
