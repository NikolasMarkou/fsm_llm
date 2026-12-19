from __future__ import annotations

"""Tests for structured output support (``output_schema`` of an ``Agent``, read by ``Agent.parsed``)."""

import json
from typing import Any

from pydantic import BaseModel

from fsm_llm.agents import Agent
from fsm_llm.agents.definitions import ChainStep
from fsm_llm.core.codes import Status
from fsm_llm.core.results import RunResult
from fsm_llm.testing import PromptGroundedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm_agents.support import _Out


class SimpleReport(BaseModel):
    title: str
    summary: str
    score: float


class DetailedReport(BaseModel):
    title: str
    findings: list[str]
    confidence: float


def _agent(schema: type[BaseModel] | None = None) -> Agent:
    """An ``Agent`` over the ``react`` file that holds *schema* (no run is made: ``parsed`` reads a result)."""
    tools = ToolRegistry()
    tools.register_function(lambda params: "ok", name="t", description="a tool")
    return Agent("react", tools, model="mock-model", output_schema=schema)


def _parsed(answer: str, schema: type[BaseModel] | None = None) -> Any:
    """``agent.parsed`` of a finished ``ok`` run whose answer is *answer*."""
    return _agent(schema).parsed(RunResult(status=Status.OK, answer=answer))


class TestStructuredOutput:
    """``output_schema`` of an ``Agent``: ``parsed(result)`` is the model instance read from the answer."""

    def test_no_schema_returns_none(self):
        assert _parsed("plain text") is None

    def test_json_in_code_block(self):
        data = {"title": "Report", "summary": "Summary text", "score": 0.8}
        answer = f"Here is the report:\n```json\n{json.dumps(data)}\n```"
        parsed = _parsed(answer, SimpleReport)

        assert parsed is not None
        assert parsed.title == "Report"

    def test_invalid_json_returns_none(self):
        assert _parsed("This is not JSON at all.", SimpleReport) is None

    def test_wrong_schema_returns_none(self):
        """JSON is valid but doesn't match the schema: the run still succeeds, ``parsed`` is ``None``."""
        result = RunResult(status=Status.OK, answer=json.dumps({"wrong_key": "value"}))

        assert _agent(SimpleReport).parsed(result) is None
        assert result.success is True


class TestAgentOutputSchema:
    """``output_schema`` is a setting of an ``Agent``."""

    def test_default_none(self):
        assert _agent().config.output_schema is None


class TestStructuredOutputDiagnostic:
    """DECISION plan_2026-05-30_26c9510a/D-001 [STALE] — a partial-context construction
    failure must emit a diagnostic instead of being silently swallowed."""


class TestStructuredOutputPrefersTheModelsAnswer:
    """F-AP-01: a context key named like a schema field never replaces the answer."""

    def _agent(self) -> Agent:
        return Agent(
            "prompt_chain",
            output_schema=_Out,
            chain=[
                ChainStep(
                    step_id="s",
                    name="s",
                    extraction_instructions="x",
                    response_instructions="y",
                )
            ],
            llm_interface=PromptGroundedLLM(),
        )
