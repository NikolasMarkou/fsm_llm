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

    def test_valid_json_parsed(self):
        data = {"title": "Test Report", "summary": "All good", "score": 0.95}
        parsed = _parsed(json.dumps(data), SimpleReport)

        assert isinstance(parsed, SimpleReport)
        assert parsed.title == "Test Report"
        assert parsed.score == 0.95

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

    def test_list_field_parsed(self):
        data = {
            "title": "Findings",
            "findings": ["bug A", "bug B", "bug C"],
            "confidence": 0.75,
        }
        parsed = _parsed(json.dumps(data), DetailedReport)

        assert parsed is not None
        assert len(parsed.findings) == 3
        assert parsed.confidence == 0.75


class TestAgentOutputSchema:
    """``output_schema`` is a setting of an ``Agent``."""

    def test_default_none(self):
        assert _agent().config.output_schema is None

    def test_set_schema(self):
        assert _agent(SimpleReport).config.output_schema is SimpleReport


class TestStructuredOutputDiagnostic:
    """DECISION plan_2026-05-30_26c9510a/D-001 [STALE] — a partial-context construction
    failure must emit a diagnostic instead of being silently swallowed."""

    def test_partial_context_logs_diagnostic_and_falls_through(self):
        from fsm_llm.logging import logger

        msgs: list[str] = []
        logger.enable("fsm_llm")  # library logging is off by default (D-004)
        sink_id = logger.add(lambda m: msgs.append(str(m)), level="DEBUG")
        try:
            agent = _agent(SimpleReport)
            # Only 'title' present → schema(**fields) raises (summary/score missing).
            result = agent._try_parse_structured_output(
                "prose, no json", {"title": "X"}
            )
        finally:
            logger.remove(sink_id)
            logger.disable("fsm_llm")

        # Falls through to JSON parse (prose → None), no crash.
        assert result is None
        # Diagnostic emitted naming the failed construction.
        assert any("context-key construction" in m for m in msgs)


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

    def test_the_answer_json_outranks_a_caller_hint(self):
        answer = json.dumps({"title": "Model title", "answer": "x"})
        out = self._agent()._try_parse_structured_output(
            answer, {"title": "CALLER HINT"}
        )
        assert out == _Out(title="Model title", answer="x")

    def test_context_keys_still_fill_in_when_the_answer_is_prose(self):
        out = self._agent()._try_parse_structured_output(
            "prose, no json", {"title": "T", "answer": "A"}
        )
        assert out == _Out(title="T", answer="A")
