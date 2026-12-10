"""CR-01 / F-LIVE-02: a ReAct-family ``think`` state must never BLOCK.

Plan: plan-2026-09-24T045559-3e4eb3e5 / D-002.

Root cause: ``think -> act`` was gated on a valid tool selection
(``tool_name in [...tools, NO_TOOL]``, or ``has_context: tool_calls`` for
ParallelReact). A null or unknown selection left ``think`` BLOCKED, and on a
BLOCKED turn neither the ``act`` entry handler (no-tool feedback, stall
detector) nor any PRE_TRANSITION handler (iteration limiter) runs, so the run
burned the whole 3x loop ceiling and raised ``BudgetExhaustedError``. The fix
makes ``think -> act`` the unconditional lowest-priority fallback, so the
existing no-tool handling runs and the agent concludes.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.plan_execute_steps import StepTools
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    LLMResponseError,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.tools import ToolRegistry

_MISSING = object()


def _add_numbers(params: dict[str, Any]) -> str:
    return str(int(params.get("a", 0)) + int(params.get("b", 0)))


def _make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(
        _add_numbers,
        name="add_numbers",
        description="Add two numbers",
        parameter_schema={
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}
        },
    )
    return registry


class _NoSelectionLLM(LLMInterface):
    """Mock LLM that never makes a usable tool selection.

    ``field_map`` gives the value returned for each extracted field; a field
    mapped to ``_MISSING`` (or absent) extracts as invalid, as a weak model's
    unparseable output would.
    """

    def __init__(self, field_map: dict[str, Any]) -> None:
        self.field_map = field_map

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        value = self.field_map.get(request.field_name, _MISSING)
        valid = value is not _MISSING and value is not None
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=None if value is _MISSING else value,
            confidence=0.9 if valid else 0.0,
            reasoning="mock",
            is_valid=valid,
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="final answer", message_type="response", reasoning="mock"
        )

    def complete(self, request: Any) -> Any:
        # the reasoning engine's strategy choice is a core classification (a
        # `complete` call): an outage here is a soft failure, analytical runs
        raise LLMResponseError("not scripted")


_REACT_NULL = {"tool_name": None, "tool_input": {}, "should_terminate": False}
_REACT_UNKNOWN = {
    "tool_name": "totally_unknown_tool",
    "tool_input": {},
    "should_terminate": False,
}
_PARALLEL_MISSING = {"should_terminate": False}
_PARALLEL_EMPTY = {"tool_calls": [], "should_terminate": False}


def _build_reasoning_react(registry: ToolRegistry, settings: dict[str, Any], llm):
    pytest.importorskip("fsm_llm.reasoning")

    return Agent("reasoning_react", registry, **settings, llm_interface=llm)


def _build(pattern: str):
    def factory(registry: ToolRegistry, settings: dict[str, Any], llm):
        return Agent(pattern, registry, **settings, llm_interface=llm)

    return factory


# D-002 review concern 3: an unknown tool name is not evidence. It must take
# the no-tool path (corrective feedback, stall counter, no observation), so a
# hallucinated call cannot satisfy the think->conclude evidence guard.
class TestUnknownToolIsNotEvidence:
    def test_unknown_tool_feedback_names_it_and_counts_as_stall(self):
        handlers = StepTools(_make_registry())
        ctx = {"tool_name": "made_up", "tool_input": {}, "should_terminate": False}

        first = handlers.execute_tool(ctx)
        assert "made_up" in first["tool_result"]
        assert "add_numbers" in first["tool_result"]
        assert "observations" not in first
        assert "observation_count" not in first
        handlers.execute_tool(ctx)
        third = handlers.execute_tool(ctx)
        assert third["should_terminate"] is True
        assert third["max_iterations_reached"] is True


# D-012 pass-2 regression: core extracts a key only while it is unset, so the
# unknown-name path must clear tool_name/tool_input like the real-tool path or
# the model can never select a real tool again.
class _UnknownThenRealLLM(LLMInterface):
    """Selects ``made_up`` once, then ``add_numbers`` on every later turn."""

    def __init__(self) -> None:
        self.names = ["made_up"]

    def _next_name(self) -> str:
        return self.names.pop(0) if self.names else "add_numbers"

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        values: dict[str, Any] = {
            "tool_input": {"a": 1, "b": 2},
            "plan_steps": ["step a", "step b"],
        }
        name = request.field_name
        if name == "tool_name":
            value: Any = self._next_name()
        elif name in values:
            value = values[name]
        elif name in ("should_terminate", "step_failed", "all_steps_complete"):
            value = False
        else:
            value = "text"
        return FieldExtractionResponse(
            field_name=name, value=value, confidence=0.9, reasoning="m", is_valid=True
        )

    def extract_bulk_data(self, request: Any) -> DataExtractionResponse:
        return DataExtractionResponse(
            extracted_data={
                "tool_name": self._next_name(),
                "tool_input": {"a": 1, "b": 2},
                "step_result": "r",
            }
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="final answer", message_type="response", reasoning="mock"
        )

    def complete(self, request: Any) -> Any:
        # the reasoning engine's strategy choice is a core classification (a
        # `complete` call): an outage here is a soft failure, analytical runs
        raise LLMResponseError("not scripted")


def _build_plan_execute(registry: ToolRegistry, settings: dict[str, Any], llm):
    return Agent("plan_execute", registry, **settings, llm_interface=llm)


_UNKNOWN_THEN_REAL_CASES = [
    pytest.param(_build("react"), id="react"),
    pytest.param(_build("reflexion"), id="reflexion"),
    pytest.param(_build_reasoning_react, id="reasoning_react"),
    pytest.param(_build_plan_execute, id="plan_execute"),
]


def _dict_form_add(calls: list[dict[str, Any]]):
    def _add(params: dict[str, Any]) -> str:
        calls.append(params)
        return _add_numbers(params)

    return _add


def _keyword_form_add(calls: list[dict[str, Any]]):
    def _add(a: int, b: int) -> str:
        calls.append({"a": a, "b": b})
        return str(a + b)

    return _add


class TestUnknownToolThenRealTool:
    # D-024: the real call must also SUCCEED. The params-dict form is annotated
    # ``dict[str, Any]`` under ``from __future__ import annotations`` (a string
    # annotation), which every call failed on before step 10.4; plan_execute
    # recorded every step as failed before step 10.5.
    @pytest.mark.parametrize(
        "make_tool", [_dict_form_add, _keyword_form_add], ids=["dict", "keyword"]
    )
    @pytest.mark.parametrize("factory", _UNKNOWN_THEN_REAL_CASES)
    def test_real_tool_runs_after_unknown_name(self, factory, make_tool):
        calls: list[dict[str, Any]] = []
        registry = ToolRegistry()
        registry.register_function(
            make_tool(calls),
            name="add_numbers",
            description="Add two numbers",
            parameter_schema={
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}
            },
        )
        agent = factory(registry, {"max_iterations": 8}, _UnknownThenRealLLM())
        result = agent.run("What is 1 + 2?")

        assert calls, "add_numbers never ran after one unknown tool name"
        assert all(c == {"a": 1, "b": 2} for c in calls), calls
        # The fake never sets should_terminate: the ReAct family ends on its
        # iteration budget, a forced stop reported as success=False (D-011 of
        # plan 06a5ec0a), and Reflexion on max_reflections without a passing
        # evaluation, a forced pass (D-051); plan_execute finishes its plan
        # and succeeds.
        context = result.outputs
        if context.get("max_iterations_reached") is True:
            assert result.success is False, context
            assert result.detail["stop_reason"] == "max_iterations"
        elif context.get("forced_stop_reason"):
            assert result.success is False, context
            assert result.detail["stop_reason"] == "forced_pass"
        else:
            assert result.success, result.outputs
        observations = [str(o) for o in result.outputs.get("observations", [])]
        assert any("add_numbers" in o and "Result: 3" in o for o in observations), (
            observations
        )
        assert not any("[TOOL FAILED]" in o for o in observations), observations
        steps = result.outputs.get("step_results")
        if steps is not None:  # plan_execute: the add step records success
            assert any(e["success"] is True for e in steps), steps

    def test_unknown_name_clears_selection(self):
        handlers = StepTools(_make_registry())
        ctx = {
            "tool_name": "made_up",
            "tool_input": {"a": 1},
            "should_terminate": False,
        }

        delta = handlers.execute_tool(ctx)
        assert "tool_name" in delta and delta["tool_name"] is None
        assert "tool_input" in delta and delta["tool_input"] is None
        assert "should_terminate" in delta and delta["should_terminate"] is None
