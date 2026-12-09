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

from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.parallel_react import ParallelReactAgent
from fsm_llm.agents.pattern_graph import graph_step_ceiling
from fsm_llm.agents.plan_execute_steps import StepTools
from fsm_llm.agents.react import ReactAgent
from fsm_llm.agents.reflexion import ReflexionAgent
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

MAX_ITERATIONS = 6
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


def _build_reasoning_react(registry: ToolRegistry, config: AgentConfig, llm):
    pytest.importorskip("fsm_llm.reasoning")
    from fsm_llm.agents.reasoning_react import ReasoningReactAgent

    return ReasoningReactAgent(tools=registry, config=config, llm_interface=llm)


def _build(agent_cls):
    def factory(registry: ToolRegistry, config: AgentConfig, llm):
        return agent_cls(tools=registry, config=config, llm_interface=llm)

    return factory


# Loop-turn bounds. The hard ceiling is FSM_BUDGET_MULTIPLIER x max_iterations
# (18 here). max_iterations counts think turns (LOOP-04, D-028 of plan
# 06a5ec0a): a 2-state pattern the limiter stops runs max_iterations think turns
# and max_iterations - 1 act turns. Reflexion's cycle is 4 turns (think, act,
# evaluate, reflect); a tool-free run ends at the stall detector, at most 4
# cycles in (one premature-terminate rejection, then 3 tool-free acts).
_TWO_STATE_BOUND = 2 * MAX_ITERATIONS - 1
_REFLEXION_BOUND = 4 * 4
_HARD_CEILING = 3 * MAX_ITERATIONS
# ``react`` and ``reflexion`` are graphs since plan b6b24aef step 5, ``reasoning_react`` is the graph
# ``react`` and ``parallel_react`` a graph since plan e2f26d0e step 10.2 (the handler loop above is the
# history of the 2-state and reflexion bounds). A
# graph think turn is several engine steps (seed, think, select, no_tool, ...), so its bounds are measured
# in engine steps: the run stalls after three tool-free turns (react 14 steps) or, for reflexion, after
# the evaluate and reflect states of each (20), and the hard ceiling is the graph's own step budget.
_GRAPH_REACT_BOUND = 14
_GRAPH_REFLEXION_BOUND = 20
# parallel_react: the start, then a think and a select per turn, and the limiter stops it after
# ``MAX_ITERATIONS`` think turns
_GRAPH_PARALLEL_BOUND = 2 * MAX_ITERATIONS + 1
_GRAPH_CEILING = graph_step_ceiling(MAX_ITERATIONS)[0]

_CASES = [
    pytest.param(_build(ReactAgent), _REACT_NULL, _GRAPH_REACT_BOUND, id="react-null"),
    pytest.param(
        _build(ReactAgent), _REACT_UNKNOWN, _GRAPH_REACT_BOUND, id="react-unknown"
    ),
    pytest.param(
        _build(ReflexionAgent),
        _REACT_NULL,
        _GRAPH_REFLEXION_BOUND,
        id="reflexion-null",
    ),
    pytest.param(
        _build(ReflexionAgent),
        _REACT_UNKNOWN,
        _GRAPH_REFLEXION_BOUND,
        id="reflexion-unknown",
    ),
    pytest.param(
        _build(ParallelReactAgent),
        _PARALLEL_MISSING,
        _GRAPH_PARALLEL_BOUND,
        id="parallel-missing",
    ),
    pytest.param(
        _build_reasoning_react,
        _REACT_NULL,
        _GRAPH_REACT_BOUND,
        id="reasoning_react-null",
    ),
    pytest.param(
        _build_reasoning_react,
        _REACT_UNKNOWN,
        _GRAPH_REACT_BOUND,
        id="reasoning_react-unknown",
    ),
]


def _run_and_count(factory, field_map) -> tuple[Any, int]:
    """Run the agent; return (result, conversation-loop iteration count)."""
    config = AgentConfig(max_iterations=MAX_ITERATIONS)
    agent = factory(_make_registry(), config, _NoSelectionLLM(field_map))

    loop_counts: list[int] = []
    real_loop = agent._run_conversation_loop

    def _recording_loop(*args: Any, **kwargs: Any):
        responses, final_context, iteration = real_loop(*args, **kwargs)
        loop_counts.append(iteration)
        return responses, final_context, iteration

    agent._run_conversation_loop = _recording_loop  # type: ignore[method-assign]

    result = agent.run("What is 2 + 2?")
    assert loop_counts, "conversation loop never completed"
    return result, loop_counts[0]


class TestThinkNeverBlocks:
    @pytest.mark.parametrize(("factory", "field_map", "max_loops"), _CASES)
    def test_no_usable_selection_concludes_within_budget(
        self, factory, field_map, max_loops, request
    ):
        # Pre-fix every case raised BudgetExhaustedError after 3 x max_iterations
        # BLOCKED think turns.
        result, loops = _run_and_count(factory, field_map)

        assert result.answer
        graph = request.node.callspec.id.startswith(
            ("react-", "reflexion-", "reasoning_react-", "parallel-")
        )
        assert max_loops < (_GRAPH_CEILING if graph else _HARD_CEILING)
        assert loops <= max_loops, (
            f"took {loops} loop iterations, expected at most {max_loops}"
        )

    def test_parallel_empty_batch_concludes_within_budget(self):
        # Regression pin, not a RED case: ``has_context`` is pure key
        # existence, so ``tool_calls=[]`` already reached ``act`` before the
        # fix. It must keep concluding through the empty-batch branch.
        result, loops = _run_and_count(_build(ParallelReactAgent), _PARALLEL_EMPTY)

        assert result.answer
        assert loops <= _GRAPH_PARALLEL_BOUND


# D-002 review concern 3: an unknown tool name is not evidence. It must take
# the no-tool path (corrective feedback, stall counter, no observation), so a
# hallucinated call cannot satisfy the think->conclude evidence guard.
_UNKNOWN_TERMINATE = {
    "tool_name": "made_up",
    "tool_input": {},
    "should_terminate": True,
}

_UNKNOWN_TERMINATE_CASES = [
    # the premature-terminate rejection of the graph is one more think turn before the stall: 17 and 26
    pytest.param(_build(ReactAgent), 17, id="react"),
    pytest.param(_build(ReflexionAgent), 26, id="reflexion"),
    pytest.param(_build_reasoning_react, 17, id="reasoning_react"),
]


class TestUnknownToolIsNotEvidence:
    @pytest.mark.parametrize(("factory", "max_loops"), _UNKNOWN_TERMINATE_CASES)
    def test_unknown_tool_with_terminate_does_not_succeed(self, factory, max_loops):
        result, loops = _run_and_count(factory, _UNKNOWN_TERMINATE)

        assert result.success is False
        assert not result.final_context.get("observation_count")
        assert not any(
            "made_up" in str(o) for o in result.final_context.get("observations") or []
        )
        assert loops <= max_loops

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


def _build_plan_execute(registry: ToolRegistry, config: AgentConfig, llm):
    from fsm_llm.agents.plan_execute import PlanExecuteAgent

    return PlanExecuteAgent(tools=registry, config=config, llm_interface=llm)


_UNKNOWN_THEN_REAL_CASES = [
    pytest.param(_build(ReactAgent), id="react"),
    pytest.param(_build(ReflexionAgent), id="reflexion"),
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
        agent = factory(registry, AgentConfig(max_iterations=8), _UnknownThenRealLLM())
        result = agent.run("What is 1 + 2?")

        assert calls, "add_numbers never ran after one unknown tool name"
        assert all(c == {"a": 1, "b": 2} for c in calls), calls
        # The fake never sets should_terminate: the ReAct family ends on its
        # iteration budget, a forced stop reported as success=False (D-011 of
        # plan 06a5ec0a), and Reflexion on max_reflections without a passing
        # evaluation, a forced pass (D-051); plan_execute finishes its plan
        # and succeeds.
        context = result.final_context
        if context.get("max_iterations_reached") is True:
            assert result.success is False, context
            assert result.stop_reason == "max_iterations"
        elif context.get("forced_stop_reason"):
            assert result.success is False, context
            assert result.stop_reason == "forced_pass"
        else:
            assert result.success, result.final_context
        observations = [str(o) for o in result.final_context.get("observations", [])]
        assert any("add_numbers" in o and "Result: 3" in o for o in observations), (
            observations
        )
        assert not any("[TOOL FAILED]" in o for o in observations), observations
        steps = result.final_context.get("step_results")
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
