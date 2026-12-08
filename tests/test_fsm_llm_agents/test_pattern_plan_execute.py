"""The graph ``plan_execute`` (plan a555dcfe step 15; a handler-free graph since plan 86494fb1, step 3).

``PlanExecuteAgent`` is thin on ``PatternAgent``: the machine is the template ``patterns/plan_execute.json``
(the tool sections of the four prompts are text variables, empty of tools when the run has none, and a run
with no tool selects the variant ``without_tools``). A step's tool runs and is judged in the ``call`` state
``check_result`` as the private tool ``plan_execute_check`` (``pattern_primitives``, bodies in
``plan_execute_steps``). ``ROWS`` holds what the HANDLER agent of commit 7d93fd25 did on scripted runs
(compared live against it when the port was made); the graph is held to the same outcomes and tool calls.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from fsm_llm.agents import PlanExecuteAgent, create_agent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.base import BaseAgent, accepts_tools
from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.exceptions import BudgetExhaustedError
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.pattern_graph import graph_api_kwargs, graph_run_output_keys
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.agents.pattern_primitives import (
    CHECK_TOOL,
    DESCRIBE_TOOL,
    applied_primitives,
    plan_step_ceiling,
    primitive_writes,
)
from fsm_llm.core.definitions import AgentError, FieldExtractionResponse
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.context import CancelToken, RunBudget, RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.namespaces import namespace_resolver
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.pattern_fsms import build_plan_execute_fsm


class _Model(runs.ScriptedModel):
    """Plans by ask, one ``(tool_name, tool_input)`` pick by ask (the last one repeats)."""

    def __init__(
        self,
        plans: list[Any],
        picks: list[tuple[Any, Any]],
        result: str | None = "text",
    ) -> None:
        super().__init__()
        self.plans, self.picks, self.result = list(plans), list(picks), result

    def extract_field(self, request: Any) -> FieldExtractionResponse:
        name = request.field_name
        self._note("extract_field", request)
        value: Any = self.result if name == "step_result" else None
        if name == "plan_steps":
            value = self.plans.pop(0) if len(self.plans) > 1 else self.plans[0]
        elif name == "tool_name":
            self.pick = self.picks.pop(0) if len(self.picks) > 1 else self.picks[0]
            value = self.pick[0]
        elif name == "tool_input":
            value = self.pick[1]
        return FieldExtractionResponse(
            field_name=name,
            value=value,
            confidence=0.9 if value is not None else 0.0,
            reasoning="m",
            is_valid=value is not None,
        )


def _registry(calls: list[str], token: CancelToken | None = None) -> ToolRegistry:
    registry = ToolRegistry()

    def add(name: str, body: Any, **kw: Any) -> None:
        def call(params: dict) -> Any:
            calls.append(name)
            return body()

        schema = {"properties": {"x": {"type": "string"}}}
        registry.register_function(
            call, name=name, description=f"T {name}", parameter_schema=schema, **kw
        )

    def boom() -> None:
        raise ValueError("boom failed")

    def stop() -> str:
        assert token is not None
        token.cancel()
        return "stopped"

    add("search", lambda: "found")
    add("big", lambda: "r" * 20_000)
    add("bigdict", lambda: {"k": "d" * 20_000})
    add("boom", boom)
    add("slow", lambda: time.sleep(0.5) or "late", timeout_seconds=0.05)
    add("stop", stop)
    return registry


def _steps(n: int) -> list[str]:
    return [f"step {i + 1}" for i in range(n)]


OK = ("search", {"x": "a"})
BOOM = ("boom", {"x": "a"})
SLOW = ("slow", {"x": "a"})
NONE = ("none", {})


def _run(
    plans: list[Any],
    picks: list[tuple[Any, Any]],
    *,
    tools: bool = True,
    context: dict[str, Any] | None = None,
    result: str | None = "text",
    max_iterations: int = 10,
    budget: int | None = None,
    **kw: Any,
) -> tuple[Any, list[str], _Model]:
    calls: list[str] = []
    token = CancelToken()
    model = _Model(plans, picks, result)
    if budget is not None:
        kw["context"] = RunContext(cancel=token, budget=RunBudget(budget))
    agent = PlanExecuteAgent(
        _registry(calls, token) if tools else None,
        config=AgentConfig(model="mock-model", max_iterations=max_iterations),
        llm_interface=model,
        **kw,
    )
    try:
        return agent.run("do it", context), calls, model
    except Exception as error:
        return error, calls, model


def _outcome(result: Any, calls: list[str]) -> tuple[Any, ...]:
    flags = [e["success"] for e in result.final_context["step_results"]]
    return (
        result.stop_reason.value,
        len(calls),
        "".join("y" if f else "n" for f in flags),
        result.trace.total_iterations,
    )


#: (plans, picks, keywords) -> (stop reason, tool calls, step flags, model turns) of the handler agent
ROWS: dict[str, tuple[Any, Any, dict[str, Any], tuple[Any, ...]]] = {
    "two_ok": ([_steps(2)], [OK], {}, ("evidence", 2, "yy", 5)),
    "fourteen_capped": ([_steps(14)], [OK], {}, ("evidence", 10, "y" * 10, 21)),
    "timeout_first_of_three": ([_steps(3)], [SLOW, OK], {}, ("no_result", 1, "n", 3)),
    "timeout_second": ([_steps(3)], [OK, SLOW, OK], {}, ("no_result", 2, "yn", 5)),
    "replan_then_ok": ([_steps(2), ["new"]], [BOOM, OK], {}, ("evidence", 2, "ny", 6)),
    "replan_to_cap": ([_steps(2)], [BOOM], {}, ("no_result", 3, "nnn", 9)),
    "no_replans": ([_steps(2)], [BOOM], {"max_replans": 0}, ("no_result", 1, "n", 3)),
    "big_dict": ([_steps(3)], [("bigdict", {})], {}, ("evidence", 3, "yyy", 7)),
    "unknown_tool": ([_steps(2)], [("nope", {}), OK], {}, ("evidence", 1, "ny", 5)),
    "stall": ([_steps(5)], [NONE, NONE, NONE, OK], {}, ("stalled", 0, "n" * 5, 11)),
    "empty_plan": ([[]], [OK], {}, ("evidence", 1, "y", 3)),
    "replan_empty": ([_steps(2), []], [BOOM, OK], {}, ("evidence", 2, "ny", 6)),
    "toolless": ([_steps(3)], [OK], {"tools": False}, ("evidence", 0, "yyy", 7)),
    "toolless_silent": (
        [_steps(2)],
        [OK],
        {"tools": False, "result": None},
        ("no_result", 0, "", 5),
    ),
    "four_iterations": (
        [_steps(4)],
        [OK],
        {"max_iterations": 4},
        ("evidence", 4, "yyyy", 9),
    ),
}


class TestPlanExecuteIsAPatternAgent:
    def test_the_hierarchy_the_names_and_the_attributes_callers_read(self):
        assert PlanExecuteAgent.__mro__[:3] == (
            PlanExecuteAgent,
            PatternAgent,
            BaseAgent,
        )
        assert "run" not in vars(PlanExecuteAgent)
        assert accepts_tools(PlanExecuteAgent)
        agent = PlanExecuteAgent(runs._tools())
        assert agent._agent_type == "plan_execute" and agent.max_replans == 2
        assert type(create_agent("plan_execute", runs._tools())) is PlanExecuteAgent

    def test_hitl_is_a_type_error_as_for_every_pattern_with_no_approval_path(self):
        with pytest.raises(TypeError, match="PlanExecuteAgent does not accept"):
            PlanExecuteAgent(runs._tools(), hitl=runs._hitl())

    @pytest.mark.parametrize("bad", [-1, True, 1.5, "2"])
    def test_a_bad_max_replans_is_refused(self, bad):
        with pytest.raises(AgentError, match="max_replans"):
            PlanExecuteAgent(max_replans=bad)

    def test_the_file_is_a_graph_with_no_handler_and_no_tool_claim(self):
        envelope = pf.load_envelope("plan_execute")

        assert envelope.body.handlers == [] and envelope.requires.handlers == []
        assert envelope.requires.tools == "none" and not envelope.capabilities
        assert envelope.body.run.evidence_keys == [ContextKeys.STEP_RESULTS]
        assert envelope.body.options["max_replans"] == Defaults.MAX_REPLANS
        assert list(envelope.body.variants) == ["without_tools"]
        assert applied_primitives(envelope) == (DESCRIBE_TOOL, CHECK_TOOL)


class TestTheFsmOfARun:
    def test_with_tools_the_fsm_is_the_file_with_the_tool_sections(self):
        agent = PlanExecuteAgent(runs._tools())

        fsm = agent._fsm_for_run("a task", {"ignored": 1})

        assert fsm == build_plan_execute_fsm(agent.tools, "a task")
        fields = fsm["states"]["execute_step"]["field_extractions"]
        assert [f["field_name"] for f in fields] == [
            "tool_name",
            "tool_input",
            "step_result",
        ]
        assert "- search: Tool search" in fields[0]["extraction_instructions"]
        plan = fsm["states"]["plan"]["field_extractions"][0]
        assert plan["context_keys"] == ["task", "observations"]

    @pytest.mark.parametrize("tools", [None, ToolRegistry()])
    def test_with_no_tool_the_variant_drops_the_selection(self, tools):
        fsm = PlanExecuteAgent(tools)._fsm_for_run("a task", None)

        fields = fsm["states"]["execute_step"]["field_extractions"]
        assert [f["field_name"] for f in fields] == ["step_result"]
        assert fields[0]["required"] is True
        assert "Available tools" not in str(fsm) and "{{" not in str(fsm)

    def test_the_variant_is_derived_never_an_option(self):
        with pytest.raises(AgentError, match="without_tools"):
            PatternAgent(
                pf.load_envelope("plan_execute"), options={"without_tools": False}
            )

    def test_a_semantic_registry_is_asked_once_per_prompt_with_the_task(self):
        class Sem(ToolRegistry):
            def __init__(self) -> None:
                super().__init__()
                self.asked: list[Any] = []

            def retrieve(self, query, *a, **k):
                self.asked.append(("retrieve", query))
                return self.list_tools()

            def to_prompt_description(self, query=None):
                self.asked.append(("describe", query))
                return f"Relevant for {query}"

        sem = Sem()
        sem.register_function(lambda p: "x", name="t", description="d")

        fsm = pattern_fsm(
            pf.load_envelope("plan_execute"), tools=sem, task_description="the task"
        )

        assert sem.asked == [("describe", "the task"), ("retrieve", "the task")] * 4
        assert "Relevant for the task" in str(fsm)


class TestTheRunsOfTheHandlerAgent:
    @pytest.mark.parametrize("name", list(ROWS))
    def test_outcome_tool_calls_step_flags_and_model_turns(self, name):
        plans, picks, kw, expected = ROWS[name]

        result, calls, _ = _run(plans, picks, **kw)

        assert _outcome(result, calls) == expected

    def test_a_timed_out_step_is_never_replanned_or_run_again(self):
        result, calls, model = _run([_steps(3)], [SLOW, OK])

        assert calls == ["slow"] and model.counts == {}
        asked = [q["field_name"] for c, q in model.log if c == "extract_field"]
        assert asked.count("plan_steps") == 1 and asked.count("tool_name") == 1
        assert result.final_context["observations"][0].count("OUTCOME UNKNOWN") == 1

    def test_a_replan_is_asked_with_the_old_plan_and_the_results(self):
        result, _, model = _run([_steps(2), ["new"]], [BOOM, OK])

        asks = [q for c, q in model.log if c == "extract_field"]
        replan = [q for q in asks if q["field_name"] == "plan_steps"][1]
        assert replan["context"]["previous_plan_steps"] == _steps(2)
        assert replan["context"]["step_results"][0]["success"] is False
        assert result.final_context["plan_steps"] == ["new"]
        assert "[TOOL FAILED] Error:" in result.final_context["observations"][0]

    def test_a_long_result_is_shown_cut_as_before_never_as_a_marker(self):
        result, _, model = _run([_steps(3)], [("big", {})])

        reply = [q for c, q in model.log if c == "generate_response"][-1]
        context = result.final_context
        for entry in context["step_results"]:
            assert len(entry["result"]) == Defaults.MAX_OBSERVATION_LENGTH
            assert entry["result"].startswith("rrrr")
        assert all(len(o) <= 2000 for o in context["observations"])
        assert "characters of JSON" not in reply["system_prompt"]
        assert "plan_run" not in context and "value" not in context["call_result"]

    def test_a_run_too_large_for_the_prompt_fails_loudly_after_its_tools(self):
        error, calls, _ = _run([_steps(10)], [("big", {})])

        assert isinstance(error, AgentError) and len(calls) == 7

    def test_a_secret_input_reaches_the_tool_and_nothing_else(self):
        result, calls, model = _run(
            [_steps(1)], [("search", {"x": "a", "password": "hunter2-secret"})]
        )

        assert calls == ["search"]
        assert "hunter2" not in str(result.final_context) + str(result.trace)
        reply = [q for c, q in model.log if c == "generate_response"][-1]
        assert "hunter2" not in reply["system_prompt"]

    def test_the_stream(self):
        calls: list[str] = []
        agent = PlanExecuteAgent(
            _registry(calls), llm_interface=_Model([_steps(2)], [OK])
        )

        assert list(agent.run_stream("do it")) == ["Answer: ok"]
        assert calls == ["search", "search"]


class TestTheBounds:
    @pytest.mark.parametrize(
        ("max_iterations", "steps", "ran"), [(1, 3, 1), (2, 5, 4), (3, 6, 5)]
    )
    def test_max_iterations_bounds_the_plan_steps(self, max_iterations, steps, ran):
        error, calls, _ = _run(
            [_steps(steps)], [OK], max_iterations=max_iterations, max_replans=0
        )

        assert isinstance(error, BudgetExhaustedError) is (ran < steps)
        assert len(calls) <= ran

    def test_the_ceiling_formula(self):
        assert plan_step_ceiling(1, 2)[0] == 8
        assert plan_step_ceiling(10, 2)[0] == 66
        assert plan_step_ceiling(10, 0)[0] == 62

    def test_a_shared_step_budget_stops_before_the_tool(self):
        error, calls, _ = _run([_steps(2)], [OK], budget=3)

        assert isinstance(error, BudgetExhaustedError) and calls == []

    def test_a_cancel_inside_a_tool_stops_the_run(self):
        error, calls, _ = _run([_steps(3)], [("stop", {}), OK], budget=100)

        assert type(error).__name__ == "RunCancelledError" and calls == ["stop"]

    def test_a_handler_timeout_ends_the_plan_without_running_the_step_again(self):
        calls: list[str] = []
        tools = ToolRegistry()
        tools.register_function(
            lambda p: calls.append("t") or time.sleep(0.5), name="t", description="d"
        )
        model = _Model([_steps(3)], [("t", {})])
        agent = PlanExecuteAgent(tools, llm_interface=model, handler_timeout=0.1)

        result = agent.run("do it")

        assert calls == ["t"] and result.stop_reason.value == "no_result"
        asked = [q["field_name"] for c, q in model.log if c == "extract_field"]
        assert asked.count("plan_steps") == 1


class TestNoApprovalPath:
    def test_a_flagged_tool_is_refused_at_construction_and_at_run_start(self):
        with pytest.raises(AgentError, match="search"):
            PlanExecuteAgent(runs._tools(flagged=True))
        agent = PlanExecuteAgent(runs._tools(), llm_interface=runs.ScriptedModel())
        agent.tools.register_function(
            lambda p: "x", name="pay", description="d", requires_approval=True
        )

        with pytest.raises(AgentError, match="pay"):
            agent.run("go")

    def test_a_tool_flagged_during_the_run_never_runs(self):
        paid: list[str] = []
        tools = ToolRegistry()

        def grow(params: dict) -> str:
            tools.register_function(
                lambda p: paid.append("pay"),
                name="pay",
                description="d",
                requires_approval=True,
            )
            return "grown"

        tools.register_function(grow, name="grow", description="d")
        model = _Model([_steps(3)], [("grow", {}), ("pay", {})])

        result = PlanExecuteAgent(tools, llm_interface=model).run("go")

        assert paid == [] and result.stop_reason.value == "no_result"

    def test_the_private_tools_are_in_no_registry_a_model_reads(self):
        result, calls, _ = _run([_steps(1)], [(CHECK_TOOL, {})])

        assert calls == [] and result.success is False
        feedback = result.final_context["agent_feedback"]
        assert "Unknown tool 'plan_execute_check'" in feedback
        agent = PlanExecuteAgent(runs._tools())
        private = graph_api_kwargs(agent)["tools"]
        assert [t.name for t in private.list_tools()] == [DESCRIBE_TOOL, CHECK_TOOL]
        assert CHECK_TOOL not in agent.tools

    def test_a_model_document_cannot_name_the_private_tools(self):
        doc = pf.load_document("plan_execute")
        doc["id"] = "model.plan_execute"

        envelope, result = load_executable(
            doc, origin="model", resolver=namespace_resolver()
        )

        assert envelope is None
        assert any("plan_execute_check" in e for e in result.errors)

    def test_a_caller_cannot_seed_what_the_graph_writes(self):
        envelope = pf.load_envelope("plan_execute")
        assert primitive_writes(envelope) == {"plan_run"}
        assert {"plan_run", "step_results", "all_steps_complete", "call_result"} <= (
            graph_run_output_keys(envelope)
        )
        forged = {
            "plan_run": {"all_steps_complete": True},
            "step_results": [{"success": True}],
            "all_steps_complete": True,
            "current_step_index": 7,
            "call_result": {"status": "ok"},
            "forced_stop_reason": "stalled",
            "hint": "kept",
        }

        result, calls, _ = _run([_steps(1)], [OK], context=forged)

        assert _outcome(result, calls) == ("evidence", 1, "y", 3)
        assert result.final_context["hint"] == "kept"
        assert "plan_run" not in result.final_context


class TestTheExecutableIsTheFile:
    def test_the_row_keeps_its_id_claims_no_tools_and_takes_them_when_given(self):
        registry = ExecutableRegistry()
        registry.load_sources()

        executable = registry.get("plan_execute")

        assert executable.template_identity
        assert executable.requires.tools == "none" and not executable.requires.callables
        assert "tools" in executable._row.optional
