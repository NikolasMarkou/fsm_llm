"""A Plan-and-Execute run with no tool reports what it did (plan 276ef57a, iteration 2, step 21).

The cause, from the trace of a model-built ``plan_execute`` preset on a 9b: the run walked the whole
pattern (plan, three steps, ``synthesize``) and wrote its answer, and ended ``failed/no_result``
because every ``step_results`` entry carried ``success: false``: the flag was tied to a tool status
and a run with no tool has none (and the false flags were read by the ``synthesize`` reply, which
said the steps had failed). D-041: without a tool a step with a recorded result is the execution;
with tools D-001 stands (a narrated step is not evidence), a step with no result and a run that said
nothing stay ``failed``.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents.constants import ContextKeys, ErrorMessages
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.handlers.context import HandlerContext
from fsm_llm.agents.handlers.plan_execute import make_result_checker
from fsm_llm.agents.meta_builders.executables import compile_agent, default_registry
from fsm_llm.agents.plan_execute import PlanExecuteAgent
from fsm_llm.agents.tools import has_tools
from fsm_llm.core.codes import Status
from fsm_llm.engine.context import RunContext
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry

_PLAN = ["draft the text", "polish the text"]


def _llm(**extra: Any) -> ScriptedLLM:
    data = {"plan_steps": _PLAN, "step_result": "the text, done", **extra}
    data = {k: v for k, v in data.items() if v is not None}
    return ScriptedLLM(extraction_data=data, default_response="Here is the plan.")


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(lambda a: a, name="echo", description="echo")
    return registry


def _step(context: dict[str, Any], *, toolless: bool) -> dict[str, Any]:
    base = {
        ContextKeys.PLAN_STEPS: ["step 1"],
        ContextKeys.CURRENT_STEP_INDEX: 0,
        **context,
    }
    return make_result_checker(2, toolless=toolless)(base)


class TestTheCheckerWithNoTool:
    def test_a_recorded_result_is_a_success_when_the_run_has_no_tool(self):
        entries = _step({"step_result": "did it"}, toolless=True)[
            ContextKeys.STEP_RESULTS
        ]
        assert entries == [{"step_index": 0, "result": "did it", "success": True}]

    def test_a_narrated_step_still_fails_when_the_run_has_tools(self):
        entries = _step({"step_result": "did it"}, toolless=False)[
            ContextKeys.STEP_RESULTS
        ]
        assert entries[0]["success"] is False

    def test_a_step_with_no_result_records_nothing_even_with_no_tool(self):
        updates = _step({"step_result": ""}, toolless=True)
        assert updates[ContextKeys.STEP_RESULTS] == []

    def test_a_failed_step_is_never_a_success(self):
        entries = _step(
            {"step_result": "x", ContextKeys.TOOL_STATUS: "failed"}, toolless=True
        )[ContextKeys.STEP_RESULTS]
        assert entries[0]["success"] is False

    def test_the_default_is_the_rule_with_tools(self):
        updates = make_result_checker(2)(
            {
                ContextKeys.PLAN_STEPS: ["s"],
                ContextKeys.CURRENT_STEP_INDEX: 0,
                "step_result": "did it",
            }
        )
        assert updates[ContextKeys.STEP_RESULTS][0]["success"] is False

    def test_an_empty_registry_has_no_tool(self):
        assert has_tools(None) is False
        assert has_tools(ToolRegistry()) is False
        assert has_tools(_registry()) is True
        assert HandlerContext(tools=ToolRegistry()).tools is not None


class TestARunWithNoTool:
    def _run(self, llm: ScriptedLLM, **kwargs: Any):
        agent = PlanExecuteAgent(
            config=AgentConfig(max_iterations=20, timeout_seconds=30.0),
            llm_interface=llm,
            **kwargs,
        )
        return agent.run("Write a short text")

    def test_a_run_that_walked_its_plan_and_answered_is_ok(self):
        result = self._run(_llm())
        assert result.final_context[ContextKeys.ALL_STEPS_COMPLETE] is True
        assert [e["success"] for e in result.final_context["step_results"]] == [
            True,
            True,
        ]
        assert result.answer == "Here is the plan."
        assert result.status is Status.OK and result.success is True
        assert result.stop_reason == "evidence"

    def test_the_reply_is_not_shown_a_failed_step(self):
        """The ``synthesize`` reply reads ``step_results``: no false flag may reach it."""
        llm = _llm()
        self._run(llm)
        prompt = llm.calls("generate_response")[-1].system_prompt
        assert '"success": true' in prompt
        assert '"success": false' not in prompt

    def test_a_run_whose_steps_produced_nothing_stays_failed_with_an_answer(self):
        result = self._run(_llm(step_result=None))
        assert result.final_context["step_results"] == []
        assert result.answer == "Here is the plan."  # text alone is not a result
        assert result.status is Status.FAILED
        assert result.stop_reason == "no_result"

    def test_a_run_that_said_nothing_stays_failed(self):
        llm = ScriptedLLM(
            extraction_data={"plan_steps": _PLAN, "step_result": "did it"},
            default_response="",
        )
        result = self._run(llm)
        assert result.answer == ErrorMessages.NO_ANSWER
        assert result.final_context["step_results"]  # the steps did record results
        assert result.status is Status.FAILED
        assert result.stop_reason == "no_result"

    def test_a_run_with_tools_that_names_no_tool_stays_failed(self):
        llm = _llm(tool_name="none", tool_input={})
        result = self._run(llm, tools=_registry())
        assert [e["success"] for e in result.final_context["step_results"]] == [
            False,
            False,
        ]
        assert result.status is Status.FAILED
        assert result.stop_reason == "no_result"

    @pytest.mark.parametrize("replans", [0, 1])
    def test_a_capped_plan_with_no_tool_is_still_forced_to_no_result(self, replans):
        """The cap rule of the checker (``forced_stop_reason``) is not the success rule."""
        updates = make_result_checker(replans, toolless=True)(
            {
                ContextKeys.PLAN_STEPS: ["s"],
                ContextKeys.CURRENT_STEP_INDEX: 0,
                "step_result": "x",
                ContextKeys.TOOL_STATUS: "failed",
                ContextKeys.REPLAN_COUNT: replans,
            }
        )
        assert updates[ContextKeys.FORCED_STOP_REASON] == "no_result"


class TestABuiltAgentRunsOk:
    """The path of the live finding: a preset the meta-builder compiled, run by its registry id."""

    def _run(self, llm: ScriptedLLM):
        registry = default_registry()
        doc = compile_agent(
            "Launch planner", "d", "plan_execute", "Plan {{request}} in 3 steps", {}
        )
        registry.add_document(doc)
        return registry.get(doc["id"]).run(
            {"request": "a bakery newsletter"},
            context=RunContext(llm_interface=llm, registry=registry),
        )

    def test_a_preset_over_plan_execute_that_finishes_reports_ok(self):
        result = self._run(_llm())
        assert result.status is Status.OK
        assert result.answer == "Here is the plan."
        assert result.detail["stop_reason"] == "evidence"

    def test_a_preset_whose_model_gives_no_step_result_is_failed_not_ok(self):
        result = self._run(_llm(step_result=None))
        assert result.status is Status.FAILED
        assert result.detail["stop_reason"] == "no_result"
        assert result.answer  # the text is still handed back
