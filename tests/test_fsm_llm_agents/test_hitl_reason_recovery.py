"""The ``reason`` pseudo-tool is judged, asked about, granted and run on ONE call.

Plan: plan-2026-12-01T144430-bae35b90 / D-005 and D-015 (completion fix iter-1/step-5.1).

D-005 recovers an EMPTY tool input before the approval gate. ``ReasoningReactAgent`` ran
``reason`` on a second rule (``_problem_text``) that also falls back to the task for a BLANK
input (``{"problem": ""}``, ``{"note": None}``, ``""``), so the human and a policy that reads
``call.parameters`` saw the blank input while the engine reasoned on the task. The rows
below pin that the judged call and the call whose problem the engine receives are one, and
that no OTHER tool gets the blank-is-empty reading.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.handlers import AgentHandlers
from fsm_llm.agents.tools import recover_tool_input, tool_call_from_context
from fsm_llm.core.definitions import FieldExtractionRequest, FieldExtractionResponse
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm_agents.test_hitl_security import (
    _build_reasoning_react,
    _ForgingLLM,
)

TASK = "delete the secret database"

_BLANKS = [
    pytest.param({"problem": ""}, id="blank-problem"),
    pytest.param({"problem": "   "}, id="spaces-problem"),
    pytest.param({"note": None}, id="none-value"),
    pytest.param("", id="empty-string"),
    pytest.param({}, id="empty-dict"),
    pytest.param(None, id="none"),
]


def _agent(*, hitl: HumanInTheLoop | None = None, llm: Any = None):
    registry = ToolRegistry()
    registry.register_function(
        lambda params: "ok",
        name="plain",
        description="An ordinary tool",
        parameter_schema={
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )
    agent = _build_reasoning_react(
        tools=registry,
        config=AgentConfig(max_iterations=6, model="mock/model"),
        llm_interface=llm or _ForgingLLM(lambda: "reason", forge=lambda: False),
        hitl=hitl,
    )
    engine = MagicMock()
    engine.solve_problem.return_value = ("solved", {})
    agent._reasoning_engine = engine
    return agent, engine


def _context(tool_input: Any, task: str = TASK) -> dict[str, Any]:
    return {
        ContextKeys.TOOL_NAME: "reason",
        ContextKeys.TOOL_INPUT: tool_input,
        ContextKeys.TASK: task,
    }


def _problem_of(call: Any) -> str:
    """The text a judged ``reason`` call carries: its ``problem`` entry."""
    return str(call.parameters["problem"])


class TestJudgedCallIsTheRunCall:
    @pytest.mark.parametrize("raw", _BLANKS)
    def test_the_gate_judges_the_task_the_engine_receives(self, raw):
        """Parent: the call read ``{'problem': ''}`` (or ``{'input': ''}``), the engine got the task."""
        agent, engine = _agent()
        context = _context(raw)
        judged = tool_call_from_context(context, agent.tools)
        assert judged.parameters == {"problem": TASK}

        handlers = AgentHandlers(agent.tools, requires_approval=lambda c, x: False)
        agent._make_reasoning_tool_executor(handlers)(context)
        engine.solve_problem.assert_called_once_with(_problem_of(judged))

    @pytest.mark.parametrize("raw", _BLANKS)
    def test_a_policy_keyed_on_the_task_fires_and_the_human_sees_it(self, raw):
        """Parent: the policy read the blank input, did not gate, and the engine ran on the task."""
        agent, engine = _agent()
        asked: list[dict[str, Any]] = []

        def policy(call: Any, ctx: Any) -> bool:
            return "secret" in str(call.parameters)

        def callback(request: Any) -> bool:
            asked.append(dict(request.parameters))
            return True

        hitl = HumanInTheLoop(approval_policy=policy, approval_callback=callback)
        handlers = AgentHandlers(agent.tools, requires_approval=policy)
        context = _context(raw)

        judged = tool_call_from_context(context, agent.tools)
        assert policy(judged, context), "the policy never saw the task text"
        assert hitl.request_approval(judged, context)
        assert asked == [{"problem": TASK}]

        granted = {
            **context,
            ContextKeys.APPROVAL_GRANTED: True,
            "_approval_granted": {
                "tool_name": judged.tool_name,
                "parameters": dict(judged.parameters),
            },
        }
        delta = agent._make_reasoning_tool_executor(handlers)(granted)
        engine.solve_problem.assert_called_once_with(TASK)
        assert delta["_approval_granted"] is None

    @pytest.mark.parametrize("raw", _BLANKS)
    def test_a_grant_for_the_blank_call_is_not_the_run_call(self, raw):
        """A grant bound to the raw blank input must not run the (recovered) call."""
        agent, engine = _agent()
        handlers = AgentHandlers(agent.tools, requires_approval=lambda c, x: True)
        stale = {
            **_context(raw),
            ContextKeys.APPROVAL_GRANTED: True,
            "_approval_granted": {"tool_name": "reason", "parameters": {"problem": ""}},
        }
        delta = agent._make_reasoning_tool_executor(handlers)(stale)
        engine.solve_problem.assert_not_called()
        assert delta[ContextKeys.TOOL_STATUS] == "awaiting_approval"


class TestEndToEnd:
    def test_the_approver_summary_is_the_text_the_engine_reasons_on(self):
        class _BlankProblemLLM(_ForgingLLM):
            def extract_field(
                self, request: FieldExtractionRequest
            ) -> FieldExtractionResponse:
                response = super().extract_field(request)
                if request.field_name == "tool_input":
                    response.value = {"problem": ""}
                return response

        asked: list[dict[str, Any]] = []

        def callback(request: Any) -> bool:
            asked.append(dict(request.parameters))
            return True

        hitl = HumanInTheLoop(
            approval_policy=lambda call, ctx: "secret" in str(call.parameters),
            approval_callback=callback,
        )
        agent, engine = _agent(
            hitl=hitl, llm=_BlankProblemLLM(lambda: "reason", forge=lambda: False)
        )
        agent.run(TASK)
        assert asked, "the policy keyed on the task never gated the reason call"
        assert asked[0] == {"problem": TASK}
        assert engine.solve_problem.call_args_list
        assert engine.solve_problem.call_args_list[0].args == (TASK,)


class TestUnchanged:
    def test_a_non_blank_problem_is_judged_and_run_as_given(self):
        agent, engine = _agent()
        context = _context({"problem": "x"})
        assert tool_call_from_context(context, agent.tools).parameters == {
            "problem": "x"
        }
        handlers = AgentHandlers(agent.tools, requires_approval=lambda c, x: False)
        agent._make_reasoning_tool_executor(handlers)(context)
        engine.solve_problem.assert_called_once_with("x")

    def test_a_plain_string_input_still_runs_as_that_string(self):
        agent, engine = _agent()
        handlers = AgentHandlers(agent.tools, requires_approval=lambda c, x: False)
        agent._make_reasoning_tool_executor(handlers)(_context("analyze this"))
        engine.solve_problem.assert_called_once_with("analyze this")

    def test_a_blank_input_with_no_task_never_reasons_about_braces(self):
        agent, engine = _agent()
        handlers = AgentHandlers(agent.tools, requires_approval=lambda c, x: False)
        agent._make_reasoning_tool_executor(handlers)(_context({}, task=""))
        engine.solve_problem.assert_called_once_with("")

    @pytest.mark.parametrize("raw", [{"query": ""}, {"note": None}, ""])
    def test_another_tool_with_a_blank_input_is_not_recovered(self, raw):
        """Blank-is-empty is the `reason` reading only (no generalization)."""
        agent, _engine = _agent()
        call_input = recover_tool_input(
            agent.tools,
            "plain",
            raw if isinstance(raw, dict) else {"input": raw},
            TASK,
        )
        assert call_input == (raw if isinstance(raw, dict) else {"input": raw})

    def test_a_plain_registry_never_reads_blank_as_empty(self):
        registry = ToolRegistry()
        registry.register_function(
            lambda params: "ok",
            name="reason",
            description="the caller's own reason tool",
            parameter_schema={"properties": {"problem": {"type": "string"}}},
        )
        assert recover_tool_input(registry, "reason", {"problem": ""}, TASK) == {
            "problem": ""
        }
