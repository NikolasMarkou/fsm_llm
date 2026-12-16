"""A ``rewoo`` plan cut off at ``max_tokens`` ends in the terminal ``plan_cut`` state of ``patterns/rewoo.json``.

The state ``say``s why (no model call), writes the keys the run is judged on and has no edge out: the run ends
``failed`` with the stop reason ``truncated`` after ONE step, and no reply request is made. The solve request
the handler agent made and discarded is gone. Every row reads the result ``Agent.run`` returns, the reply the
caller gets, and the requests the model was sent.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import ContextKeys, StopReason
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import State
from fsm_llm.engine.context import CancelToken, RunBudget, RunContext
from tests import rewoo_rows as rows
from tests.agent_reads import fsm_for_run

CUT_ANSWER = (
    "The plan was cut off at max_tokens before it was complete, so no tool ran. "
    "Raise the max_tokens setting of the agent (or LLM_MAX_TOKENS) or give the agent a smaller task."
)


class _CancelsOnPlan(rows.PlanModel):
    """The cut plan reply that also sets the run's cancel token (the cancel lands in the step that cuts)."""

    def __init__(self, token: CancelToken) -> None:
        super().__init__(rows._ONE, cut=True)
        self.token = token

    def extract_field(self, request: Any) -> Any:
        reply = super().extract_field(request)
        if request.field_name == ContextKeys.PLAN_BLUEPRINT:
            self.token.cancel()
        return reply


def _run(
    model: rows.PlanModel | None = None,
    *,
    token: CancelToken | None = None,
    steps: int | None = None,
    **settings: Any,
) -> tuple[Any, rows.PlanModel, list[Any]]:
    """One ``rewoo`` run on a cut plan: ``(result, model, tool calls)``."""
    calls: list[Any] = []
    token = token or CancelToken()
    model = model or rows.PlanModel(rows._ONE, cut=True)
    context = RunContext(cancel=token, budget=RunBudget(steps) if steps else None)
    agent = Agent(
        "rewoo",
        rows.tools(calls, cancel=token),
        model="mock-model",
        max_iterations=settings.pop("max_iterations", 5),
        llm_interface=model,
        context=context,
    )
    return agent.run(rows.TASK), model, calls


def _requests(model: rows.PlanModel) -> list[str]:
    return [call for call, _ in model.log]


class TestTheCutPlanResult:
    def test_the_whole_result_is_the_cause_as_a_failed_truncated_run(self):
        result, _, calls = _run()

        assert calls == []
        assert (result.status, result.reason) == (Status.FAILED, None)
        assert result.success is False
        assert result.answer == CUT_ANSWER
        assert result.detail["stop_reason"] == StopReason.TRUNCATED.value
        assert result.detail["final_state"] == "plan_cut"
        assert result.detail["iterations_used"] == 2
        assert result.detail["tools_used"] == []
        assert result.outputs[ContextKeys.PLAN_CUT_OFF] is True
        assert result.outputs["evidence"] == {} and result.outputs["agent_trace"] == []

    def test_it_makes_the_plan_request_and_no_reply_request(self):
        # the parent made a second request here, the `solve` reply whose text was thrown away
        _, model, _ = _run()

        assert _requests(model) == ["extract_field"]

    def test_it_takes_one_step_where_the_handler_agent_took_two(self):
        result, _, _ = _run()

        assert result.detail["steps"] == 1

    @pytest.mark.parametrize("max_iterations", [1, 3, 4])
    def test_the_iteration_flags_are_those_of_a_run_that_reached_solve(
        self, max_iterations
    ):
        result, _, _ = _run(max_iterations=max_iterations)

        reached = max_iterations <= 3
        assert result.outputs["max_iterations_reached"] is reached
        assert result.outputs.get("should_terminate", False) is reached
        assert result.detail["stop_reason"] == StopReason.TRUNCATED.value

    def test_a_plan_that_was_lost_and_cut_ends_the_same_way(self):
        result, model, _ = _run(rows.PlanModel(None, cut=True))

        assert result.answer == CUT_ANSWER
        assert result.detail["stop_reason"] == StopReason.TRUNCATED.value
        assert "generate_response" not in _requests(model)

    def test_a_plan_that_is_not_cut_still_runs_the_tools_and_solves(self):
        result, model, calls = _run(rows.PlanModel(rows._ONE, cut=False))

        assert calls == [["search", {"x": "alpha"}]]
        assert result.success is True and result.answer != CUT_ANSWER
        assert _requests(model) == ["extract_field", "generate_response"]


class TestCancelAndBudgetAroundACutPlan:
    def test_a_token_set_before_the_run_stops_it_before_any_request(self):
        token = CancelToken()
        token.cancel()

        result, model, _ = _run(token=token)

        assert (result.status, result.reason.value) == (Status.ABORTED, "cancelled")
        assert model.log == []

    def test_a_cancel_inside_the_cutting_step_finds_the_run_finished(self):
        # a cancel is read between steps and the cut ends the run in its first one, where the handler
        # agent had one more step to stop before; the finished run reports itself
        token = CancelToken()

        result, model, _ = _run(_CancelsOnPlan(token), token=token)

        assert token.cancelled
        assert (result.status, result.detail["stop_reason"]) == (
            Status.FAILED,
            "truncated",
        )
        assert result.answer == CUT_ANSWER
        assert _requests(model) == ["extract_field"]

    def test_a_shared_budget_of_one_step_is_enough(self):
        result, _, _ = _run(steps=1)

        assert result.answer == CUT_ANSWER
        assert result.detail["stop_reason"] == "truncated"

    def test_a_spent_shared_budget_still_aborts_the_run(self):
        budget = RunBudget(1)
        budget.charge()
        calls: list[Any] = []
        model = rows.PlanModel(rows._ONE, cut=True)
        agent = Agent(
            "rewoo",
            rows.tools(calls),
            model="mock-model",
            llm_interface=model,
            context=RunContext(budget=budget),
        )

        result = agent.run(rows.TASK)

        assert (result.status, result.reason.value) == (Status.ABORTED, "budget_spent")
        assert model.log == []


class TestThePlanCutState:
    def _state(self) -> State:
        agent = Agent(
            "rewoo",
            rows.tools([]),
            model="mock-model",
            llm_interface=rows.PlanModel([]),
        )
        fsm = fsm_for_run(agent, rows.TASK, {})
        return State(**fsm["states"]["plan_cut"])

    def test_it_is_terminal_says_the_cause_and_names_its_outcome(self):
        state = self._state()

        assert state.transitions == []
        assert state.say == CUT_ANSWER
        assert state.result is not None and state.result.status is Status.FAILED

    def test_the_file_binds_no_hook_and_names_no_handler(self):
        agent = Agent(
            "rewoo",
            rows.tools([]),
            model="mock-model",
            llm_interface=rows.PlanModel([]),
        )

        assert not hasattr(agent.envelope.body.agent_block, "hooks")
        assert not hasattr(agent.envelope.requires, "handlers")
