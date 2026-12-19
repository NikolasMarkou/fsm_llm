"""A ``rewoo`` plan cut off at ``max_tokens`` ends in the terminal ``plan_cut`` state of ``patterns/rewoo.json``.

The state ``say``s why (no model call), writes the keys the run is judged on and has no edge out: the run ends
``failed`` with the stop reason ``truncated`` after ONE step, and no reply request is made. The solve request
the handler agent made and discarded is gone. Every row reads the result ``Agent.run`` returns, the reply the
caller gets, and the requests the model was sent.
"""

from __future__ import annotations

from typing import Any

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

    def test_a_plan_that_was_lost_and_cut_ends_the_same_way(self):
        result, model, _ = _run(rows.PlanModel(None, cut=True))

        assert result.answer == CUT_ANSWER
        assert result.detail["stop_reason"] == StopReason.TRUNCATED.value
        assert "generate_response" not in _requests(model)


class TestCancelAndBudgetAroundACutPlan:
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
