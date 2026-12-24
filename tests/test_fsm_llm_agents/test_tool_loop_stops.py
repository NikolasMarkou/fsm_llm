"""A pattern that runs several tools in one step starts none after the run was stopped."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pytest

from fsm_llm.agents import create_agent
from fsm_llm.agents.constants import Defaults
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FieldExtractionResponse
from fsm_llm.engine.context import CancelToken, RunBudget, RunContext
from fsm_llm.testing import ScriptedLLM, final_reply, tool_call_reply
from fsm_llm.tools import ToolRegistry

_CALLS = [("t", {"to": str(i)}) for i in range(8)]
#: What the ``detail`` of every agent run names, a stopped one too: hosts read them unguarded.
_FACTS = {"stop_reason", "iterations_used", "tools_used", "trace"}


class _Plans(ScriptedLLM):
    """Answers the plan of ``rewoo`` with one step per entry of ``steps``."""

    steps = _CALLS

    def extract_field(self, request: Any) -> FieldExtractionResponse:
        plan = [
            {"plan_id": i, "tool_name": name, "tool_input": given}
            for i, (name, given) in enumerate(self.steps, 1)
        ]
        hit = request.field_name == "plan_blueprint"
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=plan if hit else None,
            confidence=1.0,
            is_valid=hit,
        )


def _run(pattern: str, body: Callable[[str], str], steps: Any = _CALLS, **more: Any):
    tools = ToolRegistry()
    tools.register_function(body, name="t", description="t")
    script = [tool_call_reply(*steps), final_reply("x")]
    llm = _Plans(script if pattern == "native_fc" else [], default_response="x")
    llm.steps = steps
    return create_agent(pattern, tools, llm_interface=llm, **more).run("go")


@pytest.mark.parametrize("pattern", ["rewoo", "native_fc"])
def test_a_cancel_inside_a_tool_starts_no_further_tool(pattern: str) -> None:
    ran, token = [], CancelToken()

    def body(to: str) -> str:
        ran.append(to)
        if len(ran) == 2:
            token.cancel()
        return "s"

    result = _run(pattern, body, context=RunContext(cancel=token))
    assert ran == ["0", "1"]
    assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
    assert _FACTS <= set(result.detail)


@pytest.mark.parametrize("pattern", ["rewoo", "native_fc"])
@pytest.mark.parametrize(
    "limit",
    [
        {"timeout_seconds": 0.3},
        {"context": RunContext(max_seconds=0.3)},
        {"context": lambda: RunContext(budget=RunBudget(max_seconds=0.3))},
    ],
    ids=["own", "context", "shared"],
)
def test_a_spent_clock_starts_no_further_tool(pattern: str, limit: Any) -> None:
    ran = []

    def body(to: str) -> str:
        ran.append(to)
        time.sleep(0.4)
        return "s"

    given = {k: v() if callable(v) else v for k, v in limit.items()}
    result = _run(pattern, body, **given)
    assert ran == ["0"]
    assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
    assert _FACTS <= set(result.detail)


def test_a_plan_of_rewoo_is_capped() -> None:
    ran: list[str] = []

    def body(to: str) -> str:
        ran.append(to)
        return "s"

    many = [("t", {"to": str(i)}) for i in range(Defaults.MAX_PLAN_STEPS + 5)]
    _run("rewoo", body, many)
    assert ran == [str(i) for i in range(Defaults.MAX_PLAN_STEPS)]


def test_a_stopped_run_names_the_tools_it_ran() -> None:
    def body(to: str) -> str:
        time.sleep(0.4)
        return "s"

    result = _run("native_fc", body, _CALLS[:1], timeout_seconds=0.3)
    assert result.status is Status.ABORTED and result.detail["stop_reason"] is None
    assert result.detail["tools_used"] == ["t"]


def test_a_run_refused_before_its_first_step_did_nothing() -> None:
    budget = RunBudget(max_steps=1)  # steps, not seconds: a clock tick may be 15 ms
    budget.charge()
    result = _run("native_fc", lambda to: to, context=RunContext(budget=budget))
    assert result.status is Status.ABORTED
    assert (result.detail["iterations_used"], result.detail["tools_used"]) == (0, [])
