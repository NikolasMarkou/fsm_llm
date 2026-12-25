"""A fan-out starts no further branch once a clock that bounds it is spent."""

from __future__ import annotations

import time
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import RunBudgetExceededError
from fsm_llm.engine.context import RunBudget, RunContext
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm import kind_corpus as kc


def _fan(tools: int) -> dict[str, Any]:
    status = {"var": "parallel_result.status"}
    return kc._fsm(
        "Fan",
        "fan",
        kc._state(
            "fan",
            response_instructions="",
            parallel={
                "branches": [{"target": f"t{n}"} for n in range(tools)],
                "max_concurrency": 1,
                "on_failure": "after",
            },
            transitions=[
                kc._go(
                    "after",
                    conditions=kc._when(
                        "parallel_result",
                        {"in": [status, ["ok", "failed", "aborted"]]},
                    ),
                )
            ],
        ),
        kc._state("after", response_instructions=""),
    )


def _run(**limits: Any) -> tuple[list[str], list[Any]]:
    """The tools that ran and the entry reasons of a fan-out of four tools of 0.2 s each."""
    ran: list[str] = []
    tools = ToolRegistry()

    def tool(name: str) -> Any:
        def body(given: dict[str, Any]) -> str:
            ran.append(name)
            time.sleep(0.2)
            return name

        return body

    for name in ("t0", "t1", "t2", "t3"):
        tools.register_function(
            tool(name), name=name, description=name, parameter_schema={"properties": {}}
        )
    context = limits.pop("context", None)
    api = API.from_definition(
        _fan(4), llm_interface=ScriptedLLM(), tools=tools, context=context
    )
    conversation_id, _ = api.start_conversation()
    if context is not None:
        context.budget.charge()  # the shared clock counts from its first charge
    try:
        api.run_until_terminal(conversation_id, max_steps=9, **limits)
    except RunBudgetExceededError:
        pass
    record = api.get_data(conversation_id)["parallel_result"]
    assert api._run_deadlines == {}
    return ran, [entry["reason"] for entry in record["value"]]


@pytest.mark.parametrize("clock", ["run", "shared"])
def test_a_spent_clock_starts_no_further_branch(clock: str) -> None:
    limits: dict[str, Any] = {"max_seconds": 0.3}
    if clock == "shared":
        limits = {"context": RunContext(budget=RunBudget(max_seconds=0.3))}
    ran, reasons = _run(**limits)
    # how many fit in is the speed of the machine: two on an idle one
    assert 1 <= len(ran) < 4 and ran == ["t0", "t1", "t2", "t3"][: len(ran)]
    late = 4 - len(ran)
    assert reasons == [None] * len(ran) + ["budget_spent"] * late


def test_a_clock_with_room_runs_them_all_in_order() -> None:
    ran, reasons = _run(max_seconds=30)
    assert (ran, reasons) == (["t0", "t1", "t2", "t3"], [None] * 4)
