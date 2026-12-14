"""The workflow builder writes an FSM and its tools; ``API`` runs them."""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import ResponseGenerationResponse
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.workflows.builder import END, FAILED, Workflow
from fsm_llm.workflows.exceptions import WorkflowDefinitionError
from tests import pattern_runs as runs


def _total(order_id: str) -> dict[str, Any]:
    return {"total": 1200 if order_id == "big" else 10}


def _order() -> Workflow:
    return (
        Workflow("order")
        .step("check", _total, takes=["order_id"], gives=["total"],
              when=[({">": [{"var": "total"}, 100]}, "manual")], next="auto")
        .step("manual", lambda total: {"lane": "manual"}, takes=["total"],
              gives=["lane"], next=END)
        .step("auto", lambda total: {"lane": "auto"}, takes=["total"], gives=["lane"])
    )  # fmt: skip


@pytest.mark.parametrize("order_id, lane", [("big", "manual"), ("x", "auto")])
def test_a_sequence_and_its_branch_run_with_no_model(
    order_id: str, lane: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    result = _order().run({"order_id": order_id})

    assert (result.status, result.reason) == (Status.OK, None)
    assert result.outputs["lane"] == lane


def test_a_switch_and_an_assign() -> None:
    result = (
        Workflow("route")
        .switch("route", "kind", {"a": "first"}, default="second")
        .assign("first", {"seen": "a"}, next=END)
        .assign("second", {"seen": "other"})
        .run({"kind": "zz"})
    )
    assert result.outputs["seen"] == "other"


def test_parallel_parts_are_merged() -> None:
    result = (
        Workflow("fan")
        .parallel(
            "both",
            [
                ("stock", lambda sku: {"stock": 5}, ["sku"], ["stock"]),
                ("price", lambda sku: {"price": 9}, ["sku"], ["price"]),
            ],
        )
        .step("sum", lambda stock, price: {"worth": stock * price},
              takes=["stock", "price"], gives=["worth"])
        .run({"sku": "s"})
    )  # fmt: skip
    assert (result.status, result.outputs["worth"]) == (Status.OK, 45)


def test_a_failing_part_takes_the_failure_edge() -> None:
    def broken() -> dict[str, Any]:
        raise ValueError("no")

    result = (
        Workflow("fan")
        .parallel(
            "both", [("a", lambda: {"a": 1}, [], ["a"]), ("b", broken, [], ["b"])]
        )
        .run()
    )
    assert (result.status, result.reason) == (Status.FAILED, Reason.BRANCH_FAILED)


@pytest.mark.parametrize(
    "retries, status, calls", [(2, Status.OK, 3), (1, Status.FAILED, 2)]
)
def test_a_step_is_retried_a_bounded_number_of_times(
    retries: int, status: Status, calls: int
) -> None:
    seen: list[int] = []

    def flaky() -> dict[str, Any]:
        seen.append(1)
        if len(seen) < 3:
            raise RuntimeError("not yet")
        return {"sent": True}

    result = Workflow("send").step("send", flaky, gives=["sent"], retries=retries).run()

    assert (result.status, len(seen)) == (status, calls)


def test_a_failure_goes_where_the_step_says() -> None:
    def broken() -> dict[str, Any]:
        raise ValueError("no")

    result = (
        Workflow("f")
        .step("try_it", broken, on_error="fallback", next=END)
        .assign("fallback", {"used": "fallback"})
        .run()
    )
    assert (result.status, result.outputs["used"]) == (Status.OK, "fallback")


def test_a_step_that_returns_no_declared_key_fails() -> None:
    result = Workflow("f").step("s", lambda: {"other": 1}, gives=["x"]).run()

    assert (result.status, result.reason) == (Status.FAILED, Reason.RETURN_KEYS_MISSING)


def test_async_functions_and_dependency_waves() -> None:
    async def one() -> dict[str, Any]:
        return {"x": 1}

    flow = (
        Workflow("waves")
        .step("one", one, gives=["x"])
        .step("two", lambda: {"y": 2}, gives=["y"])
        .step("three", lambda x, y: {"z": x + y}, takes=["x", "y"], gives=["z"],
              after=["one", "two"])
    )  # fmt: skip
    definition, _ = flow.build()
    assert "parallel" in definition["states"]["wave_one_two"]
    assert flow.run().outputs["z"] == 3


def test_a_wait_suspends_until_it_is_notified() -> None:
    api = (
        Workflow("approval")
        .wait("ask", "approved", correlation_key="order_id", gives={"by": "value.by"})
        .step("note", lambda by: {"note": by}, takes=["by"], gives=["note"])
        .api()
    )
    conversation_id, _ = api.start_conversation({"order_id": "A"})
    api.run_until_terminal(conversation_id, max_steps=10)
    assert api.get_suspension(conversation_id) is Reason.AWAITING_NOTICE

    api.notify(conversation_id, "approved", {"by": "ann"}, correlation="A")
    api.run_until_terminal(conversation_id, max_steps=10)

    assert api.get_data(conversation_id)["note"] == "ann"


def test_a_built_in_pattern_is_called_by_its_id() -> None:
    registry = ExecutableRegistry()
    registry.load_sources()
    result = (
        Workflow("vote")
        .call("vote", "self_consistency", takes={"task": {"var": "question"}},
              gives={"verdict": "answer"})
        .run({"question": "q?"}, llm_interface=runs.ScriptedModel(), targets=registry)
    )  # fmt: skip
    assert (result.status, result.outputs["verdict"]) == (Status.OK, "Answer: ok")


class _Desk(runs.ScriptedModel):
    """One model for two agents: it answers by the instructions of the one that asks."""

    def __init__(self, routes: list[str]) -> None:
        super().__init__()
        self.routes, self.asked = list(routes), []

    def generate_response(self, request: Any) -> ResponseGenerationResponse:
        member = "billing" if "You do billing" in request.system_prompt else "triage"
        self.asked.append(member)
        message = "refunded" if member == "billing" else self.routes.pop(0)
        return ResponseGenerationResponse(
            message=message, message_type="response", reasoning="m"
        )


@pytest.mark.parametrize(
    "routes, status, hand_offs",
    [(["billing", "done"], Status.OK, 1), (["billing"] * 2, Status.FAILED, 2)],
)
def test_two_agents_hand_a_task_over_in_a_bounded_loop(
    routes: list[str], status: Status, hand_offs: int
) -> None:
    registry = ExecutableRegistry()
    for name, role in (("triage", "You route."), ("billing", "You do billing.")):
        agent = Agent("react", runs._tools(), instructions=role)
        registry.register(agent.as_executable(name))
    task = {"task": {"var": "question"}}
    desk = (
        Workflow("desk")
        .call("triage", "triage", takes=task, gives={"route": "answer"})
        .switch("route_it", "route", {"billing": "billing"}, default=END)
        .call("billing", "billing", takes=task, gives={"reply": "answer"})
        # at most two hand-offs
        .branch("again", [({"<": [{"var": "visits.triage"}, 2]}, "triage")], FAILED)
    )
    model = _Desk(routes)
    result = desk.run({"question": "my bill?"}, llm_interface=model, targets=registry)

    assert (result.status, result.outputs["reply"]) == (status, "refunded")
    assert model.asked.count("billing") == hand_offs
    assert model.asked.count("triage") == len(routes)


def test_a_state_written_by_hand_is_taken_as_it_is() -> None:
    result = (
        Workflow("raw")
        .state("mark", {"response_instructions": "", "set": {"m": 1}})
        .run()
    )
    assert result.outputs["m"] == 1


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda: Workflow("w").build(), "no step"),
        (lambda: Workflow("w").assign("end", {}), "already taken"),
        (lambda: Workflow("w").assign("a b", {}), "identifier"),
        (lambda: Workflow("w").assign("a", {}, next="nowhere").build(), "unknown step"),
        (lambda: Workflow("w").step("a", "not a function"), "needs a function"),
        (lambda: Workflow("w").assign("a", {}, after=["zz"]).build(), "unknown step"),
        (
            lambda: Workflow("w").assign("a", {}, after=["b"])
            .assign("b", {}, after=["a"]).build(),
            "cycle",
        ),
        (lambda: Workflow("w").assign("a", {"_hidden": 1}).build(), "not a valid FSM"),
    ],
)  # fmt: skip
def test_a_flow_that_cannot_be_built_is_refused(build: Any, message: str) -> None:
    with pytest.raises(WorkflowDefinitionError, match=message):
        build()


def test_the_terminal_states_are_named() -> None:
    definition, tools = _order().build()

    assert {END, FAILED} <= set(definition["states"])
    assert sorted(t.name for t in tools.list_tools()) == ["auto", "check", "manual"]
