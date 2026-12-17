"""The workflow builder writes an FSM and its tools; ``API`` runs them."""

from __future__ import annotations

from enum import Enum
from typing import Any

import pytest

from fsm_llm.agents import Agent
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import ResponseGenerationResponse
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.llm import ModelNotConfiguredError
from fsm_llm.workflows.builder import END, FAILED, Workflow
from fsm_llm.workflows.exceptions import WorkflowDefinitionError
from tests import pattern_runs as runs


class _Order(str, Enum):
    ASC = "asc"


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
    assert sorted(t.name for t in tools.list_tools()) == [
        "step_auto",
        "step_check",
        "step_manual",
    ]


# -- the review round of plan f5f132be (step 6.1) -----------------------------------------


def _ext_tools() -> Any:
    from fsm_llm.tools import ToolRegistry

    tools = ToolRegistry()
    tools.register_function(
        lambda q: {"r": q * 2},
        name="ext_tool",
        description="an external tool",
        parameter_schema={
            "type": "object",
            "properties": {"q": {}},
            "required": ["q"],
        },
    )
    return tools


def test_a_step_id_never_selects_a_target_of_the_registry() -> None:
    registry = ExecutableRegistry()
    registry.load_sources()
    ran: list[int] = []

    def mine() -> dict[str, Any]:
        ran.append(1)
        return {"x": 1}

    result = Workflow("n").step("self_consistency", mine, gives=["x"]).run(
        targets=registry, llm_interface=runs.ScriptedModel()
    )  # fmt: skip

    assert (result.status, result.outputs["x"], ran) == (Status.OK, 1, [1])


def test_a_wave_of_call_steps_applies_the_real_targets() -> None:
    flow = (
        Workflow("w")
        .step("start", lambda: {"q": 2}, gives=["q"])
        .call("c1", "ext_tool", takes=["q"], gives={"r1": "value.r"}, after=["start"])
        .call("c2", "ext_tool", takes=["q"], gives={"r2": "value.r"}, after=["start"])
    )  # fmt: skip
    result = flow.run(tools=_ext_tools())

    assert (result.status, result.outputs["r1"], result.outputs["r2"]) == (
        Status.OK, 4, 4,
    )  # fmt: skip


@pytest.mark.parametrize(
    "setting",
    [
        {"retries": 2},
        {"on_error": "handler"},
        {"next": END},
        {"when": [({"==": [1, 1]}, END)]},
        {"requires_approval": True},
    ],
)
def test_a_step_that_cannot_sit_in_a_wave_is_refused_at_build(
    setting: dict[str, Any],
) -> None:
    flow = (
        Workflow("w")
        .step("s0", lambda: {"z": 1}, gives=["z"])
        .step("a", lambda: {"x": 1}, gives=["x"], after=["s0"], **setting)
        .step("b", lambda: {"y": 1}, gives=["y"], after=["s0"])
        .assign("handler", {"h": 1}, after=["a", "b"])
    )
    with pytest.raises(WorkflowDefinitionError, match="cannot join the wave"):
        flow.build()


def test_a_failed_wave_reports_the_reason_of_its_parallel_state() -> None:
    def broken() -> dict[str, Any]:
        raise ValueError("no")

    flow = (
        Workflow("w")
        .step("a", broken, gives=["x"])
        .step("b", lambda: {"y": 1}, gives=["y"])
        .assign("after", {"z": 1}, after=["a", "b"])
    )
    result = flow.run()

    assert (result.status, result.reason) == (Status.FAILED, Reason.BRANCH_FAILED)


def _wave_step_named(name: str) -> Workflow:
    return (
        Workflow("d")
        .step("x", lambda: {"z": 1}, gives=["z"])
        .step("a", lambda: {"a1": 1}, gives=["a1"], after=["x"])
        .step("b", lambda: {"b1": 1}, gives=["b1"], after=["x"])
        .step(name, lambda: {"mine": 1}, gives=["mine"], after=["a", "b"])
    )


def _merge_state_named(name: str) -> Workflow:
    return (
        Workflow("e")
        .parallel("p", [("a", lambda: {"x": 1}, [], ["x"])])
        .assign(name, {"q": 1})
    )


@pytest.mark.parametrize(
    "flow",
    [
        _wave_step_named("wave_a_b"),
        _merge_state_named("p_merged"),
        Workflow("r").step("s", lambda: {}, retries=1).assign("s_retry", {}),
    ],
)
def test_a_name_the_builder_generates_never_replaces_a_step(flow: Workflow) -> None:
    with pytest.raises(WorkflowDefinitionError, match="is already taken"):
        flow.build()


@pytest.mark.parametrize("part", [lambda: {}, lambda: "text", lambda: {"x": None}])
def test_a_parallel_part_that_gives_no_declared_key_fails(part: Any) -> None:
    result = (
        Workflow("p")
        .parallel("p", [("a", part, [], ["x"]), ("b", lambda: {"y": 1}, [], ["y"])])
        .run()
    )
    assert result.status is Status.FAILED
    assert "x" not in result.outputs


def test_a_parallel_part_has_a_time_limit_of_its_own() -> None:
    import time

    result = (
        Workflow("p")
        .parallel("p", [("slow", lambda: time.sleep(0.5) or {"x": 1}, [], ["x"], 0.05)])
        .run()
    )
    assert (result.status, result.reason) == (Status.FAILED, Reason.BRANCH_FAILED)


class _Capture:
    """Stands in for ``API`` to read what the builder hands it."""

    kwargs: dict[str, Any]

    @classmethod
    def from_definition(cls, definition: Any, **kwargs: Any) -> str:
        cls.kwargs = kwargs
        return "api"


def test_the_model_comes_from_the_process_like_every_entry_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fsm_llm.workflows import builder

    monkeypatch.setattr(builder, "API", _Capture)
    speaking = Workflow("k").state("talk", {"response_instructions": "Say hi"})
    silent = Workflow("k").assign("a", {"b": 1})

    monkeypatch.setenv("LLM_MODEL", "ollama_chat/never-called")
    speaking.api()
    assert "llm_interface" not in _Capture.kwargs
    silent.api()
    assert "llm_interface" not in _Capture.kwargs

    monkeypatch.delenv("LLM_MODEL")
    silent.api()  # no state asks a model: the stand-in
    assert isinstance(_Capture.kwargs["llm_interface"], builder._NoModel)
    speaking.api()  # one does: `API` gives the error every entry point gives
    assert "llm_interface" not in _Capture.kwargs


def test_a_flow_that_asks_a_model_with_none_configured_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(ModelNotConfiguredError):
        Workflow("k").state("talk", {"response_instructions": "Say hi"}).api()


def test_the_tools_of_the_caller_join_the_tools_of_the_flow() -> None:
    flow = (
        Workflow("i")
        .step("s1", lambda: {"q": 5}, gives=["q"])
        .call("c", "ext_tool", takes=["q"], gives={"r": "value.r"})
    )
    result = flow.run(tools=_ext_tools())

    assert (result.status, result.outputs["r"]) == (Status.OK, 10)
    assert "ext_tool" not in [t.name for t in flow.build()[1].list_tools()]


def test_a_terminal_state_written_by_hand_gives_its_own_result() -> None:
    flow = (
        Workflow("r")
        .step("s", lambda: {"x": 1}, gives=["x"], next="finished")
        .state(
            "finished",
            {
                "response_instructions": "",
                "transitions": [],
                "result": {"status": "ok"},
            },
        )
    )
    assert flow.run().status is Status.OK


def test_a_spent_budget_is_a_result_not_a_raise() -> None:
    flow = (
        Workflow("h")
        .step("inc", lambda i: {"i": i + 1}, takes=["i"], gives=["i"])
        .branch("again", [({"==": [1, 1]}, "inc")], END)
    )
    result = flow.run({"i": 0}, max_steps=20)

    assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)


def test_retries_are_counted_for_each_entry_into_the_step() -> None:
    state = {"armed": 0, "passes": 0}

    def arm() -> dict[str, Any]:
        state["armed"] = 1  # the next call of `once` fails, a retry then succeeds
        return {"armed": True}

    def once(i: int) -> dict[str, Any]:
        state["passes"] += 1
        if state["armed"]:
            state["armed"] = 0
            raise RuntimeError("once")
        return {"i": i + 1}

    flow = (
        Workflow("f")
        .step("prep", arm, gives=["armed"])
        .step("s", once, takes=["i"], gives=["i"], retries=1)
        .branch("loop", [({"<": [{"var": "i"}, 3]}, "prep")], END)
    )
    result = flow.run({"i": 0})

    assert (result.status, result.outputs["i"]) == (Status.OK, 3)
    assert state["passes"] == 6  # each of the three passes failed once and was retried


def test_a_wave_keeps_the_timeout_of_a_function_step() -> None:
    # a function step keeps its own timeout inside a wave
    import time

    flow = (
        Workflow("w")
        .step("s0", lambda: {"z": 1}, gives=["z"])
        .step("a", lambda: time.sleep(0.5) or {"x": 1}, gives=["x"],
              timeout_seconds=0.05, after=["s0"])
        .step("b", lambda: {"y": 1}, gives=["y"], after=["s0"])
    )  # fmt: skip
    assert flow.run().status is Status.FAILED


def test_a_call_of_a_pattern_asks_a_model_and_a_call_of_a_tool_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    registry = ExecutableRegistry()
    registry.load_sources()
    pattern = Workflow("p").call("c", "self_consistency", takes={"task": "x"})
    with pytest.raises(ModelNotConfiguredError):
        pattern.api(targets=registry)

    tool = Workflow("t").call("c", "ext_tool", takes=["q"], gives={"r": "value.r"})
    result = tool.run({"q": 1}, targets=registry, tools=_ext_tools())
    assert (result.status, result.outputs["r"]) == (Status.OK, 2)


def test_the_correlation_key_of_a_wait_is_copied_not_given() -> None:
    flow = Workflow("w").step("mk", lambda: {"order_id": 7}, gives=["order_id"])
    with pytest.raises(WorkflowDefinitionError, match="handler_only_keys"):
        flow.wait("w", "paid", correlation_key="order_id").build()

    copied = (
        Workflow("w")
        .step("mk", lambda: {"oid": 7}, gives=["oid"])
        .assign("copy", {"order_id": {"var": "oid"}})
        .wait("w", "paid", correlation_key="order_id")
    )
    assert copied.run().reason is Reason.AWAITING_NOTICE


def _fails_on_pass_two() -> Workflow:
    calls = {"a": 0}

    def a() -> dict[str, Any]:
        calls["a"] += 1
        if calls["a"] == 2:
            raise RuntimeError("a fails on its second pass")
        return {"x": calls["a"]}

    return (
        Workflow("loop")
        .step("a", a, gives=["x"])
        # b gives nothing it declared, goes back to a, which fails the second time
        .step("b", lambda x: {}, takes=["x"], gives=["y"], on_error="a")
    )


def test_the_reason_of_a_loop_is_that_of_the_step_the_run_ended_on() -> None:
    result = _fails_on_pass_two().run()

    assert result.status is Status.FAILED
    assert result.outputs["b_result"]["reason"] == Reason.RETURN_KEYS_MISSING.value
    assert result.reason is Reason.UNEXPECTED_ERROR


def test_a_parallel_part_that_gives_no_key_says_so() -> None:
    result = (
        Workflow("p")
        .parallel(
            "p", [("a", lambda: {}, [], ["x"]), ("b", lambda: {"y": 1}, [], ["y"])]
        )
        .run()
    )
    assert (result.status, result.reason) == (Status.FAILED, Reason.RETURN_KEYS_MISSING)


def test_a_failed_greeting_of_a_frame_is_a_result_not_a_raise() -> None:
    from fsm_llm.workflows.builder import _NoModel

    registry = ExecutableRegistry()
    registry.load_sources()
    flow = Workflow("g").call("c", "debate", takes={"task": "x"}, gives={"v": "answer"})
    result = flow.run(targets=registry, llm_interface=_NoModel())

    assert (result.status, result.reason) == (Status.FAILED, Reason.PROVIDER_ERROR)


def test_a_state_with_a_fixed_reply_asks_no_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    result = (
        Workflow("s")
        .step("a", lambda: {"x": 1}, gives=["x"])
        .state("bye", {"say": "Done.", "transitions": []})
        .run()
    )
    assert result.status is Status.OK


def test_a_tool_that_takes_the_name_of_a_step_function_names_the_step() -> None:
    from fsm_llm.core.names import NameCollisionError
    from fsm_llm.tools import ToolRegistry

    host = ToolRegistry()
    host.register_function(
        lambda: {}, name="step_a", description="d",
        parameter_schema={"type": "object", "properties": {}},
    )  # fmt: skip
    with pytest.raises(NameCollisionError, match="step 'a'"):
        Workflow("c").step("a", lambda: {"x": 1}, gives=["x"]).api(tools=host)


def test_a_call_to_an_executable_cannot_join_a_wave_when_targets_are_known() -> None:
    registry = ExecutableRegistry()
    registry.load_sources()
    flow = (
        Workflow("w")
        .step("s0", lambda: {"z": 1}, gives=["z"])
        .call("c1", "debate", takes={"task": "x"}, after=["s0"])
        .step("c2", lambda: {"y": 1}, gives=["y"], after=["s0"])
    )
    with pytest.raises(WorkflowDefinitionError, match="only a tool can"):
        flow.api(targets=registry)


def test_the_outputs_hold_no_secret_looking_entry() -> None:
    """``outputs`` leaves a run under the one rule of ``runtime.filtering.visible_entries``:
    it dropped internal keys only and handed a seeded ``api_key`` back to the caller."""
    seed = {"x": 1, "api_key": "sk-test-123456789", "db_password": "hunter2"}
    result = (
        Workflow("keys").assign("note", {"seen": {"var": "x"}}).run({**seed, "_in": 1})
    )

    assert result.status is Status.OK
    assert result.outputs == {"x": 1, "seen": 1}


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("object_key", "3f2b8c1e-9a4d-4e2f-8b1c-7d6e5f4a3b2c"),
        ("primary_key", "3f2b8c1e-9a4d-4e2f-8b1c-7d6e5f4a3b2c"),
        (
            "cache_key",
            "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        ),
        ("s3_key", "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"),
        (
            "partition_key",
            "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        ),
        ("idempotency_key", "Xk9mP2qL7vR4tY8wZ3nB6cD1"),
        ("sort_key", "dGhpc0lzQUxvbmdCYXNlNjRWYWx1ZTEyMzQ1Njc4OTA="),
        ("region_key", "Asia/Tokyo"),
        ("partition_key", "asia-east1"),
        ("locale_key", "sk-SK"),
        ("order_key", _Order.ASC),
    ],
)
def test_an_output_is_dropped_by_its_name_and_never_for_the_look_of_its_value(
    name: str, value: str
) -> None:
    """A key a step ``gives`` is the author's own public name: ``object_key`` holding a UUID
    is an output, while ``api_key`` and ``db_password`` still stay out."""

    def put(x: int) -> dict[str, str]:
        return {name: value}

    result = (
        Workflow("keys")
        .step("put", put, takes=["x"], gives=[name])
        .run({"x": 1, "api_key": "sk-test-123456789", "db_password": "hunter2"})
    )

    assert result.status is Status.OK
    assert result.outputs[name] == value
    assert not {"api_key", "db_password"} & set(result.outputs)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("service_key", "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
        ("openai_key", "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
        # Split literals: a secret scanner must not read these as live keys.
        ("stripe_key", "sk_" + "live_51HxAbCdEfGhIjKlMnOpQrStUv"),
        ("github_key", "ghp" + "_AbCdEfGhIjKlMnOpQrStUvWxYz012345"),
        ("aws_key", "AKIA" + "IOSFODNN7EXAMPLE"),
        ("mailer_key", "-----BEGIN PRIVATE" + " KEY-----\nMIIEvQ"),
        ("vendor_key", "Bearer sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
        ("nested_key", {"v": ["sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"]}),
        ("pin_max_age", "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
    ],
)
def test_an_output_holding_a_published_credential_is_dropped(
    name: str, value: object
) -> None:
    """A ``<qualifier>_key`` name is no secret by itself, but a value with a vendor prefix
    or PEM armour under it is a credential and is not handed back."""

    def double(x: int) -> dict[str, int]:
        return {"twice": x * 2}

    result = (
        Workflow("keys")
        .step("double", double, takes=["x"], gives=["twice"])
        .run({"x": 1, name: value})
    )

    assert result.status is Status.OK
    assert name not in result.outputs
    assert result.outputs["twice"] == 2


def test_a_count_under_a_token_name_is_an_output() -> None:
    def put(x: int) -> dict[str, int]:
        return {"billed_tokens": 137}

    result = (
        Workflow("count")
        .step("put", put, takes=["x"], gives=["billed_tokens"])
        .run({"x": 1})
    )

    assert result.outputs["billed_tokens"] == 137


def test_a_flow_that_stands_still_on_a_gate_is_not_ok() -> None:
    """The run loop's dwell rule returns without ending the conversation: the run did not
    finish, so it is ``aborted/needs_user_input``, as for an executable and a solve."""
    flow = Workflow("gated").state(
        "gate",
        {
            "response_instructions": "",
            "transitions": [
                {
                    "target_state": END,
                    "description": "ready",
                    "priority": 100,
                    "conditions": [
                        {
                            "description": "ready",
                            "logic": {"==": [{"var": "ready"}, True]},
                        }
                    ],
                }
            ],
        },
    )
    stalled = flow.run({"ready": False})
    assert (stalled.status, stalled.reason) == (Status.ABORTED, Reason.NEEDS_USER_INPUT)
    assert not stalled.success
    assert stalled.outputs["ready"] is False
    assert flow.run({"ready": True}).status is Status.OK


# -- a refused step or parallel call adds nothing ----------------------------------------


def _fn() -> dict[str, Any]:
    return {"x": 1}


def _part(id: Any, fn: Any = _fn, takes: Any = (), gives: Any = ("x",)) -> Any:
    return (id, fn, takes, gives)


def test_a_refused_step_or_parallel_call_leaves_the_flow_unchanged(
    subtests: pytest.Subtests,
) -> None:
    bad = WorkflowDefinitionError
    cases: list[tuple[str, type[Exception], Any]] = [
        ("duplicate step id", bad, lambda f: f.step("a", _fn)),
        ("step on an earlier part id", bad, lambda f: f.step("z", _fn)),
        ("part on an earlier step id", bad, lambda f: f.parallel("q", [_part("a")])),
        ("repeated parallel", bad, lambda f: f.parallel("q", [_part("z")])),
        ("same parallel again", bad, lambda f: f.parallel("p", [_part("z")])),
        (
            "duplicate part ids",
            bad,
            lambda f: f.parallel("q", [_part("m"), _part("m")]),
        ),
        ("step on an assign id", bad, lambda f: f.step("set_it", _fn)),
        ("step end", bad, lambda f: f.step(END, _fn)),
        ("step failed", bad, lambda f: f.step(FAILED, _fn)),
        ("step a-b", bad, lambda f: f.step("a-b", _fn)),
        ("step 5", bad, lambda f: f.step(5, _fn)),
        ("after=5", TypeError, lambda f: f.step("n", _fn, after=5)),
        ("when=5", TypeError, lambda f: f.step("n", _fn, when=5)),
        ("gives=5", TypeError, lambda f: f.step("n", _fn, gives=5)),
        ("takes=5", TypeError, lambda f: f.step("n", _fn, takes=5)),
        ("parallel taken id", bad, lambda f: f.parallel("a", [_part("m")])),
        ("parallel bad id", bad, lambda f: f.parallel("p q", [_part("m")])),
        (
            "parallel after=5",
            TypeError,
            lambda f: f.parallel("q", [_part("m")], after=5),
        ),
        (
            "second part not callable",
            bad,
            lambda f: f.parallel("q", [_part("m"), _part("o", "no")]),
        ),
        (
            "second part wrong arity",
            ValueError,
            lambda f: f.parallel("q", [_part("m"), ("o", _fn)]),
        ),
        (
            "second part bad id",
            ValueError,
            lambda f: f.parallel("q", [_part("m"), _part("o o")]),
        ),
        (
            "second part takes=5",
            TypeError,
            lambda f: f.parallel("q", [_part("m"), _part("o", takes=5)]),
        ),
        (
            "second part gives=5",
            TypeError,
            lambda f: f.parallel("q", [_part("m"), _part("o", gives=5)]),
        ),
    ]
    for case, error, refused in cases:
        with subtests.test(case):
            flow = (
                Workflow("atomic")
                .step("a", _fn)
                .parallel("p", [_part("z")])
                .assign("set_it", {"k": 1})
            )
            _, tools = flow.build()
            steps, names = dict(flow._steps), tools.tool_names
            with pytest.raises(error):
                refused(flow)
            assert flow._steps == steps
            assert tools.tool_names == names


def test_a_parallel_refused_for_its_id_can_be_declared_again() -> None:
    flow = Workflow("again")
    with pytest.raises(WorkflowDefinitionError, match="identifier"):
        flow.parallel("p q", [_part("z")])

    assert flow.parallel("pq", [_part("z")]).run().outputs["x"] == 1


def test_the_function_of_a_refused_step_never_runs() -> None:
    ran: list[int] = []

    def rejected() -> dict[str, Any]:
        ran.append(1)
        return {"x": 1}

    flow = Workflow("r").step("first", _fn).assign("a", {"k": 1})
    with pytest.raises(WorkflowDefinitionError, match="already taken"):
        flow.step("a", rejected)
    result = flow.call("c", "step_a").run()

    assert ran == []
    assert result.status is Status.FAILED


def test_the_part_ids_accepted_before_are_still_accepted() -> None:
    flow = (
        Workflow("parts")
        .assign("seen", {"k": 1})
        .parallel(
            "own", [_part("own"), _part(END), _part("a-b"), _part("seen")], next=END
        )
    )
    assert sorted(flow.build()[1].tool_names) == sorted(
        f"step_{id}" for id in ("own", END, "a-b", "seen")
    )
