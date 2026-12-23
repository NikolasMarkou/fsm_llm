"""The workflow builder writes an FSM and its tools; ``API`` runs them."""

from __future__ import annotations

from enum import Enum
from typing import Any

import pytest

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


def test_a_flow_that_asks_a_model_with_none_configured_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(ModelNotConfiguredError):
        Workflow("k").state(
            "talk", {"conversation": {"response_instructions": "Say hi"}}
        ).api()


def test_a_spent_budget_is_a_result_not_a_raise() -> None:
    flow = (
        Workflow("h")
        .step("inc", lambda i: {"i": i + 1}, takes=["i"], gives=["i"])
        .branch("again", [({"==": [1, 1]}, "inc")], END)
    )
    result = flow.run({"i": 0}, max_steps=20)

    assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)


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


def test_a_failed_greeting_of_a_frame_is_a_result_not_a_raise() -> None:
    from fsm_llm.workflows.builder import _NoModel

    registry = ExecutableRegistry()
    registry.load_sources()
    flow = Workflow("g").call("c", "debate", takes={"task": "x"}, gives={"v": "answer"})
    result = flow.run(targets=registry, llm_interface=_NoModel())

    assert (result.status, result.reason) == (Status.FAILED, Reason.PROVIDER_ERROR)


def test_the_outputs_hold_no_secret_looking_entry() -> None:
    """``outputs`` leaves a run under the one rule of ``runtime.filtering.visible_entries``:
    it dropped internal keys only and handed a seeded ``api_key`` back to the caller."""
    seed = {"x": 1, "api_key": "sk-test-123456789", "db_password": "hunter2"}
    result = (
        Workflow("keys").assign("note", {"seen": {"var": "x"}}).run({**seed, "_in": 1})
    )

    assert result.status is Status.OK
    assert result.outputs == {"x": 1, "seen": 1}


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
