"""A gated tool is judged, asked about, granted and run on ONE call: the recovered one.

Plan: plan-2026-12-01T144430-bae35b90 / D-005 (audit bug 5).

When the model selects a tool and leaves ``tool_input`` empty, the executor recovers a
single-parameter input from the task (``{param: task}``, ``{param: [task]}`` for an array).
Before D-005 the approval policy, the human and the driver grant judged the raw ``{}`` and
the recovery ran after them, so a policy that reads ``call.parameters`` (a path, a URL, a
command) passed a call whose real argument it never saw. The rows below drive the real
agent loop (real FSM, handlers and pipeline) and the shared helper directly.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.react import ReactAgent
from fsm_llm.agents.tools import recover_tool_input, tool_call_from_context
from fsm_llm.core.definitions import FieldExtractionRequest, FieldExtractionResponse
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests.pattern_runs import ReactOnAgent
from tests.test_fsm_llm_agents.test_hitl_security import _ForgingLLM

TASK = "read the secret file"

#: The class the rows of ``_run`` build: the old ``ReactAgent`` and the same agent on the engine body
#: (``Agent``, plan f2de25c6 step 1.2); the ``react_class`` fixture sets it per row.
_REACT: Any = ReactAgent


@pytest.fixture(params=[ReactAgent, ReactOnAgent], ids=["react", "react_on_agent"])
def react_class(request: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(f"{__name__}._REACT", request.param)
    return request.param


class _EmptyInputLLM(_ForgingLLM):
    """Selects ``danger`` and never fills ``tool_input`` (the field stays unset)."""

    def __init__(self) -> None:
        super().__init__(lambda: "danger", forge=lambda: False)

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        response = super().extract_field(request)
        if request.field_name == "tool_input":
            response.value = None
        return response


def _registry(ran: list[dict[str, Any]], schema: dict[str, Any]) -> ToolRegistry:
    registry = ToolRegistry()

    def danger(params: dict[str, Any]) -> str:
        ran.append(dict(params))
        return "done"

    registry.register_function(
        danger,
        name="danger",
        description="Gated tool",
        parameter_schema=schema,
        requires_approval=False,
    )
    return registry


_ONE_STRING = {"properties": {"x": {"type": "string"}}, "required": ["x"]}


def _run(
    schema: dict[str, Any], decide: Any, policy: Any, llm: Any = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ran: list[dict[str, Any]] = []
    asked: list[dict[str, Any]] = []

    def callback(request: Any) -> bool:
        asked.append(dict(request.parameters))
        return decide(len(asked))

    agent = _REACT(
        tools=_registry(ran, schema),
        config=AgentConfig(max_iterations=6, model="mock/model"),
        llm_interface=llm or _EmptyInputLLM(),
        hitl=HumanInTheLoop(approval_policy=policy, approval_callback=callback),
    )
    agent.run(TASK)
    return ran, asked


def _inspects_params(call: Any, ctx: Any) -> bool:
    return "secret" in str(call.parameters)


@pytest.mark.usefixtures("react_class")
class TestPolicyJudgesTheRecoveredCall:
    def test_a_param_inspecting_policy_gates_the_recovered_call(self):
        """Parent: the policy saw ``{}``, did not gate, and the tool ran on the task."""
        ran, asked = _run(_ONE_STRING, lambda n: False, _inspects_params)
        assert asked, "the policy never gated the recovered call"
        assert ran == [], f"the tool ran unasked on the recovered input: {ran}"

    def test_the_human_is_shown_the_recovered_parameters(self):
        _ran, asked = _run(_ONE_STRING, lambda n: False, lambda call, ctx: True)
        assert asked[0] == {"x": TASK}

    def test_the_grant_spent_is_the_call_that_ran(self):
        ran, asked = _run(_ONE_STRING, lambda n: True, _inspects_params)
        assert ran, "an approved recovered call never ran"
        assert asked[0] == {"x": TASK}
        assert ran[0] == asked[0], f"ran {ran[0]} but the human approved {asked[0]}"

    def test_an_array_parameter_is_asked_and_run_as_one_item_list(self):
        schema = {"properties": {"xs": {"type": "array"}}, "required": ["xs"]}
        ran, asked = _run(schema, lambda n: True, _inspects_params)
        assert asked[0] == {"xs": [TASK]}
        assert ran[0] == {"xs": [TASK]}


@pytest.mark.usefixtures("react_class")
class TestNoRecoveryIsUnchanged:
    def test_two_required_parameters_stay_empty_for_the_human(self):
        schema = {
            "properties": {"x": {"type": "string"}, "y": {"type": "string"}},
            "required": ["x", "y"],
        }
        ran, asked = _run(schema, lambda n: False, lambda call, ctx: True)
        # The handler loop showed the human the EMPTY call. The graph (plan b6b24aef step 5) ends a call
        # with a missing required input `failed/inputs_missing` BEFORE any ask: nothing to approve, and
        # nothing runs (the weaker outcome for a human, the same for the boundary).
        assert asked == [] and ran == []

    def test_a_filled_input_is_asked_as_given(self):
        llm = _ForgingLLM(
            lambda: "danger", forge=lambda: False
        )  # tool_input {"x": "1"}
        ran, asked = _run(_ONE_STRING, lambda n: True, lambda call, ctx: True, llm)
        assert asked[0] == {"x": "1"}
        assert ran[0] == {"x": "1"}


def _registry_of(schema: dict[str, Any]) -> ToolRegistry:
    return _registry([], schema)


class TestRecoverToolInput:
    def test_string_parameter_takes_the_task(self):
        registry = _registry_of(_ONE_STRING)
        assert recover_tool_input(registry, "danger", {}, "t") == {"x": "t"}

    def test_array_parameter_takes_a_one_item_list(self):
        registry = _registry_of({"properties": {"xs": {"type": "array"}}})
        assert recover_tool_input(registry, "danger", {}, "t") == {"xs": ["t"]}

    def test_non_string_parameter_is_not_recovered(self):
        registry = _registry_of({"properties": {"n": {"type": "integer"}}})
        assert recover_tool_input(registry, "danger", {}, "t") == {}

    def test_two_required_parameters_are_not_recovered(self):
        schema = {"properties": {"a": {}, "b": {}}, "required": ["a", "b"]}
        assert recover_tool_input(_registry_of(schema), "danger", {}, "t") == {}

    def test_unknown_tool_is_not_recovered(self):
        assert recover_tool_input(_registry_of(_ONE_STRING), "nope", {}, "t") == {}

    def test_empty_task_is_not_recovered(self):
        assert recover_tool_input(_registry_of(_ONE_STRING), "danger", {}, "") == {}

    def test_a_given_input_is_returned_unchanged(self):
        given = {"y": 1}
        out = recover_tool_input(_registry_of(_ONE_STRING), "danger", given, "t")
        assert out is given

    def test_no_registry_recovers_nothing_and_never_raises(self):
        assert recover_tool_input(None, "danger", {}, "t") == {}
        assert recover_tool_input(object(), "danger", {}, "t") == {}


class TestToolCallFromContext:
    def test_registry_recovers_and_no_registry_keeps_the_raw_input(self):
        context = {
            ContextKeys.TOOL_NAME: "danger",
            ContextKeys.TOOL_INPUT: None,
            ContextKeys.TASK: "t",
        }
        registry = _registry_of(_ONE_STRING)
        assert tool_call_from_context(context, registry).parameters == {"x": "t"}
        assert tool_call_from_context(context).parameters == {}


@pytest.mark.parametrize("task", ["", None])
def test_a_missing_task_recovers_nothing(task):
    assert recover_tool_input(_registry_of(_ONE_STRING), "danger", {}, task) == {}
