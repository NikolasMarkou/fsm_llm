"""A configured ``Agent`` runs as a ``call`` target with the outcome of ``Agent.run``.

Each scripted row is run twice, on two scripted models of the same script: by ``agent.run``
and as the frame a ``call`` state pushes. The two must give one status, reason and answer and
send the same model requests.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm import API, CompletionResponse, ModelToolCall
from fsm_llm.agents import Agent
from fsm_llm.core.definitions import AgentError, FSMError
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.turn.transitions import TransitionsMixin
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs

_TARGET = "sub_agent"


def _parent(target: str = _TARGET) -> dict[str, Any]:
    """A host of one call: it says nothing and asks the model nothing."""

    def edge(to: str, priority: int, logic: dict[str, Any]) -> dict[str, Any]:
        return {
            "target_state": to,
            "description": to,
            "priority": priority,
            "conditions": [{"description": to, "logic": logic}],
        }

    def leaf(name: str) -> dict[str, Any]:
        return {
            "id": name,
            "description": name,
        }

    return {
        "name": "host",
        "description": "Delegates one task",
        "initial_state": "ask",
        "version": "6.0",
        "states": {
            "ask": {
                "id": "ask",
                "description": "delegate",
                "call": {
                    "target": target,
                    "inputs": ["task"],
                    "returns": {"reply": "answer"},
                    "on_failure": "failed",
                },
                "transitions": [
                    edge("done", 100, {"==": [{"var": "call_result.status"}, "ok"]}),
                    edge(
                        "failed",
                        200,
                        {"in": [{"var": "call_result.status"}, ["failed", "aborted"]]},
                    ),
                ],
            },
            "done": leaf("done"),
            "failed": leaf("failed"),
        },
    }


def _host(
    agent: Agent, model: Any, task: str, **api_kwargs: Any
) -> tuple[API, str, dict[str, Any]]:
    """Run the host FSM to its end over *agent*: the API, the conversation and its context."""
    registry = ExecutableRegistry()
    registry.register(agent.as_executable(_TARGET))
    api = API.from_definition(
        _parent(), llm_interface=model, targets=registry, **api_kwargs
    )
    conversation_id, _ = api.start_conversation({"task": task})
    api.run_until_terminal(conversation_id, max_steps=500, dwell_steps=None)
    return api, conversation_id, api.get_data(conversation_id)


def _requests(model: Any) -> list[dict[str, str]]:
    return [runs._request_row(call, request) for call, request in model.log]


@pytest.fixture(autouse=True)
def _edges(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every state edge a run takes, kept on its model (``model.edges``)."""
    taken = TransitionsMixin._execute_state_transition

    def spy(self: Any, instance: Any, target: str, conversation_id: str) -> None:
        source = instance.current_state
        taken(self, instance, target, conversation_id)
        if source != "ask":  # the host's one call state
            self.llm_interface.__dict__.setdefault("edges", []).append((source, target))

    monkeypatch.setattr(TransitionsMixin, "_execute_state_transition", spy)


def _direct(
    build: Callable[[Any], Agent], case: runs.Case
) -> tuple[Any, list[Any], list[Any]]:
    model = _model(case)
    with runs._frozen_today():
        try:
            result: Any = build(model).run(case.task)
        except AgentError as error:
            result = error
    return result, _requests(model), model.__dict__.get("edges", [])


class _Native(runs.ScriptedModel):
    """One tool turn, then the answer, over the completion call of the native loop."""

    def complete(self, request: Any) -> CompletionResponse:
        self._note("complete", request)
        if [call for call, _ in self.log].count("complete") > 1:
            return CompletionResponse(kind="final", text="The native answer")
        call = ModelToolCall(id="c1", name="search", arguments={"x": "1"})
        return CompletionResponse(kind="calls", calls=[call])


def _model(case: runs.Case) -> Any:
    return _Native() if case.native else runs.make_model(case)


def _native(schema: bool, force: bool) -> runs.Case:
    class Report(BaseModel):
        city: str = ""

    def build(model: Any) -> Agent:
        kwargs: dict[str, Any] = {"llm_interface": model, "max_iterations": 3}
        if schema:
            kwargs["output_schema"] = Report
        if force:
            kwargs["force_final_tool"] = "calc"
        return Agent("native_fc", runs._tools(many=True), **kwargs)

    return runs.Case(build, native=True)


def _graph_case(name: str) -> runs.Case:
    document, tools, approver, iterations = runs.GRAPH_ROWS[name]
    script = runs.graph_script(name)
    return runs.Case(
        runs._react(
            runs.graph_doc(document),
            tools=tools,
            approver=approver,
            max_iterations=iterations,
            variants=runs.graph_variants(document),
        ),
        task=script.task,
        tool=script.tool,
        script=script.script,
    )


def _rows() -> dict[str, runs.Case]:
    base = runs._base_cases()
    del base["native_fc"]  # its model is scripted at litellm: tested below
    return {
        **base,
        **runs.agent_cases(),
        **runs.preset_agent_cases(),
        **{name: _graph_case(name) for name in runs.GRAPH_ROWS},
    }


def _parity_rows() -> dict[str, runs.Case]:
    native = {
        f"native_fc-{int(s)}{int(f)}": _native(s, f) for s in (0, 1) for f in (0, 1)
    }
    return {**_rows(), **native}


@pytest.mark.parametrize("name", sorted(_parity_rows()))
def test_an_agent_runs_the_same_in_a_frame_as_by_run(name: str) -> None:
    case = _parity_rows()[name]
    result, requests, edges = _direct(case.build, case)
    model = _model(case)
    with runs._frozen_today():
        _, _, data = _host(case.build(model), model, case.task)
    record = data["call_result"]
    assert record["status"] == result.status.value
    assert record["reason"] == (result.reason and result.reason.value)
    assert record.get("value") == result.answer
    assert edges and model.__dict__.get("edges", []) == edges
    assert _requests(model) == requests


# -- what a frame refuses, and what it does when it cannot finish -------------------------


def _react(model: Any, **kwargs: Any) -> Agent:
    return Agent("react", runs._tools(), llm_interface=model, **kwargs)


def _record(data: dict[str, Any]) -> tuple[str, str | None]:
    return data["call_result"]["status"], data["call_result"]["reason"]


def test_model_settings_without_an_interface_are_refused() -> None:
    with pytest.raises(AgentError, match="without llm_interface"):
        Agent("react", runs._tools(), model="mock-model").as_executable(_TARGET)


def test_a_bare_pattern_that_needs_tools_is_refused_at_resolution() -> None:
    registry = ExecutableRegistry()
    registry.load_sources()
    model = runs.ScriptedModel()
    api = API.from_definition(_parent("react"), llm_interface=model, targets=registry)
    conversation_id, _ = api.start_conversation({"task": "w"})
    api.run_until_terminal(conversation_id, max_steps=5)
    assert _record(api.get_data(conversation_id)) == ("failed", "push_failed")
    assert model.log == []


def test_an_agent_on_another_interface_is_refused_before_the_child_runs() -> None:
    model = runs.ScriptedModel()
    other = runs.ScriptedModel()
    registry = ExecutableRegistry()
    registry.register(_react(other).as_executable(_TARGET))
    api = API.from_definition(_parent(), llm_interface=model, targets=registry)
    conversation_id, _ = api.start_conversation({"task": "w"})
    api.run_until_terminal(conversation_id, max_steps=5)
    assert _record(api.get_data(conversation_id)) == ("failed", "push_failed")
    assert model.log == other.log == []


def test_an_approver_of_the_host_the_agent_lacks_is_refused() -> None:
    model = runs.ScriptedModel()
    _, _, data = _host(_react(model), model, "w", approver=runs._hitl())
    assert _record(data) == ("failed", "approval_required")
    assert model.log == []


def test_an_agent_with_no_tool_is_pushed_under_an_approver_of_the_host() -> None:
    registry = ExecutableRegistry()
    registry.load_sources()
    model = runs.ScriptedModel()
    api = API.from_definition(
        _parent("self_consistency"),
        llm_interface=model,
        targets=registry,
        approver=runs._hitl(),
    )
    conversation_id, _ = api.start_conversation({"task": "w"})
    api.run_until_terminal(conversation_id, max_steps=50)
    assert _record(api.get_data(conversation_id)) == ("ok", None)


def test_the_same_approver_on_both_is_taken() -> None:
    model = runs.ScriptedModel()
    approver = runs._hitl()
    agent = Agent(
        "react", runs._tools(flagged=True), llm_interface=model, hitl=approver
    )
    _, _, data = _host(agent, model, "w", approver=approver)
    assert _record(data) == ("ok", None)


def test_a_denied_tool_never_runs_in_a_frame() -> None:
    ran: list[dict[str, Any]] = []
    tools = ToolRegistry()
    tools.register_function(
        lambda **kw: ran.append(kw) or "done",
        name="search",
        description="Search",
        requires_approval=True,
    )
    model = runs.ScriptedModel()
    agent = Agent("react", tools, llm_interface=model, hitl=runs._denying())
    _host(agent, model, "w")
    assert ran == []


def test_a_spent_step_limit_of_the_call_ends_the_frame_aborted() -> None:
    model = runs.ScriptedModel(terminate_at=None)
    registry = ExecutableRegistry()
    registry.register(_react(model).as_executable(_TARGET))
    parent = _parent()
    parent["states"]["ask"]["call"]["max_steps"] = 2
    api = API.from_definition(parent, llm_interface=model, targets=registry)
    conversation_id, _ = api.start_conversation({"task": "w"})
    api.run_until_terminal(conversation_id, max_steps=50, dwell_steps=None)
    assert _record(api.get_data(conversation_id)) == ("aborted", "budget_spent")


class _Elsewhere:
    """A resolver of a restarted host that serves the target no more: it answers ids it does
    not know with nothing."""

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> None:
        return None


def test_a_lost_frame_is_not_run_on_even_when_its_target_is_gone(tmp_path: Any) -> None:
    model = runs.ScriptedModel(terminate_at=None)
    registry = ExecutableRegistry()
    registry.register(_react(model).as_executable(_TARGET))
    api = API.from_definition(
        _parent(), llm_interface=model, targets=registry, event_log=tmp_path
    )
    conversation_id, _ = api.start_conversation({"task": "w"})
    api.advance(conversation_id)
    api.detach(conversation_id)

    ran: list[Any] = []
    tools = ToolRegistry()
    tools.register_function(
        lambda **kw: ran.append(kw) or "host", name="search", description="Host search"
    )
    again = API.from_definition(
        _parent(),
        llm_interface=model,
        targets=_Elsewhere(),
        tools=tools,
        event_log=tmp_path,
    )
    again.resume(conversation_id)
    before = len(model.log)
    again.run_until_terminal(conversation_id, max_steps=5)
    assert _record(again.get_data(conversation_id)) == ("failed", "run_lost")
    assert len(model.log) == before and ran == []


def _started(model: Any, agent: Agent, **api_kwargs: Any) -> tuple[API, str]:
    registry = ExecutableRegistry()
    registry.register(agent.as_executable(_TARGET))
    api = API.from_definition(
        _parent(), llm_interface=model, targets=registry, **api_kwargs
    )
    conversation_id, _ = api.start_conversation({"task": "w"})
    api.advance(conversation_id)
    assert api.get_stack_depth(conversation_id) == 2
    return api, conversation_id


def test_a_frame_another_thread_holds_refuses_the_turn_and_goes_on() -> None:
    model = runs.ScriptedModel()
    api, conversation_id = _started(model, _react(model))
    child = api.get_sub_conversation_id(conversation_id)
    gate = api.fsm_manager._conversation_locks[child]
    held, let_go = threading.Event(), threading.Event()

    def read() -> None:
        with gate:
            held.set()
            let_go.wait(5)

    reader = threading.Thread(target=read)
    reader.start()
    try:
        assert held.wait(5)
        with pytest.raises(FSMError, match="already being processed"):
            api.advance(conversation_id)
    finally:
        let_go.set()
        reader.join()
    api.run_until_terminal(conversation_id, max_steps=50, dwell_steps=None)
    assert _record(api.get_data(conversation_id)) == ("ok", None)


def test_a_call_that_passes_more_than_the_declared_inputs_is_refused() -> None:
    model = runs.ScriptedModel()
    registry = ExecutableRegistry()
    registry.register(_react(model).as_executable(_TARGET))
    parent = _parent()
    parent["states"]["ask"]["call"]["inputs"] = ["task", "initial_context"]
    api = API.from_definition(parent, llm_interface=model, targets=registry)
    conversation_id, _ = api.start_conversation(
        {"task": "w", "initial_context": {"hint": "h"}}
    )
    api.run_until_terminal(conversation_id, max_steps=5)
    assert _record(api.get_data(conversation_id)) == ("failed", "push_failed")
    assert model.log == []
