"""A configured ``Agent`` runs as a ``call`` target with the outcome of ``Agent.run``.

Each scripted row is run twice, on two scripted models of the same script: by ``agent.run``
and as the frame a ``call`` state pushes. The two must give one status, reason and answer and
send the same model requests.
"""

from __future__ import annotations

import asyncio
import itertools
import threading
from collections.abc import Callable
from functools import partial
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm import API, CompletionResponse, ModelToolCall
from fsm_llm.agents import Agent, SemanticMemoryStore
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import AgentError, FSMDefinition, FSMError
from fsm_llm.core.definitions.executable_instance import render_inputs
from fsm_llm.core.results import RunResult
from fsm_llm.engine.executables import ExecutableError, ExecutableRegistry
from fsm_llm.engine.kinds.targets import ResolvedTarget
from fsm_llm.engine.turn.transitions import TransitionsMixin
from fsm_llm.testing import hash_embed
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
            "purpose": name,
            "response_instructions": "",
        }

    return {
        "name": "host",
        "description": "Delegates one task",
        "initial_state": "ask",
        "version": "5.0",
        "states": {
            "ask": {
                "id": "ask",
                "description": "delegate",
                "purpose": "delegate",
                "response_instructions": "",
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


def _framed(
    build: Callable[[Any], Agent], case: runs.Case
) -> tuple[Any, list[Any], list[Any]]:
    model = _model(case)
    with runs._frozen_today():
        _, _, data = _host(build(model), model, case.task)
    return data, _requests(model), model.__dict__.get("edges", [])


def _assert_same(build: Callable[[Any], Agent], case: runs.Case) -> None:
    result, direct_requests, direct_edges = _direct(build, case)
    data, frame_requests, frame_edges = _framed(build, case)
    record = data["call_result"]
    assert isinstance(result, RunResult)
    assert record["status"] == result.status.value
    assert record["reason"] == (result.reason and result.reason.value)
    assert record.get("value") == result.answer
    if result.status is Status.OK:
        assert data["reply"] == result.answer
    assert direct_edges and frame_edges == direct_edges
    assert frame_requests == direct_requests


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


def _simple(
    pattern: str, script: dict[str, Any] | None = None, **kwargs: Any
) -> runs.Case:
    def build(model: Any) -> Agent:
        extra = dict(kwargs)
        if "tools" in extra:
            extra["tools"] = extra["tools"]()
        if extra.get("hitl"):
            extra["hitl"] = runs._hitl()
        return Agent(pattern, llm_interface=model, **extra)

    return runs.Case(build, script=script or {})


class _Verdict(BaseModel):
    answer: str = ""


def _variant_rows() -> dict[str, runs.Case]:
    never = {"terminate_at": None, "pass_at": None}
    flagged = partial(runs._tools, flagged=True)
    many = partial(runs._tools, many=True)
    out: dict[str, runs.Case] = {}
    for schema, force in itertools.product((False, True), repeat=2):
        out[f"native_fc-{int(schema)}{int(force)}"] = _native(schema, force)
    for approval, schema in itertools.product((False, True), repeat=2):
        kwargs: dict[str, Any] = {
            "tools": flagged if approval else many,
            "max_iterations": 4,
        }
        if approval:
            kwargs["hitl"] = True
        if schema:
            kwargs["output_schema"] = _Verdict
        out[f"reflexion-{int(approval)}{int(schema)}"] = _simple("reflexion", **kwargs)
    for cap in (False, True):
        out[f"maker_checker-cap{int(cap)}"] = _simple(
            "maker_checker",
            never,
            maker_instructions="make it",
            checker_instructions="check it",
            options={"cap": cap, "max_revisions": 2},
            max_iterations=4,
        )
    out["parallel_react-schema"] = _simple(
        "parallel_react", tools=many, output_schema=_Verdict, max_iterations=4
    )
    return out


@pytest.mark.parametrize("name", sorted(_variant_rows()))
def test_every_other_variant(name: str) -> None:
    case = _variant_rows()[name]
    _assert_same(case.build, case)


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


@pytest.mark.parametrize("name", sorted(_rows()))
def test_a_frame_runs_as_the_agent_does(name: str) -> None:
    case = _rows()[name]
    _assert_same(case.build, case)


# -- every combination of the variants of `react` ----------------------------------------

_REACT_SWITCHES = ("approval", "classification", "structured", "reflect")
_REACT_STEPS = ("none", "memory", "verify", "memory_verify")


def _react_build(
    approval: bool, classification: bool, structured: bool, reflect: bool, steps: str
) -> Callable[[Any], Agent]:
    class Report(BaseModel):
        answer: str = ""

    def build(model: Any) -> Agent:
        kwargs: dict[str, Any] = {"llm_interface": model, "max_iterations": 4}
        if approval:
            kwargs["hitl"] = runs._hitl()
        if classification:
            kwargs["classification"] = True
        if structured:
            kwargs["output_schema"] = Report
        if reflect:
            kwargs["reflect_every_n"] = 1
        if "verify" in steps:
            kwargs["verification_fn"] = runs._rejecting(2)
        pattern = "react"
        if "memory" in steps:
            pattern = "auto_memory"
            kwargs["memory"] = SemanticMemoryStore(embed_fn=hash_embed(8))
        return Agent(pattern, runs._tools(flagged=approval, many=True), **kwargs)

    return build


@pytest.mark.parametrize(
    "approval, classification, structured, reflect, steps",
    [
        (*flags, steps)
        for flags in itertools.product((False, True), repeat=len(_REACT_SWITCHES))
        for steps in _REACT_STEPS
    ],
)
def test_every_react_variant_combination(
    approval: bool, classification: bool, structured: bool, reflect: bool, steps: str
) -> None:
    build = _react_build(approval, classification, structured, reflect, steps)
    _assert_same(build, runs.Case(build))


# -- what a frame refuses, and what it does when it cannot finish -------------------------


def _react(model: Any, **kwargs: Any) -> Agent:
    return Agent("react", runs._tools(), llm_interface=model, **kwargs)


def _record(data: dict[str, Any]) -> tuple[str, str | None]:
    return data["call_result"]["status"], data["call_result"]["reason"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_history_size": 3},
        {"enable_prompt_cache": False, "seed": 7},
        {"auto_summarize_after": 2},
        {"handlers": [object()]},
    ],
)
def test_an_agent_a_frame_cannot_carry_is_refused_when_it_is_bound(
    kwargs: dict[str, Any],
) -> None:
    agent = Agent("react", runs._tools(), model="mock-model", **kwargs)
    with pytest.raises(AgentError, match="cannot run as a frame"):
        agent.as_executable(_TARGET)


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


def test_a_frame_whose_program_is_gone_is_never_run_on(tmp_path: Any) -> None:
    model = runs.ScriptedModel(terminate_at=None)
    registry = ExecutableRegistry()
    registry.register(_react(model).as_executable(_TARGET))
    api = API.from_definition(
        _parent(), llm_interface=model, targets=registry, event_log=tmp_path
    )
    conversation_id, _ = api.start_conversation({"task": "w"})
    api.advance(conversation_id)
    assert api.get_stack_depth(conversation_id) == 2
    api.detach(conversation_id)

    again = API.from_definition(
        _parent(), llm_interface=model, targets=registry, event_log=tmp_path
    )
    again.resume(conversation_id)
    before = len(model.log)
    again.run_until_terminal(conversation_id, max_steps=5)
    assert _record(again.get_data(conversation_id)) == ("failed", "run_lost")
    assert len(model.log) == before


def test_two_frames_of_one_agent_share_nothing() -> None:
    model = runs.ScriptedModel()
    agent = Agent(
        "orchestrator", worker_factory=runs._worker_that_raises, llm_interface=model
    )
    executable = agent.as_executable(_TARGET)
    registry = ExecutableRegistry()
    registry.register(executable)
    program = executable.frame_program
    first = program.build({"task": "a"}, llm_interface=model, approver=None)
    second = program.build({"task": "b"}, llm_interface=model, approver=None)
    assert first.tools is not second.tools
    assert first._attempt is not second._attempt
    assert first._attempt._scope is not second._attempt._scope
    assert agent._scope is None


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


@pytest.mark.parametrize("leave", ["end", "detach"])
def test_no_program_outlives_its_conversation(leave: str, tmp_path: Any) -> None:
    model = runs.ScriptedModel()
    api, conversation_id = _started(model, _react(model), event_log=tmp_path)
    assert len(api.fsm_manager._bindings.frames) == 1
    if leave == "end":
        api.end_conversation(conversation_id)
    else:
        api.detach(conversation_id)
    assert api.fsm_manager._bindings.frames == {}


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


def test_the_executable_of_an_agent_is_not_run_by_itself() -> None:
    executable = _react(runs.ScriptedModel()).as_executable(_TARGET)
    with pytest.raises(ExecutableError, match="run the agent itself"):
        executable.run({"task": "w"})


def test_an_async_host_gets_the_same_result() -> None:
    model = runs.ScriptedModel()
    registry = ExecutableRegistry()
    registry.register(_react(model).as_executable(_TARGET))
    api = API.from_definition(_parent(), llm_interface=model, targets=registry)

    async def drive() -> dict[str, Any]:
        conversation_id, _ = await api.astart_conversation({"task": "w"})
        await api.arun_until_terminal(conversation_id, max_steps=50)
        return api.get_data(conversation_id)

    assert _record(asyncio.run(drive())) == ("ok", None)


def test_a_preset_takes_its_template_inputs() -> None:
    inputs = {"code": "x = 1", "language": "python"}
    direct = runs.ScriptedModel()
    envelope = Agent("code-review", runs._tools(), llm_interface=direct).envelope
    with runs._frozen_today():
        expected = Agent("code-review", runs._tools(), llm_interface=direct).run(
            render_inputs(envelope.contract, inputs)["task"]
        )
    model = runs.ScriptedModel()
    registry = ExecutableRegistry()
    registry.register(
        Agent("code-review", runs._tools(), llm_interface=model).as_executable(_TARGET)
    )
    parent = _parent()
    parent["states"]["ask"]["call"]["inputs"] = ["code", "language"]
    api = API.from_definition(parent, llm_interface=model, targets=registry)
    with runs._frozen_today():
        conversation_id, _ = api.start_conversation(dict(inputs))
        api.run_until_terminal(conversation_id, max_steps=50, dwell_steps=None)
    assert api.get_data(conversation_id)["reply"] == expected.answer
    assert _requests(model) == _requests(direct)


class _Changing:
    """A registry that is reloaded between the turn and the push: the first answer is a
    plain document target, every later one the agent."""

    def __init__(self, registry: ExecutableRegistry, document: Any) -> None:
        self.registry = registry
        self.document: Any = document

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> Any:
        first, self.document = self.document, None
        return first or self.registry.resolve_target(target_id)


def test_a_target_that_changes_between_the_turn_and_the_push_is_not_pushed() -> None:
    model = runs.ScriptedModel()
    registry = ExecutableRegistry()
    registry.register(_react(model).as_executable(_TARGET))
    document = FSMDefinition(
        name="other",
        description="A document target",
        initial_state="end",
        states={"end": {"id": "end", "description": "end", "purpose": "end"}},
    )
    api = API.from_definition(
        _parent(),
        llm_interface=model,
        targets=_Changing(registry, ResolvedTarget(document, None, None)),
    )
    conversation_id, _ = api.start_conversation({"task": "w"})
    api.run_until_terminal(conversation_id, max_steps=5)
    assert _record(api.get_data(conversation_id)) == ("failed", "push_failed")
    assert model.log == []


def test_a_host_override_of_apush_fsm_with_the_public_signature_runs_a_frame() -> None:
    """``apush_fsm`` is public and a host subclass overrides it with its public parameters.
    The push of a program frame has a private body, so the engine hands the override no
    keyword it does not know and no push the host did not make."""
    pushed: list[str] = []

    class Host(API):
        async def apush_fsm(
            self,
            conversation_id: str,
            new_fsm_definition: Any,
            context_to_pass: dict[str, Any] | None = None,
            return_context: dict[str, Any] | None = None,
            shared_context_keys: list[str] | None = None,
            preserve_history: bool = False,
            inherit_context: bool = True,
            *,
            max_steps: int | None = None,
            max_seconds: float | None = None,
        ) -> str:
            pushed.append(conversation_id)
            return await super().apush_fsm(
                conversation_id,
                new_fsm_definition,
                context_to_pass,
                return_context,
                shared_context_keys,
                preserve_history,
                inherit_context,
                max_steps=max_steps,
                max_seconds=max_seconds,
            )

    model = runs.ScriptedModel()
    registry = ExecutableRegistry()
    registry.register(_react(model).as_executable(_TARGET))
    api = Host.from_definition(_parent(), llm_interface=model, targets=registry)
    conversation_id, _ = api.start_conversation({"task": "w"})
    api.run_until_terminal(conversation_id, max_steps=50)
    assert _record(api.get_data(conversation_id)) == ("ok", None)
    assert pushed == []
