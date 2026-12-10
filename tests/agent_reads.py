"""What a test reads of an ``Agent`` run beyond the fields of ``RunResult`` (plan f2de25c6 step 6, D-040).

Interface contract (every function is test support, none is part of the package):

- ``settings_of(**settings) -> Any``: ``Agent("react", ..., **settings).config``, the resolved settings (a ``HookContext``
  takes them); a row reads fields only.
- ``trace_of(*tool_names, total_iterations=1)`` and ``run_outcome(final_context, trace, extra_answer_keys, ...)``: the
  trace shape and the one outcome rule, asked of an ``Agent`` (the rule is a method of the agent, not of a base class).
- ``tool_calls(result) -> list[ToolCall]``: the tool calls of a run, rebuilt from ``result.detail["trace"]``
  (the dumped trace of ``Agent``); ``[]`` when the result carries no trace (a value stop, a foreign result).
  A graph run records the key NAMES of a tool input only (D-001 of plan b6b24aef), so ``parameters`` of a
  ``react`` call is the dumped mapping the engine kept.
- ``fsm_for_run(agent, task, initial_context=None) -> dict``: the FSM an ``Agent`` instantiates for one run of
  *task*, with no model call (the run is stopped where the definition is built). A fresh deep copy.
- ``watch(agent, *, on_step=None, on_definition=None)``: arm *agent* so that each LATER run calls
  ``on_definition(fsm_dict)`` where the run builds its definition and ``on_step(api, conversation_id, step)``
  before each step (after the run's own upkeep) and ``on_api(api)`` once the run's API is set up. The hooks stay armed until the agent is dropped.
- ``spied(on_step=None, on_definition=None, on_api=None)``: the context manager ``watch`` is built on, for a row
  that drives the run itself; ``on_api(api)`` is called with the run's ``API`` once its lifecycle handlers are
  registered and before the first step.

Failure mode: ``fsm_for_run`` raises whatever ``Agent`` raises before the definition is built (a refusal of
the keywords, a missing tool); it never reaches a model.
"""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Callable, Iterator
from typing import Any
from unittest import mock

from fsm_llm.agents.agent import Agent
from fsm_llm.core.results import RunResult
from fsm_llm.tools import ToolCall

StepHook = Callable[[Any, str, int], None]
DefinitionHook = Callable[[dict[str, Any]], None]
ApiHook = Callable[[Any], None]


def settings_of(**settings: Any) -> Any:
    """The resolved settings an ``Agent`` holds (``agent.config``) for the keywords given, with a model set:
    what a ``HookContext(config=)`` of a row reads. The type is the agent's own; a row reads fields only."""
    from fsm_llm.tools import ToolRegistry

    tools = ToolRegistry()
    tools.register_function(lambda params: "ok", name="t", description="a tool")
    settings.setdefault("model", "mock/model")
    return Agent("react", tools, **settings).config


def trace_of(*tool_names: str, total_iterations: int = 1) -> Any:
    """A trace in the shape the outcome rule reads: ``tool_calls`` (one ``ToolCall`` per name) and
    ``total_iterations``."""
    from types import SimpleNamespace

    return SimpleNamespace(
        tool_calls=[ToolCall(tool_name=n, parameters={}) for n in tool_names],
        total_iterations=total_iterations,
    )


def run_outcome(
    final_context: dict[str, Any],
    trace: Any,
    extra_answer_keys: list[str] | None,
    execution_evidence_keys: list[str] | None = None,
    *,
    judged: bool = False,
    answer_cut_off: bool = False,
    answered: bool = True,
    pattern: str = "react",
) -> tuple[bool, Any]:
    """``(success, stop_reason)``: the one outcome rule of the agents on a finished run, asked of an ``Agent`` of
    *pattern* (``adapt`` has its own rule). *trace* is ``trace_of(...)``."""
    from fsm_llm.tools import ToolRegistry

    tools = ToolRegistry()
    tools.register_function(lambda params: "ok", name="t", description="a tool")
    agent = Agent(pattern, tools, model="mock/model")
    return agent._run_outcome_of(  # type: ignore[no-any-return]
        final_context,
        trace,
        extra_answer_keys,
        execution_evidence_keys,
        judged=judged,
        answer_cut_off=answer_cut_off,
        answered=answered,
    )


def tool_calls(result: RunResult) -> list[ToolCall]:
    """The tool calls of *result* (see the module docstring)."""
    trace = result.detail.get("trace") or {}
    return [ToolCall.model_validate(call) for call in trace.get("tool_calls", [])]


@contextlib.contextmanager
def spied(
    on_step: StepHook | None = None,
    on_definition: DefinitionHook | None = None,
    on_api: ApiHook | None = None,
) -> Iterator[None]:
    """Run ``Agent`` with the hooks of a row in place: ``on_definition`` is called with the definition as a
    dict where the run builds its ``API``, ``on_step`` before each step (see ``watch``)."""
    from fsm_llm.engine.executables.adapters import FsmInstance

    class Spy(FsmInstance):
        async def arun(self, inputs: Any, *, setup: Any = None, **kw: Any) -> Any:
            if on_definition is not None:
                on_definition(
                    self.definition.model_dump(mode="json", exclude_none=True)
                )

            def wrapped(api: Any) -> Any:
                hook = setup(api) if setup is not None else None
                if on_api is not None:
                    on_api(api)

                def before(conversation_id: str, step: int) -> None:
                    if hook is not None:
                        hook(conversation_id, step)
                    if on_step is not None:
                        on_step(api, conversation_id, step)

                return before

            return await super().arun(inputs, setup=wrapped, **kw)

    with mock.patch("fsm_llm.agents.agent.FsmInstance", Spy):
        yield


def watch(
    agent: Agent,
    *,
    on_step: StepHook | None = None,
    on_definition: DefinitionHook | None = None,
    on_api: ApiHook | None = None,
) -> None:
    """Arm *agent* with the hooks (see the module docstring)."""
    real = agent.arun

    async def arun(task: str, initial_context: Any = None) -> RunResult:
        with spied(on_step, on_definition, on_api):
            return await real(task, initial_context)

    agent.arun = arun  # type: ignore[method-assign]


def fsm_for_run(
    agent: Agent, task: str, initial_context: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The FSM *agent* instantiates for one run of *task*, with no model call (see the module docstring)."""
    from fsm_llm.agents import agent as agent_module

    class _Stop(Exception):
        pass

    built: dict[str, Any] = {}
    real = agent_module.graph_definition

    def capture(*args: Any, **kwargs: Any) -> dict[str, Any]:
        built["fsm"] = real(*args, **kwargs)
        raise _Stop

    with mock.patch.object(agent_module, "graph_definition", capture):
        try:
            agent.run(task, initial_context)
        except _Stop:
            pass
    return copy.deepcopy(built["fsm"])
