"""What a test reads of an ``Agent`` run beyond the fields of ``RunResult``.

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
