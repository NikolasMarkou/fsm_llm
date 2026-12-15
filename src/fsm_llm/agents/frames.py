"""A configured ``Agent`` as a ``call`` target: its pattern runs as a frame of the caller's stack.

Host code registers ``agent.as_executable(id)`` in the registry it gives ``API(targets=)``. A
``call`` state naming the id pushes the pattern's FSM as a child frame with the agent's own
private steps, host callables, approver, upkeep and verdict, so the call's status, reason and
answer are those of ``agent.run(task)``. One builder serves both (``Agent._prepare_run``).

Interface contract:

- ``AgentExecutable(agent, id)`` (built by ``Agent.as_executable``): an executable of the label
  ``pattern`` whose ``frame_program`` is what a ``call`` pushes; its ``run`` is refused
  (``ExecutableError``), the agent itself is run with ``agent.run``. A call passes the
  pattern's declared inputs and nothing else (no ``initial_context``). ``AgentError`` at construction for an agent a frame cannot carry
  (``refuse_unframeable``). It names objects of this process: it is never saved, and a
  restart, resume or fork with its frame open ends the call ``failed/run_lost``.
- A frame speaks on the root ``API``'s interface, so an agent built with another interface,
  and a root ``API`` with an approver that is not the agent's own, are refused at the push.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

from fsm_llm.agents.agent_context import TRANSIENT_KEYS
from fsm_llm.agents.run_guards import RUN_DEADLINE, RUN_SEED, RUN_TASK
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import AgentError, FSMDefinition
from fsm_llm.core.definitions.executable import Capability, Contract
from fsm_llm.core.definitions.executable_instance import identity_of, render_inputs
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables.adapters import definition_digest
from fsm_llm.engine.executables.code_backed import CodeBackedExecutable
from fsm_llm.engine.executables.protocol import ExecutableError
from fsm_llm.engine.kinds.frames import (
    ANSWER_OUTPUT,
    FrameEnd,
    FrameRefusedError,
    FrameResult,
    FrameView,
)

if TYPE_CHECKING:
    from fsm_llm.agents.agent import Agent, PreparedRun

__all__ = ["AgentExecutable"]

_TASK = "task"
#: The settings of an agent that live on its run's ``API``: a frame runs on the caller's.
_API_SETTINGS = (
    "auto_summarize_after",
    "enable_prompt_cache",
    "max_history_size",
    "transition_config",
)
#: The keywords of an agent's run ``API`` a frame can honour.
_FRAME_API_KWARGS = frozenset({"llm_interface", "handler_timeout"})


def refuse_unframeable(agent: Agent) -> None:
    """``AgentError`` naming every setting of *agent* that only a run of its own can honour."""
    unframeable = sorted(set(agent._api_kwargs) - _FRAME_API_KWARGS)
    unframeable += [name for name in _API_SETTINGS if getattr(agent.config, name)]
    if agent._context is not None:
        unframeable.append("context")
    if agent._event_log is not None:
        unframeable.append("event_log")
    if agent._interface is None and agent._own_model_settings:
        unframeable.append("model, temperature or max_tokens without llm_interface")
    if agent._agent_type is not None:
        unframeable.append(f"pattern {agent._agent_type!r}")
    if unframeable:
        raise AgentError(
            f"Agent({agent.envelope.id!r}) cannot run as a frame of another run, which "
            f"has one interface, log, history and handler set: {unframeable}"
        )


def frame_program(agent: Agent) -> _AgentProgram:
    """The ``FrameProgram`` of *agent* (``agent.as_executable`` and the built-in patterns that
    need nothing)."""
    return _AgentProgram(agent)


class AgentExecutable(CodeBackedExecutable):
    """One configured agent, served under *id*. See the module docstring."""

    def __init__(self, agent: Agent, id: str) -> None:
        refuse_unframeable(agent)
        envelope = agent.envelope
        document = identity_of(envelope).template_identity
        super().__init__(
            id=id,
            kind="pattern",
            impl=f"{type(self).__module__}.{type(self).__qualname__}:{document}",
            contract=Contract(
                inputs=list(envelope.contract.inputs or [_TASK]),
                input_templates=dict(envelope.contract.input_templates),
                outputs=[ANSWER_OUTPUT],
            ),
            capabilities=tuple(
                c for c in envelope.capabilities if c is Capability.HITL
            ),
        )
        self.frame_program = frame_program(agent)

    async def execute(
        self,
        inputs: Mapping[str, Any],
        objects: Mapping[str, Any],
        context: RunContext,
        identity: Identity,
    ) -> RunResult:
        """Refused: the agent's limits are the ones it was built with, so a run under a
        caller's context would ignore that context."""
        raise ExecutableError(
            f"executable {self.id!r} is a target of a call state; run the agent itself"
        )


class _Prepared(NamedTuple):
    """An agent's copy for one frame and the run it prepared."""

    attempt: Agent
    plan: PreparedRun


class _AgentProgram:
    """The ``FrameProgram`` of one agent: a new ``_AgentFrame`` per push."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent

    def preview(self) -> FSMDefinition:
        """The definition of a run with an empty task: what names the frame before a push."""
        definition: FSMDefinition = self._prepare(
            "", self.agent._interface
        ).plan.definition
        return definition

    def build(
        self, inputs: Mapping[str, Any], *, llm_interface: Any, approver: Any
    ) -> _AgentFrame:
        agent = self.agent
        if agent._interface is not None and agent._interface is not llm_interface:
            raise FrameRefusedError(
                "the agent was built with an llm_interface of its own; a frame speaks "
                "on the caller's"
            )
        # DECISION plan-2026-12-14T132332-2a69a4ad/D-003
        # A frame asks ONE approver, the agent's own. Do NOT push a frame under a host approver
        # the agent does not hold (the host's policy would not see the frame's tools), and do
        # NOT hand the host's approver to the agent's steps: its private steps must not be
        # asked about. See decisions.md D-003. An agent with no tool has nothing for a host
        # policy to see, so a host with an approver may push it (a bare `debate`).
        if approver is not None and approver is not agent.hitl and agent.tools:
            raise FrameRefusedError(
                "the caller's API has an approver the agent does not: a frame asks the "
                "agent's approver alone, so the agent needs the same one (hitl=)",
                reason=Reason.APPROVAL_REQUIRED,
            )
        rendered = render_inputs(agent.envelope.contract, dict(inputs))
        declared = agent.envelope.contract.inputs or [_TASK]
        if extra := sorted(set(rendered) - set(declared)):
            raise FrameRefusedError(
                f"a frame takes the inputs {sorted(declared)} only, not {extra}"
            )
        task = rendered.get(_TASK)
        if not isinstance(task, str):
            raise FrameRefusedError(
                "the input 'task' must be a text", reason=Reason.INPUTS_MISSING
            )
        return _AgentFrame(*self._prepare(task, llm_interface))

    def _prepare(self, task: str, llm_interface: Any) -> _Prepared:
        agent = self.agent
        agent._refuse_run_start()
        scope: dict[str, Any] = {
            RUN_TASK: task,
            RUN_SEED: None,
            RUN_DEADLINE: time.monotonic() + agent.config.timeout_seconds,
        }
        # a copy per frame: its own scope, and the caller's interface for what a private
        # step runs by itself (a sample, a subtask)
        attempt = copy.copy(agent._for_attempt(scope))
        attempt._interface = llm_interface
        attempt._api_kwargs = {**agent._api_kwargs, "llm_interface": llm_interface}
        return _Prepared(attempt, attempt._prepare_run(task, None))


class _AgentFrame:
    """One frame of an agent's pattern (the ``OpenFrame`` of the engine)."""

    def __init__(self, attempt: Agent, plan: PreparedRun) -> None:
        self._attempt = attempt
        self._plan = plan
        self._hook: Any = None
        self.failed: FrameResult | None = None
        self.definition: FSMDefinition = plan.definition
        self.instance_identity = definition_digest(plan.definition)
        self.tools = plan.graph_kwargs.get("tools")
        self.approver = plan.graph_kwargs.get("approver")
        self.seed: Mapping[str, Any] = plan.seed
        self.max_steps: int | None = plan.ceiling
        self.max_seconds: float | None = attempt.config.timeout_seconds
        self.seconds_exempt: frozenset[str] = plan.seconds_exempt
        # what the run's compactor does: a frame registers no handler on its host
        self.transient_keys: tuple[str, ...] = TRANSIENT_KEYS

    def before_step(self, view: FrameView, step: int) -> None:
        conversation_id = view.list_active_conversations()[0]
        if self._hook is None:
            self._hook = self._attempt._setup_run(
                view, self._plan.agent_type, register=False
            )
        self._hook(conversation_id, step)

    def failure(self, error: Exception) -> FrameResult:
        held = self._attempt._held_stop(None)
        if held is not None:
            return _frame_result(held)
        return FrameResult(Status.FAILED, Reason.UNEXPECTED_ERROR)

    def finish(self, view: FrameView, end: FrameEnd) -> FrameResult:
        conversation_id = view.list_active_conversations()[0]
        if not end.ended:
            result = RunResult(
                status=Status.ABORTED,
                reason=Reason.BUDGET_SPENT,
                detail={"budget": end.spent},
            )
        else:
            spoken = [
                entry["system"]
                for entry in view.get_conversation_history(conversation_id)
                if entry.get("system")
            ]
            reached = RunResult(
                status=Status.OK,
                answer=spoken[-1] if spoken else None,
                detail={"steps": end.steps, "final_state": end.state_id},
                handle=conversation_id,
            )
            result = self._attempt._verdict(
                view,
                reached,
                view.get_data(conversation_id),
                self._plan.agent_type,
            )
        return _frame_result(self._attempt._held_stop(result) or result)


def _frame_result(result: RunResult) -> FrameResult:
    return FrameResult(result.status, result.reason, result.answer, result.outputs)
