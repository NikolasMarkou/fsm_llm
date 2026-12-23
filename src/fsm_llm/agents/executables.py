"""The agent patterns as executables a registry serves as kind ``pattern``.

The agent is built PER RUN and no per-run state is kept on the executable. It never
builds a ``HumanInTheLoop`` and never writes a grant: the host's ``hitl`` passes
through unchanged. ``PATTERN_ORDER`` is the one id list: never copy it here.
"""

from __future__ import annotations

from collections.abc import Awaitable, Mapping
from functools import cached_property
from typing import Any

from fsm_llm.agents import Agent, create_agent
from fsm_llm.agents.auto_memory_steps import MEMORY_CALLABLE, is_memory_file
from fsm_llm.agents.frames import frame_program, refuse_unframeable
from fsm_llm.agents.pattern_chain import CHAIN_DERIVED_OPTIONS
from fsm_llm.agents.pattern_files import PATTERN_ORDER, load_envelope
from fsm_llm.agents.pattern_inputs import pattern_fsm, step_variants, takes_tools
from fsm_llm.agents.pattern_specs import spec_of
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.executable import (
    Capability,
    Contract,
    ExecutableEnvelope,
)
from fsm_llm.core.definitions.executable_instance import identity_of, instantiate_body
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.engine.context import RunCancelledError, RunContext
from fsm_llm.engine.executables.code_backed import CodeBackedExecutable, cause_chain
from fsm_llm.engine.executables.protocol import ExecutableError
from fsm_llm.engine.kinds.frames import ANSWER_OUTPUT
from fsm_llm.llm import PLACEHOLDER_MODEL
from fsm_llm.tools import ToolRegistry, registry_from

__all__ = [
    "PatternExecutable",
    "builtin_executables",
    "checked_task",
    "pattern_adapter",
    "run_agent",
]

#: The id of the ``react`` file with a ``reason`` tool: served as its own executable, run by ``create_agent``.
_REASONING_REACT = "reasoning_react"
_AGENT_IMPL = f"{Agent.__module__}.{Agent.__qualname__}"

#: The ``detail`` keys of an ``Agent`` result that a pattern executable never reported.
_BODY_ONLY_DETAIL = frozenset({"steps", "final_state", "trace"})


def checked_task(inputs: Mapping[str, Any], context: RunContext) -> str:
    """The ``task`` of a run, after the two refusals every agent executable shares.

    ``ValueError`` for a ``max_steps`` on the context (no budget of an agent) and for a
    task that is not a ``str``.
    """
    if context.max_steps is not None:
        raise ValueError(
            "max_steps is not a budget of an agent pattern: build the agent with "
            "max_iterations instead"
        )
    task = inputs["task"]
    if not isinstance(task, str):
        raise ValueError(f"input 'task' must be a str, got {type(task).__name__}")
    return task


# The run is the agent's own `arun`, awaited, so a cancel rolls the turn back and leaves no worker thread; never offload `agent.run`, never map a stop back to an exception.
async def run_agent(
    owner: CodeBackedExecutable, run: Awaitable[RunResult], identity: Identity
) -> RunResult:
    """Await *run*, the ``arun`` of an agent, and shape its result as that of *owner*.

    A ``RunCancelledError`` in the ``__cause__`` chain of an error is a cancel.
    """
    try:
        base = await run
    except Exception as error:
        if not any(isinstance(e, RunCancelledError) for e in cause_chain(error)):
            raise
        return owner.stopped(
            Status.ABORTED, Reason.CANCELLED, identity, pattern=owner.id
        )
    # the facts that no pattern executable result ever carried stay out (`steps` and `final_state` of
    # the engine body, the `trace` of the agent): the `detail` of a pattern run keeps its keys (a frozen
    # parity row holds them)
    detail = {
        **{k: v for k, v in base.detail.items() if k not in _BODY_ONLY_DETAIL},
        "kind": owner.kind,
        "pattern": owner.id,
    }
    return RunResult(
        status=base.status,
        reason=base.reason,
        outputs=base.outputs,
        answer=base.answer,
        detail=detail,
        identity=identity,
    )


class PatternExecutable(CodeBackedExecutable):
    """One agent pattern file, or one configured agent as a frame target (``agent=``).

    The inputs are ``task`` and the optional ``initial_context``; host objects are read
    from ``RunContext.callables``. A spent budget and a set token come back as values.

    With ``agent=`` (``Agent.as_executable``) it is a target of a ``call`` state: its
    ``frame_program`` is what the call pushes and its own run is refused. It is never
    saved, so a restart with its frame open ends the call ``failed/run_lost``.
    """

    def __init__(
        self,
        pattern: str,
        *,
        envelope: ExecutableEnvelope | None = None,
        agent: Agent | None = None,
    ) -> None:
        self.pattern = pattern
        self._agent = agent
        # a built-in id is built by `create_agent` (which never consults a registry); any other file by `Agent`
        self._builtin = (
            envelope is None
            and agent is None
            and (pattern in PATTERN_ORDER or pattern == _REASONING_REACT)
        )
        if agent is not None:
            self.envelope = None
            self._init_frame(agent)
            return
        # `reasoning_react` is the react file with a `reason` tool: its claims are the file's, but it
        # has no file of its own to draw or to run as a frame (`envelope` stays `None`)
        reasoning = envelope is None and pattern == _REASONING_REACT
        file = envelope or load_envelope("react" if reasoning else pattern)
        self._init_from_file(file)
        self.envelope = None if reasoning else file

    def _init_frame(self, agent: Agent) -> None:
        """A configured agent as a ``call`` target, with the one output ``answer``."""
        refuse_unframeable(agent)
        envelope = agent.envelope
        document = identity_of(envelope).template_identity
        super().__init__(
            id=self.pattern,
            kind="pattern",
            impl=f"{type(self).__module__}.{type(self).__qualname__}:{document}",
            contract=Contract(
                inputs=list(envelope.contract.inputs or ["task"]),
                input_templates=dict(envelope.contract.input_templates),
                outputs=[ANSWER_OUTPUT],
            ),
            capabilities=tuple(
                c for c in envelope.capabilities if c is Capability.HITL
            ),
        )

    def _init_from_file(self, envelope: ExecutableEnvelope) -> None:
        """Header, contract and objects from a loaded pattern file.

        ``reasoning_react`` keeps a digest of its own row: its document is the ``react``
        file.
        """
        required = tuple(envelope.requires.callables)
        optional = tuple(
            name
            for name in ("tools", "hitl")
            if name not in required
            and (name != "hitl" or Capability.HITL in envelope.capabilities)
            and (name != "tools" or takes_tools(envelope))
        )
        if self._builtin:
            # a pattern may name host objects it reads when present (orchestrator: worker_factory); a
            # file's requires.callables are REQUIRED ones
            memory = (MEMORY_CALLABLE,) if is_memory_file(envelope) else ()
            optional += (*spec_of(envelope).served, *memory)
        super().__init__(
            id=self.pattern,
            kind="pattern",
            impl=_AGENT_IMPL,
            contract=envelope.contract,
            requires=envelope.requires,
            capabilities=envelope.capabilities,
            optional_inputs=("initial_context",),
            optional_callables=optional,
            version=envelope.version,
        )
        if self.pattern == envelope.id:
            self.template_identity = identity_of(envelope).template_identity or ""
        self.lifecycle = envelope.lifecycle

    @cached_property
    def frame_program(self) -> Any:
        """The program a ``call`` state pushes for this target, or ``None``.

        A pattern that needs no tool and no host object runs as a frame as it is; a
        configured agent (``agent=``) is its own program.
        """
        if self._agent is not None:
            return frame_program(self._agent)
        envelope = self.envelope
        if (
            envelope is None
            or envelope.requires.callables
            or envelope.requires.tools not in ("none", [])
        ):
            return None
        # the model name is never used: the frame speaks on the caller's interface
        return frame_program(Agent(envelope, model=PLACEHOLDER_MODEL))

    # A preview is a fresh FSM dict and nothing else: never build the real agent to draw it, take a task or return a half graph; a stub tool is never flagged and never run.
    def preview_definition(self) -> dict[str, Any] | None:
        """The FSM an agent of this pattern runs, as a fresh dict; ``None`` for a frame target."""
        envelope = self.envelope
        if envelope is None:
            if self.pattern != _REASONING_REACT or self._agent is not None:
                return None
            # the graph react of that agent: the stub tool and its own ``reason``
            stub = ToolRegistry().register_function(
                lambda: "", name="lookup", description="A stub tool."
            )
            return pattern_fsm(
                load_envelope("react"),
                tools=stub.register_function(
                    lambda: "", name="reason", description="A stub tool."
                ),
                variables={"tool_names": "<tool_names>"},
            )
        variables = {name: f"<{name}>" for name in envelope.variables}
        # a chain's states follow its `steps` through what the agent derives, also in a preset
        if CHAIN_DERIVED_OPTIONS[0] in envelope.body.options:
            return pattern_fsm(envelope, tools=None, variables=variables)
        # a file that takes a memory store or a verifier draws its recall, remember and verify states, as an
        # agent runs them
        return instantiate_body(
            envelope, None, variants=step_variants(envelope), variables=variables
        )

    # An executable never supplies an approval grant: the host's `hitl` passes through unchanged; never build a `HumanInTheLoop` here or write a grant or run-output key into `initial_context`.
    async def execute(
        self,
        inputs: Mapping[str, Any],
        objects: Mapping[str, Any],
        context: RunContext,
        identity: Identity,
    ) -> RunResult:
        if self._agent is not None:
            # the agent's limits are the ones it was built with, so a run under a caller's context would
            # ignore that context
            raise ExecutableError(
                f"executable {self.id!r} is a target of a call state; run the agent itself"
            )
        task = checked_task(inputs, context)
        seed = inputs.get("initial_context")
        if seed is not None and not isinstance(seed, Mapping):
            raise ValueError("input 'initial_context' must be a mapping")
        agent = self._build(objects, context)
        return await run_agent(
            self, agent.arun(task, dict(seed) if seed is not None else None), identity
        )

    def _build(self, objects: Mapping[str, Any], context: RunContext) -> Any:
        """The agent of ONE run, built from the resolved host objects.

        ``create_agent`` builds a built-in id, ``Agent`` any other file.
        """
        kwargs = dict(objects)
        tools = kwargs.pop("tools", None)
        # an `Agent` takes the context itself (interface, log, token, ledger, `max_seconds`) and the
        # operator's text of the role as its instructions
        kwargs["context"] = context
        if context.instructions:
            kwargs["instructions"] = context.instructions
        if self.envelope is not None and not self._builtin:
            registry = (
                tools
                if tools is None or isinstance(tools, ToolRegistry)
                else registry_from(tools)
            )
            return Agent(self.envelope, registry, **kwargs)
        return create_agent(self.pattern, tools, **kwargs)


def pattern_adapter(
    envelope: ExecutableEnvelope, *, pins: Any = None
) -> PatternExecutable:
    """The adapter of the ``pattern`` kind: a loaded envelope to an executable.

    ``pins`` is accepted for the registry's call and unused: code runs no retained
    instance.
    """
    return PatternExecutable(envelope.id, envelope=envelope)


def builtin_executables() -> list[CodeBackedExecutable]:
    """One executable per id of ``PATTERN_ORDER``, and ``reasoning_react``."""
    return [PatternExecutable(name) for name in (*PATTERN_ORDER, _REASONING_REACT)]
