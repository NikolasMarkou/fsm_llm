"""The agent patterns as executables a registry serves as kind ``pattern``.

``builtin_executables()`` serves one executable per id of ``PATTERN_ORDER`` (the one id list: never
copy it here), ``reasoning_react`` (the ``react`` file with a ``reason`` tool) and ``meta_builder``
(``MetaBuilderExecutable``, the one executable that is code). ``pattern_adapter`` is the
``pattern`` kind of ``executable_kinds``, so a registry loads a user pattern file the same way.
``fsm_llm.agents`` registers both, so ``ExecutableRegistry().load_sources()`` serves the
patterns by id without the engine importing this package.

The agent is built PER RUN through ``create_agent`` (never through the table directly) and
no per-run state is kept on the executable.

Interface contract:

- ``PatternExecutable(pattern)``: lifecycle ``builtin``, contract input ``task`` (a ``str``) and the
  optional input ``initial_context`` (a mapping; the agent strips caller grant and run-output keys
  itself). ``requires.callables`` lists the host objects the constructor NEEDS, so a pattern that
  needs one is not ``launchable`` and serve and the monitor refuse it. The optional objects of its
  file (``hitl``, ``tools``, ``worker_factory``, ``memory``) are read from ``RunContext.callables``
  when present. A name is the keyword of the pattern's constructor; ``tools`` reaches the
  parameters of ``create_agent``. There is no ``config`` object (plan f2de25c6 step 5.1): the
  limits of a run are the ``RunContext``'s.
- ``PatternExecutable(id, agent=agent)`` (built by ``Agent.as_executable``): a configured agent as a
  target of a ``call`` state. Its ``frame_program`` is what a ``call`` pushes; its run is refused
  (``ExecutableError``, the agent itself is run with ``agent.run``). A call passes the pattern's
  declared inputs and nothing else (no ``initial_context``). ``AgentError`` at construction for an
  agent a frame cannot carry (``refuse_unframeable``). It names objects of this process: it is
  never saved, and a restart, resume or fork with its frame open ends the call ``failed/run_lost``.
- A pattern with a shipped file is served by that file: ``PatternExecutable(name)`` loads it
  (``reasoning_react`` loads the ``react`` file and keeps its own id and identity).
  ``PatternExecutable(id, envelope=...)`` takes any other loaded pattern file. Header, contract and
  requires come from the envelope. ``template_identity`` is the digest of the document (stable
  across releases, never of a task or an option) and there is no instance identity (the tool
  text depends on the registry of the run). A run builds an ``Agent`` over the file (through
  ``create_agent`` for a built-in id).
- Budgets and cancel: the run is ``await agent.arun(...)``, the one native body of an ``Agent``
  (no worker thread; a cancelled await rolls the turn back). The token is checked before the run and
  between its steps; ``context.max_seconds`` narrows the agent's ``timeout_seconds`` (the agent takes
  the context itself) and ``context.max_steps`` is a ``ValueError`` (build the agent with
  ``max_iterations``). A spent budget ends ``aborted/budget_spent`` and a set token
  ``aborted/cancelled``, as VALUES of the agent's result, with ``detail["shared_budget"]`` for a spent
  ``RunContext.budget``; a ``RunCancelledError`` in the ``__cause__`` chain of an error the agent
  raised is still a cancel. Any other error propagates.
- What reaches the agent: an ``Agent`` is given the context itself (interface, event log, token,
  shared ledger) and ``RunContext.instructions`` as its ``instructions``. ``tools`` and
  ``hitl`` come from ``RunContext.callables``. The shared run steps (the checks of a task, the stop
  to a value, the result) are the module functions ``checked_task`` and ``run_agent``, which
  ``MetaBuilderExecutable`` uses too.
- ``RunContext.instructions`` (operator text) becomes the agent's ``instructions``. Over 2000 characters
  raises ``ValidationError`` before any model call.
- Result: the agent's ``RunResult`` with ``detail["pattern"]`` and the identity of the call
  (a template digest and no instance identity, no handle); ``outputs`` is the public context of an
  ``Agent`` run (D-006 of plan f2de25c6).
- HITL: the executable never builds a ``HumanInTheLoop`` and never writes an approval grant. The
  host's ``hitl`` passes through unchanged and the agent's own gate stays the only place a grant
  is made. A ``requires_approval`` tool with no ``hitl`` raises ``AgentError`` at construction,
  before any model call.
"""

from __future__ import annotations

from collections.abc import Awaitable, Mapping
from functools import cached_property
from typing import Any

from fsm_llm.agents import Agent, create_agent
from fsm_llm.agents.frames import frame_program, refuse_unframeable
from fsm_llm.agents.pattern_chain import CHAIN_DERIVED_OPTIONS
from fsm_llm.agents.pattern_files import PATTERN_ORDER, load_envelope
from fsm_llm.agents.pattern_inputs import pattern_fsm, step_variants, takes_tools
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

#: The host objects a built-in pattern FILE reads when present beyond ``tools`` and ``hitl`` (which the
#: file's own claims decide): the workers of ``orchestrator`` and the store of ``auto_memory``.
_FILE_OPTIONAL: dict[str, tuple[str, ...]] = {
    "orchestrator": ("worker_factory",),
    "auto_memory": ("memory",),
}


#: The ``detail`` keys of an ``Agent`` result that a pattern executable never reported.
_BODY_ONLY_DETAIL = frozenset({"steps", "final_state", "trace"})


def checked_task(inputs: Mapping[str, Any], context: RunContext) -> str:
    """The ``task`` of a run, after the two refusals every agent executable shares: a ``max_steps``
    on the context (not a budget of an agent) and a task that is not a ``str`` (``ValueError``)."""
    if context.max_steps is not None:
        raise ValueError(
            "max_steps is not a budget of an agent pattern: build the agent with "
            "max_iterations instead"
        )
    task = inputs["task"]
    if not isinstance(task, str):
        raise ValueError(f"input 'task' must be a str, got {type(task).__name__}")
    return task


# DECISION plan-2026-12-09T152531-f2de25c6/D-029
# The run is the agent's own `arun`, awaited: a cancelled await rolls the turn back and
# no worker thread is left running (the sync `agent.run` is no longer offloaded). Do NOT run
# `agent.run` on a worker here, and do NOT map a stop back to an exception: an `Agent`
# returns `aborted/budget_spent` and `aborted/cancelled` itself (D-004).
async def run_agent(
    owner: CodeBackedExecutable, run: Awaitable[RunResult], identity: Identity
) -> RunResult:
    """Await *run*, the ``arun`` of an agent, and shape its result as that of *owner* (``detail`` gains
    the kind and the pattern id). A ``RunCancelledError`` in the ``__cause__`` chain of an error the
    agent raised is a cancel (plan 7efd5cb4 D-005); any other error propagates."""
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
    """One agent pattern file, or one configured agent as a frame target (``agent=``)."""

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
        """A configured agent as a target of a ``call`` state: the contract of its file, the one output
        ``answer`` and the identity of the agent's document under this class."""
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

        ``template_identity`` is the digest of the document (never of a release or a caller),
        the lifecycle is the document's, and the objects read are its ``requires.callables``
        plus the optional ``tools`` (when the file may use some), ``hitl`` (a file that claims
        the capability) and, for a built-in id, the optional objects of ``_FILE_OPTIONAL``; ``tools`` is
        optional for a file that ``takes_tools``. ``reasoning_react`` keeps the digest of its code
        row (id, claims and the agent class), because its document is the ``react`` file.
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
            # file's requires.callables are REQUIRED ones (D-018)
            optional += _FILE_OPTIONAL.get(envelope.id, ())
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

    # DECISION plan-2026-11-25T145435-659c07c3/D-005
    # A preview is a fresh FSM dict and nothing else: no agent, model, handler, `HumanInTheLoop`,
    # event log or caller text (no argument; a variable is the fixed string `<name>`). A stub
    # tool is never flagged and never run. Do NOT build the real agent to draw it, take a task, or
    # return a half graph (a file that cannot instantiate raises its typed error).
    @cached_property
    def frame_program(self) -> Any:
        """A pattern that needs no tool and no host object runs as a frame of a ``call`` as it
        is, on the caller's interface; a configured agent (``agent=``) is its own program; ``None`` for any other
        (register a configured agent)."""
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

    # DECISION plan-2026-11-20T055240-ace7a8c8/D-061
    # An executable NEVER supplies an approval grant: the host's `hitl` object passes through
    # `objects` unchanged and the agent's own gate stays the only place the driver grant is
    # written, bound to one exact call. Do NOT build a `HumanInTheLoop` here (not even a default
    # or an auto-approving one), do NOT write the grant key or any run-output key into
    # `initial_context`, and do NOT filter or forward the caller's seed in a new way: the agent
    # strips grant and run-output keys itself (`filter_caller_inputs`). A tool with
    # `requires_approval` and no `hitl` raises `AgentError` at construction, before any model call.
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
        """The agent of ONE run, built by ``create_agent`` (a built-in id) or ``Agent`` (any other
        file) from the resolved host objects."""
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
    """The adapter of the ``pattern`` kind (``EXECUTABLE_KINDS``): a loaded envelope to an executable.

    ``pins`` is accepted for the registry's call and unused: code runs no retained instance.
    """
    return PatternExecutable(envelope.id, envelope=envelope)


def builtin_executables() -> list[CodeBackedExecutable]:
    """One executable per built-in pattern: the shipped files in ``PATTERN_ORDER`` (presets included),
    ``reasoning_react`` and ``meta_builder`` (the one that is code)."""
    from fsm_llm.agents.meta_executable import MetaBuilderExecutable

    return [
        *(PatternExecutable(name) for name in (*PATTERN_ORDER, _REASONING_REACT)),
        MetaBuilderExecutable(),
    ]
