"""The agent patterns as executables of kind ``pattern``.

``builtin_executables()`` serves one ``PatternExecutable`` per id of the ``pattern_agents``
namespace (``PATTERN_AGENTS``, the one id list: never copy it here). ``preset_executables()``
serves the shipped presets that no agent class stands behind, and ``pattern_adapter`` is the
``pattern`` kind of ``executable_kinds``, so a registry loads a user pattern file the same way.
``fsm_llm.agents`` registers all three, so ``ExecutableRegistry().load_sources()`` serves the
patterns by id without the engine importing this package.

The agent is built PER RUN through ``create_agent`` (never through the table directly) and
no per-run state is kept on the executable.

Interface contract:

- ``PatternExecutable(pattern)``, a pattern with no file: lifecycle ``builtin``, contract input
  ``task`` (a ``str``) and, except for the meta-builder, the optional input ``initial_context``
  (also taken by every pattern file; a mapping; the agent strips caller grant and run-output keys itself). ``requires.callables``
  lists the host objects the constructor NEEDS (``chain``, ``tools``, ...: ``_ROWS``), so a
  pattern that needs one is not ``launchable`` and serve and the monitor refuse it. The optional
  objects of its row (``hitl``, ``tools``, ``worker_factory``, ``memory``) are read
  from ``RunContext.callables`` when present. A name is the keyword of the pattern's
  constructor; ``tools`` reaches the parameters of ``create_agent``. There is no ``config`` object
  (plan f2de25c6 step 5.1): the limits of a run are the ``RunContext``'s.
- ``PatternExecutable(pattern, envelope=...)``, a loaded pattern file: header, contract and
  requires come from the envelope. ``template_identity`` is the digest of the document (stable
  across releases, never of a task or an option) and there is no instance identity (the tool
  text depends on the registry of the run). A run builds an ``Agent`` over the file (through
  ``create_agent`` for a built-in id). ``pins`` is accepted for the registry's call
  and unused: code runs no retained instance.
- Budgets and cancel: the run is ``await agent.arun(...)``, the one native body of an ``Agent``
  (no worker thread; a cancelled await rolls the turn back). The token is checked before the run and
  between its steps; ``context.max_seconds`` narrows the agent's ``timeout_seconds`` (the agent takes
  the context itself) and ``context.max_steps`` is a ``ValueError`` (build the agent with
  ``max_iterations``). A spent budget ends ``aborted/budget_spent`` and a set token
  ``aborted/cancelled``, as VALUES of the agent's result, with ``detail["shared_budget"]`` for a spent
  ``RunContext.budget``; a ``RunCancelledError`` in the ``__cause__`` chain of an error the agent
  raised is still a cancel. Any other error propagates.
- What reaches the agent: an ``Agent`` is given the context itself (interface, event log, token,
  shared ledger) and ``RunContext.instructions`` as its ``instructions``; ``meta_builder`` only
  the interface and the event log; a swarm nothing (its members own theirs). ``tools`` and
  ``hitl`` come from ``RunContext.callables``.
- ``RunContext.instructions`` (operator text) becomes the agent's ``instructions``. Over 2000 characters
  raises ``ValidationError`` before any model call.
- Result: the agent's ``RunResult`` with ``detail["pattern"]`` and the identity of the call
  (a template digest and no instance identity, no handle); ``outputs`` is the public context of an
  ``Agent`` run (D-006 of plan f2de25c6). For the meta-builder (a single ``run(task)``) the artifact is in ``outputs``, and an invalid one is ``failed`` with the
  validation errors in ``detail``.
- HITL: the executable never builds a ``HumanInTheLoop`` and never writes an approval grant. The
  host's ``hitl`` passes through unchanged and the agent's own gate stays the only place a grant
  is made. A ``requires_approval`` tool with no ``hitl`` raises ``AgentError`` at construction,
  before any model call.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

from fsm_llm.agents import Agent, create_agent, fsm_definitions
from fsm_llm.agents.auto_memory_steps import MEMORY_VARIANT, is_memory_file
from fsm_llm.agents.definitions import (
    MetaBuilderConfig,
    MetaBuilderResult,
    config_for_interface,
)
from fsm_llm.agents.pattern_chain import CHAIN_DERIVED_OPTIONS
from fsm_llm.agents.pattern_files import PATTERN_ORDER, load_envelope
from fsm_llm.agents.pattern_inputs import OPTIONAL_TOOLS, pattern_fsm
from fsm_llm.agents.verify_steps import VERIFY_VARIANT, is_verify_file
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.executable import (
    Capability,
    Contract,
    ExecutableEnvelope,
    Requires,
)
from fsm_llm.core.definitions.executable_instance import identity_of, instantiate_body
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.engine.context import RunCancelledError, RunContext
from fsm_llm.engine.executables.code_backed import CodeBackedExecutable, cause_chain
from fsm_llm.engine.executables.namespaces import PATTERN_AGENTS
from fsm_llm.tools import ToolRegistry, registry_from

__all__ = [
    "PatternExecutable",
    "builtin_executables",
    "pattern_adapter",
    "preset_executables",
]

_TOOLS = Capability.TOOLS
_HITL = Capability.HITL


@dataclass(frozen=True)
class _Row:
    """What one pattern needs beyond a task: see the module docstring."""

    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    tools: Literal["none", "some"] = "none"
    capabilities: tuple[Capability, ...] = ()
    initial_context: bool = True


# One row per id of the ``pattern_agents`` namespace (a test holds the key sets equal).
_ROWS: dict[str, _Row] = {
    "react": _Row(("tools",), ("hitl",), "some", (_TOOLS, _HITL)),
    "rewoo": _Row(("tools",), (), "some", (_TOOLS,)),
    "debate": _Row(),
    "plan_execute": _Row(optional=("tools",)),
    "prompt_chain": _Row(("chain",)),
    "self_consistency": _Row(),
    "orchestrator": _Row(optional=("tools", "worker_factory")),
    "adapt": _Row(optional=("tools",)),
    "evaluator_optimizer": _Row(("evaluation_fn",)),
    "maker_checker": _Row(("maker_instructions", "checker_instructions")),
    "reflexion": _Row(("tools",), ("hitl",), "some", (_TOOLS, _HITL)),
    "meta_builder": _Row(
        capabilities=(Capability.CONVERSATIONAL,),
        initial_context=False,
    ),
    "swarm": _Row(("agents", "entry_agent"), ("memory",)),
    "parallel_react": _Row(("tools",), (), "some", (_TOOLS,)),
    "native_fc": _Row(("tools",), (), "some", (_TOOLS,)),
    "verified_react": _Row(("tools",), ("hitl",), "some", (_TOOLS, _HITL)),
    "auto_memory": _Row(("tools",), ("hitl", "memory"), "some", (_TOOLS, _HITL)),
    "reasoning_react": _Row(("tools",), ("hitl",), "some", (_TOOLS, _HITL)),
}

#: The host objects a built-in pattern FILE reads when present beyond ``tools`` and ``hitl`` (which the
#: file's own claims decide): the workers of ``orchestrator`` and the store of ``auto_memory``.
_FILE_OPTIONAL: dict[str, tuple[str, ...]] = {
    "orchestrator": ("worker_factory",),
    "auto_memory": ("memory",),
}


#: The ``detail`` keys of an ``Agent`` result that a pattern executable never reported.
_BODY_ONLY_DETAIL = frozenset({"steps", "final_state", "trace"})


def _impl_of(build: Any) -> str:
    """The dotted name of what ``create_agent`` builds for a built-in id: ``Agent`` for a file pattern
    (the id is bound by a ``functools.partial``), else the class."""
    cls = build.func if isinstance(build, partial) else build
    return f"{cls.__module__}.{cls.__qualname__}"


class PatternExecutable(CodeBackedExecutable):
    """One built-in agent pattern, served by its ``create_agent`` name."""

    refused_budgets = (
        "max_steps",
    )  # `execute` refuses it: build the agent with `max_iterations`

    def __init__(
        self,
        pattern: str,
        *,
        envelope: ExecutableEnvelope | None = None,
        builtin: bool = False,
        pins: Any = None,
    ) -> None:
        self.pattern = pattern
        self.envelope = envelope
        # a built-in id is built by `create_agent` (which never consults a registry); any other file by `Agent`
        self._builtin = builtin
        if envelope is not None:
            self._init_from_file(envelope, builtin)
            return
        row = _ROWS[pattern]
        self._row = row
        outputs = ["artifact", "artifact_type"] if pattern == "meta_builder" else []
        super().__init__(
            id=pattern,
            kind="pattern",
            impl=_impl_of(PATTERN_AGENTS.resolve(pattern)),
            contract=Contract(inputs=["task"], outputs=outputs),
            requires=Requires(tools=row.tools, callables=list(row.required)),
            capabilities=row.capabilities,
            optional_inputs=("initial_context",) if row.initial_context else (),
            optional_callables=row.optional,
        )

    def _init_from_file(self, envelope: ExecutableEnvelope, builtin: bool) -> None:
        """Header, contract and objects from a loaded pattern file.

        ``template_identity`` is the digest of the document (never of a release or a caller),
        the lifecycle is the document's, and the objects read are its ``requires.callables``
        plus the optional ``tools`` (when the file may use some), ``hitl`` (a file that claims
        the capability) and, for a built-in id, the optional objects of ``_FILE_OPTIONAL`` and the
        tools of a pattern of ``OPTIONAL_TOOLS``.
        """
        required = tuple(envelope.requires.callables)
        some_tools = envelope.requires.tools not in ("none", [])
        optional = tuple(
            name
            for name in ("tools", "hitl")
            if name not in required
            and (name != "hitl" or Capability.HITL in envelope.capabilities)
            and (name != "tools" or some_tools)
        )
        if builtin:
            # a pattern may name host objects it reads when present (orchestrator: worker_factory); a
            # file's requires.callables are REQUIRED ones (D-018)
            if envelope.id in OPTIONAL_TOOLS and "tools" not in optional:
                optional += ("tools",)
            optional += _FILE_OPTIONAL.get(envelope.id, ())
        self._row = _Row(required, optional)
        super().__init__(
            id=envelope.id,
            kind="pattern",
            impl=_impl_of(Agent),
            contract=envelope.contract,
            requires=envelope.requires,
            capabilities=envelope.capabilities,
            optional_inputs=("initial_context",),
            optional_callables=optional,
            version=envelope.version,
        )
        self.template_identity = identity_of(envelope).template_identity or ""
        self.lifecycle = envelope.lifecycle

    # DECISION plan-2026-11-25T145435-659c07c3/D-005
    # A preview is a fresh FSM dict and nothing else: no agent, model, handler, `HumanInTheLoop`,
    # event log or caller text (no argument; a variable is the fixed string `<name>`). A stub
    # tool is never flagged and never run. Do NOT build the real agent to draw it, take a task, or
    # return a half graph (a file that cannot instantiate raises its typed error).
    def preview_definition(self) -> dict[str, Any] | None:
        """The FSM an agent of this pattern runs, as a fresh dict; ``None`` for swarm (no FSM)."""
        if self.envelope is not None:
            variables = {name: f"<{name}>" for name in self.envelope.variables}
            # a chain's states follow its `steps` through what the agent derives, also in a preset
            if CHAIN_DERIVED_OPTIONS[0] in self.envelope.graph.options:
                return pattern_fsm(self.envelope, tools=None, variables=variables)
            # a file that takes a memory store or a verifier draws its recall, remember and verify states, as an
            # agent runs them
            steps = (
                *((MEMORY_VARIANT,) if is_memory_file(self.envelope) else ()),
                *((VERIFY_VARIANT,) if is_verify_file(self.envelope) else ()),
            )
            return instantiate_body(
                self.envelope, None, variants=steps, variables=variables
            )
        stub = ToolRegistry().register_function(
            lambda: "", name="lookup", description="A stub tool."
        )
        build = {
            "meta_builder": fsm_definitions.build_meta_builder_fsm,
            # the graph react of that agent: the stub tool and its own ``reason``
            "reasoning_react": lambda: pattern_fsm(
                load_envelope("react"),
                tools=stub.register_function(
                    lambda: "", name="reason", description="A stub tool."
                ),
                variables={"tool_names": "<tool_names>"},
            ),
        }.get(self.pattern)
        return build() if build else None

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
        if context.max_steps is not None:
            raise ValueError(
                "max_steps is not a budget of an agent pattern: build the agent with "
                "max_iterations instead"
            )
        task = inputs["task"]
        if not isinstance(task, str):
            raise ValueError(f"input 'task' must be a str, got {type(task).__name__}")
        seed = inputs.get("initial_context")
        if seed is not None and not isinstance(seed, Mapping):
            raise ValueError("input 'initial_context' must be a mapping")
        agent = self._build(objects, context)
        try:
            # DECISION plan-2026-12-09T152531-f2de25c6/D-029
            # The run is the agent's own `arun`, awaited: a cancelled await rolls the turn back and
            # no worker thread is left running (the sync `agent.run` is no longer offloaded). Do NOT run
            # `agent.run` on a worker here, and do NOT map a stop back to an exception: an `Agent`
            # returns `aborted/budget_spent` and `aborted/cancelled` itself (D-004).
            if self._row.initial_context:
                outcome = await agent.arun(
                    task, dict(seed) if seed is not None else None
                )
            else:
                outcome = await agent.arun(task)
        except Exception as error:
            # a cancel the agent wrapped in its own error is still a cancel (plan 7efd5cb4 D-005)
            if not any(isinstance(e, RunCancelledError) for e in cause_chain(error)):
                raise
            return self.stopped(
                Status.ABORTED, Reason.CANCELLED, identity, pattern=self.pattern
            )
        return self._result(outcome, identity)

    def _build(self, objects: Mapping[str, Any], context: RunContext) -> Any:
        """The agent of ONE run, built by ``create_agent`` (a built-in id) or ``Agent`` (any other
        file) from the resolved host objects."""
        kwargs = dict(objects)
        tools = kwargs.pop("tools", None)
        pattern = self.pattern
        if pattern == "swarm":
            # its members own their models: only the clock of the run is the swarm's own
            if context.max_seconds is not None:
                kwargs["timeout_seconds"] = context.max_seconds
            return create_agent(pattern, tools, **kwargs)
        if pattern == "meta_builder":
            llm = context.resolve_llm()
            if llm is not None:
                kwargs["llm_interface"] = llm
            if context.event_log is not None:
                kwargs["event_log"] = context.event_log
            # DECISION plan-2026-11-20T055240-ace7a8c8/D-068: a run budget sets the agent's timeout and
            # there is no host choice to keep. Do NOT assign `max_seconds` of a run that has none.
            if context.max_seconds is not None:
                kwargs["config"] = config_for_interface(
                    MetaBuilderConfig, llm, timeout_seconds=context.max_seconds
                )
            return create_agent(pattern, tools, **kwargs)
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
        return create_agent(pattern, tools, **kwargs)

    def _result(self, outcome: Any, identity: Identity) -> RunResult:
        base = (
            outcome.run_result() if isinstance(outcome, MetaBuilderResult) else outcome
        )
        # the facts that no pattern executable result ever carried stay out (`steps` and `final_state` of
        # the engine body, the `trace` of the agent): the `detail` of a pattern run keeps its keys (a frozen
        # parity row holds them)
        detail = {
            **{k: v for k, v in base.detail.items() if k not in _BODY_ONLY_DETAIL},
            "kind": self.kind,
            "pattern": self.pattern,
        }
        return RunResult(
            status=base.status,
            reason=base.reason,
            outputs=base.outputs,
            answer=base.answer,
            detail=detail,
            identity=identity,
        )


def pattern_adapter(
    envelope: ExecutableEnvelope, *, pins: Any = None
) -> PatternExecutable:
    """The adapter of the ``pattern`` kind (``EXECUTABLE_KINDS``): a loaded envelope to an executable."""
    return PatternExecutable(envelope.id, envelope=envelope, pins=pins)


def builtin_executables() -> list[PatternExecutable]:
    """One executable per ``create_agent`` pattern, in the order of ``PATTERN_AGENTS``.

    A pattern with a shipped file (``pattern_files.PATTERN_ORDER``) is served by its file.
    """
    shipped = {
        name: PatternExecutable(name, envelope=load_envelope(name), builtin=True)
        for name in PATTERN_ORDER
        if name in PATTERN_AGENTS
    }
    return [
        shipped.get(pattern) or PatternExecutable(pattern)
        for pattern in (name for name, _ in PATTERN_AGENTS.items())
    ]


def preset_executables() -> list[PatternExecutable]:
    """One executable per shipped preset no ``create_agent`` id names: an ``Agent`` runs it and
    ``contract.input_templates`` render the caller's arguments.
    """
    return [
        PatternExecutable(name, envelope=load_envelope(name))
        for name in PATTERN_ORDER
        if name not in PATTERN_AGENTS
    ]
