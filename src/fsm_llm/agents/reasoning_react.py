"""
ReasoningReactAgent: the graph ``react`` with a ``reason`` tool.

``reason`` is a real tool that runs a structured reasoning solve (the executable ``reasoning.solve``),
so the agent decides when to use structured reasoning and when to use a regular tool. The loop, the
HITL boundary, the stream and the result are those of ``ReactAgent``; no handler is bound.
The solve is found by name in an ``ExecutableRegistry``: this module imports no
``fsm_llm.reasoning`` (the entry point ``fsm_llm.executable_sources`` names it).
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Iterable
from typing import Any

from fsm_llm import API, LiteLLMInterface
from fsm_llm.agents.constants import ReasoningIntegrationKeys
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.llm import resolve_model
from fsm_llm.logging import logger
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolCall, ToolDefinition, ToolRegistry, ToolResult
from fsm_llm.tools.errors import ToolArgumentError, ToolExecutionError

from .definitions import AgentConfig
from .react import ReactAgent
from .tools import refuse_execute_without_gated


class _ReasonToolRegistry(ToolRegistry):
    """The caller's tools plus the ``reason`` pseudo-tool, without mutating them.

    Interface contract: built from the caller's registry ``base``; a LIVE view
    of ``base`` (a tool registered on ``base`` later is listed, flagged and
    executed with its current definition) plus the tools registered on this
    object (the ``reason`` pseudo-tool). A name ``base`` holds always resolves
    to ``base``. ``execute`` of such a name goes to ``base.execute``, so a
    ``CachingToolRegistry``/``RetryingToolRegistry`` keeps its behaviour
    (REACT-05: a plain copy dropped it); any other name runs here. Semantic
    prompt filtering (``SemanticToolRegistry.retrieve``) is not carried over.
    """

    # DECISION plan-2026-09-29T103145-06a5ec0a/D-052: a live view, not a
    # snapshot. The snapshot kept a tool's construction-time flag while
    # `execute` ran the caller's current definition, so a tool re-registered
    # on the caller's registry with requires_approval=True ran unasked, and
    # the run() refusal could not see a flag added after construction. Do NOT
    # copy `base`'s tools into this registry again.
    def __init__(self, base: ToolRegistry) -> None:
        # `execute` passes `gated` on to *base* (D-033).
        refuse_execute_without_gated(base)
        super().__init__()
        self._base = base

    def _own_tools(self) -> list[ToolDefinition]:
        return [t for t in super().list_tools() if t.name not in self._base]

    def list_tools(self) -> list[ToolDefinition]:
        return self._base.list_tools() + self._own_tools()

    def get(self, name: str) -> ToolDefinition:
        if name in self._base:
            return self._base.get(name)
        return super().get(name)

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.list_tools()]

    def __len__(self) -> int:
        return len(self.list_tools())

    def __contains__(self, name: str) -> bool:
        return name in self._base or super().__contains__(name)

    def subset(self, names: Iterable[str]) -> _ReasonToolRegistry:
        """The named tools: the caller's registry narrowed by ITS ``subset`` (so its wrapper
        policy is kept: a cache stays a fresh cache, a retry stays a retry) plus the
        ``reason`` tool when it is named. This class needs no ``_empty_like``: it is built here,
        from the narrowed base. See ``ToolRegistry.subset``."""
        wanted = self._resolve_names(names)
        narrowed = _ReasonToolRegistry(
            self._base.subset([name for name in wanted if name in self._base])
        )
        for tool in self._own_tools():
            if tool.name in wanted:
                narrowed.register(tool)
        return narrowed

    def execute(self, tool_call: ToolCall, *, gated: bool = False) -> ToolResult:
        """Run a caller tool on the caller's registry, else the ``reason`` tool.

        ``gated`` reaches whichever registry runs the call.
        """
        if tool_call.tool_name in self._base:
            return self._base.execute(tool_call, gated=gated)
        return super().execute(tool_call, gated=gated)


#: The ``API`` keywords that are no setting of the LLM interface it builds.
_NOT_LLM_SETTINGS = frozenset(inspect.signature(API.__init__).parameters) - {
    "api_key",
    "temperature",
    "max_tokens",
}


class ReasoningReactAgent(ReactAgent):
    """
    ReAct agent with integrated structured reasoning.

    Adds a ``reason`` tool to the agent's view of the registry (the caller's
    registry is not changed). A call of it runs a reasoning solve on its
    ``problem`` argument and its text is the observation. A blank ``problem`` is
    refused; the task is never put in its place. The solve takes the agent's
    interface (else one built from ``reasoning_model`` or ``config.model`` and the
    LLM keywords), its event log and its ``RunContext``. A solve that does not end
    ``ok`` is a failed tool call; a cancel or a spent shared budget ends the run at the
    next step. A caller's own tool named ``reason`` wins: it is run like any
    tool and no reasoning tool is added (one WARNING).

    Usage::

        from fsm_llm.agents import ReasoningReactAgent, ToolRegistry

        registry = ToolRegistry()
        registry.register_function(search, name="search", description="Search")
        agent = ReasoningReactAgent(tools=registry)
        result = agent.run("Analyze: is 97 prime?")
    """

    def __init__(
        self,
        tools: ToolRegistry,
        config: AgentConfig | None = None,
        hitl: HumanInTheLoop | None = None,
        reasoning_model: str | None = None,
        registry: ExecutableRegistry | None = None,
        **api_kwargs: Any,
    ) -> None:
        """
        Initialize a ReasoningReactAgent.

        :param tools: Tool registry (``reason`` is added to the agent's view of it)
        :param config: Agent configuration
        :param hitl: Optional HITL manager
        :param reasoning_model: Model of the solve (defaults to config.model)
        :param registry: Registry that serves ``reasoning.solve`` (default: one built on
            the first call from the registered executable sources)
        :param api_kwargs: Additional kwargs of ``ReactAgent`` and ``fsm_llm.API``
        """
        name = ReasoningIntegrationKeys.REASONING_TOOL_NAME
        # DECISION plan-2026-09-29T103145-06a5ec0a/D-046: do NOT copy the
        # caller's tools into a plain ToolRegistry (drops a Caching/Retrying
        # subclass's execute) and do NOT intercept a user's own `reason` tool.
        # REACT-05: a user tool named `reason` wins. The agent keeps it, runs
        # it like any tool, and registers no reasoning tool.
        if name in tools:
            logger.warning(
                f"ReasoningReactAgent: the registry already has a tool named "
                f"'{name}'; keeping it, structured reasoning is off"
            )
            view = tools
        else:
            view = _ReasonToolRegistry(tools)
            view.register_function(
                self._reason,
                name=name,
                description=(
                    "Use structured reasoning to analyze a complex problem. "
                    "Provide the problem statement as 'problem' parameter. "
                    "Use this when the task requires deep analytical, "
                    "deductive, or critical thinking."
                ),
                # DECISION plan-2026-12-08T081741-86494fb1/D-010
                # `problem` is optional with an empty default, so the graph passes what the model
                # wrote or "". Do NOT list it as required: a graph fills the one required string
                # parameter with the task when the model gave no input, and the engine would reason
                # on a text nobody chose. `_reason` refuses the blank.
                parameter_schema={
                    "properties": {
                        "problem": {
                            "type": "string",
                            "description": "The problem to reason about (must not be blank)",
                            "default": "",
                        },
                    },
                    "required": [],
                },
            )

        super().__init__(view, config=config, hitl=hitl, **api_kwargs)

        self._solve_context = self._context_of_a_solve(reasoning_model)
        self._registry = registry

    def _context_of_a_solve(self, reasoning_model: str | None) -> RunContext:
        """The context every ``reason`` call runs under: the agent's own (one cancel stops the
        inner solve too and a shared ledger counts its steps, plan 7efd5cb4 D-009) with the
        interface and event log of the agent."""
        llm = self._api_kwargs.get("llm_interface")
        if llm is None:
            settings = {
                key: value
                for key, value in self._api_kwargs.items()
                if key not in _NOT_LLM_SETTINGS
            }
            llm = LiteLLMInterface(
                model=resolve_model(reasoning_model or self.config.model), **settings
            )
        base = self._context or RunContext()
        return dataclasses.replace(
            base,
            llm_interface=llm,
            llm_factory=None,
            event_log=self._api_kwargs.get("event_log") or base.event_log,
        )

    @property
    def _agent_type(self) -> str:
        return "reasoning_react"

    def _solve(self, problem: str) -> RunResult:
        """The solve of one ``reason`` call: ``reasoning.solve`` by name, run under the context."""
        registry = self._registry
        if registry is None:
            registry = ExecutableRegistry()
            registry.load_sources()
            self._registry = registry
        solve_id = ReasoningIntegrationKeys.SOLVE_EXECUTABLE_ID
        try:
            executable = registry.get(solve_id)
        except Exception as error:
            # the class name only: the text of a registry error may name a path
            logger.warning(
                f"ReasoningReactAgent: the registry has no {solve_id!r} "
                f"({type(error).__name__}); install the reasoning source or pass registry="
            )
            raise ToolExecutionError(
                f"{solve_id} is not available", tool_name="reason"
            ) from error
        return executable.run({"problem": problem}, context=self._solve_context)

    def _reason(self, problem: str = "") -> str:
        """The ``reason`` tool. No per-run state: concurrent runs share this method."""
        text = "" if problem is None else str(problem)
        if not text.strip():
            raise ToolArgumentError(
                "reason needs a non-blank 'problem'", tool_name="reason"
            )
        # an error here is a failed tool call; a stop of the context is raised by the next
        # step's own cancel and budget check
        result = self._solve(text)
        if result.answer is None:
            reason = result.reason.value if result.reason else None
            raise ToolExecutionError(
                f"reasoning did not finish: {result.status.value}/{reason}",
                tool_name="reason",
            )
        kinds = result.detail.get("reasoning_trace", {}).get(
            "reasoning_types_used", ["unknown"]
        )
        return f"Structured reasoning result (type={kinds}): {result.answer}"
