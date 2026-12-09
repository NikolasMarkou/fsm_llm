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
from typing import Any

from fsm_llm import API, LiteLLMInterface
from fsm_llm.agents.constants import ReasoningIntegrationKeys
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.llm import resolve_model
from fsm_llm.logging import logger
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from fsm_llm.tools.errors import ToolArgumentError, ToolExecutionError

from .definitions import AgentConfig
from .react import ReactAgent
from .tool_registries import OverlayToolRegistry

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
        # REACT-05: a user tool named `reason` wins AT CONSTRUCTION. The agent keeps it, runs
        # it like any tool, and registers no reasoning tool. A `reason` tool the user registers
        # on the registry AFTER the agent was built is hidden behind the agent's own: the
        # overlay answers its own names first (D-052 of plan e2f26d0e), and that fails safe
        # (the user's tool, flagged or not, cannot be reached through the agent).
        if name in tools:
            logger.warning(
                f"ReasoningReactAgent: the registry already has a tool named "
                f"'{name}'; keeping it, structured reasoning is off"
            )
            view = tools
        else:
            view = OverlayToolRegistry(tools)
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
