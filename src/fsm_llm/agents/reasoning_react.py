"""
ReasoningReactAgent: the graph ``react`` with a ``reason`` tool.

``reason`` is a real tool that runs a structured reasoning solve (the executable ``reasoning.solve``),
so the agent decides when to use structured reasoning and when to use a regular tool. The loop, the
HITL boundary, the stream and the result are those of ``ReactAgent``; no handler is bound.
The solve is found by name in an ``ExecutableRegistry``: this module imports no
``fsm_llm.reasoning`` (the entry point ``fsm_llm.executable_sources`` names it).
"""

from __future__ import annotations

from typing import Any

from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry

from .definitions import AgentConfig
from .react import ReactAgent
from .reasoning_tool import ReasonToolMixin


class ReasoningReactAgent(ReasonToolMixin, ReactAgent):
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
        view = self._reason_view(tools)

        super().__init__(view, config=config, hitl=hitl, **api_kwargs)

        self._solve_context = self._context_of_a_solve(
            reasoning_model, self._api_kwargs.get("event_log")
        )
        self._registry = registry

    @property
    def _agent_type(self) -> str:
        return "reasoning_react"
