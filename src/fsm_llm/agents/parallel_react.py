"""
ParallelReactAgent: a ReAct variant that dispatches MULTIPLE tool calls per step, concurrently.

The stock :class:`ReactAgent` loop is one tool per turn (think selects a single ``tool_name``, act runs
it). When a task needs several independent lookups (search three sources, fetch two files), that
serializes avoidable latency. The machine is the graph template ``patterns/parallel_react.json`` run by
``PatternAgent``: ``think`` extracts a *list* of tool calls, ``select`` keeps the calls to tools of the
run, ``act`` is a ``parallel`` state that applies the agent's own tools, one branch per call, and
``record`` applies the private tool ``parallel_react_record`` (``parallel_react_steps``) to the entries it
joined. No handler is bound and no thread pool is owned: the fan-out is the engine's (``aoffload_all``).
Tools must be thread-safe to benefit (the same requirement as any concurrent dispatch). No HITL: a
registry holding a tool that ``requires_approval`` is refused.

Example::

    from fsm_llm.agents import AgentConfig, ToolRegistry
    from fsm_llm.agents.parallel_react import ParallelReactAgent

    agent = ParallelReactAgent(tools=registry, config=AgentConfig(model=model),
                               max_parallel=4)
    result = agent.run("Compare the weather in Paris, Tokyo and Cairo.")
"""

from __future__ import annotations

from typing import Any, ClassVar

from fsm_llm.agents.base import reject_misplaced_kwargs
from fsm_llm.core.definitions import AgentError
from fsm_llm.tools import ToolRegistry, require_int_limit

from .definitions import AgentConfig
from .pattern_agent import PatternAgent
from .pattern_inputs import PATTERN_RUN_OUTPUTS


class ParallelReactAgent(PatternAgent):
    """ReAct agent that dispatches multiple tool calls per step concurrently."""

    tools: ToolRegistry  # a ParallelReact agent always has tools

    # Run outputs caller context may not seed (D-052 of plan 06a5ec0a):
    # `tool_calls` is the list `select` reads, and a seeded value is a set key
    # (skip-if-set), so the think extraction would be skipped and the caller's
    # calls would run with no model choice, also through AgentServer.
    _run_output_keys: ClassVar[frozenset[str]] = PATTERN_RUN_OUTPUTS["parallel_react"]

    def __init__(
        self,
        tools: ToolRegistry,
        config: AgentConfig | None = None,
        max_parallel: int = 4,
        **api_kwargs: Any,
    ) -> None:
        from .pattern_files import load_envelope  # lazy: reads the file

        # `hitl=` is named to the base class here (it takes one), so its denylist would not see it: a
        # TypeError at construction, as for every pattern with no approval step
        if api_kwargs.get("hitl") is not None:
            reject_misplaced_kwargs(type(self).__name__, {"hitl": api_kwargs["hitl"]})
        envelope = load_envelope("parallel_react")
        max_parallel = require_int_limit("max_parallel", max_parallel, minimum=1)
        # the ceiling is the file's own (its option bound): refused here, never clamped
        ceiling = envelope.body.options_schema.properties["max_parallel"].maximum
        if ceiling is not None and max_parallel > ceiling:
            raise AgentError(
                f"max_parallel must be an int from 1 to {int(ceiling)}, got {max_parallel}"
            )
        super().__init__(
            envelope,
            tools=tools,
            config=config,
            options={"max_parallel": max_parallel},
            **api_kwargs,
        )
        self.max_parallel = max_parallel
