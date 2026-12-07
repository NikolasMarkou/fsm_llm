"""
ReflexionAgent: ReAct with evaluation, verbal self-critique, and episodic memory.

Think -> Act -> Evaluate -> Reflect (if failed) -> Think (loop)
                          -> Conclude (if passed)

The loop is the pattern file ``patterns/reflexion.json``, a GRAPH template (plan b6b24aef step 5: no
handler, no callable; the evaluation is the model's own ``evaluate`` state), run by ``PatternAgent``.
This class keeps the constructor and the run-output keys.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.core.definitions import AgentError
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry, require_int_limit

from .definitions import AgentConfig
from .pattern_agent import PatternAgent


class ReflexionAgent(PatternAgent):
    """
    Reflexion agent that evaluates and self-critiques its own outputs.

    Combines the ReAct tool-use loop with an evaluation gate and episodic
    memory. If evaluation fails, the agent reflects, stores lessons in
    episodic memory, and retries with an improved strategy.

    ``config.max_iterations=N`` gives a run that never passes 1, 1, 2, 3, 4
    think turns for N = 1..5 (not N: a cycle is four transitions against the
    three per unit of N of the ``N * 3`` step ceiling), so N = 2 never reflects;
    use N >= 3 for at least one reflection (D-012 of plan bae35b90).

    Usage::

        agent = ReflexionAgent(tools=registry, max_reflections=3)
        result = agent.run("What year was the Eiffel Tower built?")
        print(result.answer)
    """

    # Run outputs caller context may not seed (D-052 of plan 06a5ec0a).
    _run_output_keys = frozenset(
        {
            ContextKeys.EVALUATION_PASSED,
            ContextKeys.EVALUATION_SCORE,
            ContextKeys.EVALUATION_FEEDBACK,
            ContextKeys.REFLECTION,
            ContextKeys.LESSONS,
            ContextKeys.EPISODIC_MEMORY,
            ContextKeys.REFLECTION_COUNT,
        }
    )

    def __init__(
        self,
        tools: ToolRegistry,
        config: AgentConfig | None = None,
        max_reflections: int = Defaults.MAX_REFLECTIONS,
        hitl: HumanInTheLoop | None = None,
        **api_kwargs: Any,
    ) -> None:
        """
        Initialize a Reflexion agent.

        :param tools: Tool registry with registered tools
        :param config: Agent configuration (defaults to AgentConfig())
        :param max_reflections: Maximum reflect->think cycles before forcing
            conclude (minimum 1; a smaller value raises ``AgentError``)
        :param hitl: Optional HITL manager for approval gates
        :param api_kwargs: Additional kwargs passed to fsm_llm.API (``evaluation_fn`` is refused)
        """
        # Plan b6b24aef D-002 (the `# DECISION` anchor token is placed at the plan close, as in its other steps):
        # `evaluation_fn` was removed (a graph holds no callable; the evaluation is the model's own
        # `evaluate` state). A removed keyword that **api_kwargs could swallow is REFUSED by name, never
        # dropped: it used to be a parameter, so a caller who still passes it must be told. Do NOT take
        # it back as an optional callable and do NOT ignore it. BREAKING in CHANGELOG.md.
        if "evaluation_fn" in api_kwargs:
            raise AgentError(
                "ReflexionAgent(evaluation_fn=) was removed: the evaluation is the model's own "
                "evaluate state of the graph (a graph holds no callable). Put the judgement into the "
                "task text or a tool the agent can call"
            )
        self._require_tools(tools)
        # DECISION plan-2026-11-06T093029-0068b055/D-008
        # Refuse, never clamp: the cap check runs when reflect exits, after one
        # reflection is written, so 0 and -1 used to behave exactly like 1.
        # Do NOT turn this into `max(1, max_reflections)` (Debate did, until 12.8)
        # and do NOT "honour" 0 by changing the FSM. See decisions.md D-008.
        max_reflections = require_int_limit(
            "max_reflections", max_reflections, minimum=1
        )
        from .pattern_files import load_envelope  # lazy: reads the file

        super().__init__(
            load_envelope("reflexion"),
            tools=tools,
            config=config,
            hitl=hitl,
            options={"max_reflections": max_reflections},
            **api_kwargs,
        )
        self.max_reflections = max_reflections
