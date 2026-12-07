"""The HANDLER react loop as a test subject (plan b6b24aef, step 5).

``react`` and ``reflexion`` are graph templates since step 5; the handler ReAct loop is the private base
``patterns/react_base.json`` (not listed, not launched), which the presets ``code-review``,
``data-extraction``, ``summarize``, ``verified_react`` and ``auto_memory`` extend and which
``ReasoningReactAgent`` shares. ``HandlerReactAgent`` is ``ReactAgent`` bound to that base, so a test of
what the handler loop does (its handlers, its HITL gate, its limiter, its context keys) can still
construct it, with the constructor, ``run`` and ``run_stream`` of ``ReactAgent`` unchanged. It is a test
class only: nothing in ``src`` names it, and a caller of ``fsm_llm`` gets the graph.

Interface contract: ``HandlerReactAgent(tools, config=None, hitl=None, use_classification=False,
**api_kwargs)`` as ``ReactAgent`` did before the swap; ``HandlerReactAgent._pattern == "react_base"``.
"""

from __future__ import annotations

from fsm_llm.agents.react import ReactAgent


class HandlerReactAgent(ReactAgent):
    """``ReactAgent`` over the private handler base."""

    _pattern = "react_base"
