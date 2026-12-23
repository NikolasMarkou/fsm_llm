"""MetaBuilderAgent: builds an FSM, workflow or agent artifact from a description.

The engine runs the meta-builder document on a core ``API``: every model call and every step is
core's. The conversation is the one source of session state (the FSM state and the context).
Python keeps only what a document cannot express: the keyword hint written before each turn, the
two primitives that write the build request and judge each build reply, the send counter and the
canned texts.

A patch aims at the module that performs the lookup (``fsm_llm.meta.builder.primitives.API``),
never at this package.
"""

from __future__ import annotations

from fsm_llm.meta.definitions import MetaBuilderConfig

from .agent import MetaBuilderAgent

__all__ = ["MetaBuilderAgent", "MetaBuilderConfig"]
