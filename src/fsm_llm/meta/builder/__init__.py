"""MetaBuilderAgent: builds an FSM, workflow or agent artifact from a description.

The agent drives the meta-builder FSM on a core ``API``: every model call is core's. The
conversation is the one source of session state (the FSM state and the context). Python keeps
only what an FSM cannot express: the keyword hint written before each turn, the handlers that
write the build request and judge each build reply, the send counter and the canned texts.

A patch aims at the module that performs the lookup (``fsm_llm.meta.builder.handlers.API``),
never at this package.
"""

from __future__ import annotations

from fsm_llm.meta.definitions import MetaBuilderConfig

from .agent import MetaBuilderAgent

__all__ = ["MetaBuilderAgent", "MetaBuilderConfig"]
