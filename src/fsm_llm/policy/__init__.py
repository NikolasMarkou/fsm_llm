"""
The policy layer: who may approve a tool call and what happens when nobody does.

A layer package: it imports the kernel, ``core`` and the tool layer
(``fsm_llm.tools``) and nothing above. ``fsm_llm.agents`` re-exports the public
names. The engine, not this package and not an agent, holds the approval grant that
gates a tool run (``engine/api/primitive_approval.py``).

This ``__init__`` is the one import surface of the package (a static ``__all__``);
a private name is imported from the module that defines it.
"""

from __future__ import annotations

from .approval import (
    ApprovalCallback,
    ApprovalDeniedError,
    ApprovalPolicy,
    ApprovalRequest,
)
from .hitl import EscalationCallback, HumanInTheLoop

__all__ = [
    "ApprovalCallback",
    "ApprovalDeniedError",
    "ApprovalPolicy",
    "ApprovalRequest",
    "EscalationCallback",
    "HumanInTheLoop",
]
