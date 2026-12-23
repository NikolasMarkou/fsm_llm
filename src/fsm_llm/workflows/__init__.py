"""
FSM-LLM Workflow System
=======================

A workflow is no engine of its own: ``Workflow`` collects steps and writes an FSM plus the
tools its states apply, and ``fsm_llm.API`` runs them.
"""

from __future__ import annotations

from .__version__ import __version__
from .builder import END, FAILED, Workflow
from .exceptions import WorkflowDefinitionError, WorkflowError

__author__ = "Nikolas Markou"

__all__ = [
    "END",
    "FAILED",
    "Workflow",
    "WorkflowDefinitionError",
    "WorkflowError",
    "__version__",
]
