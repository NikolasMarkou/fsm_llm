"""
Custom exceptions for the FSM-LLM Workflow builder.

``Cls(message, details=None)``: the message comes first (the ``FSMError`` constructor).
"""

from __future__ import annotations

from fsm_llm.core.definitions import FSMError


class WorkflowError(FSMError):
    """Base exception for all workflow-related errors."""


class WorkflowDefinitionError(WorkflowError):
    """Error in workflow definition structure or content."""
