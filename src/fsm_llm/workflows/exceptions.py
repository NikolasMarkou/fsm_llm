"""
Custom exceptions for the FSM-LLM Workflow System.

``Cls(message, *, workflow_id=None, details=None)``: the message comes first and a given id
is kept as an attribute and prefixed to the text.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.core.definitions import FSMError


class WorkflowError(FSMError):
    """Base exception for all workflow-related errors."""


class WorkflowDefinitionError(WorkflowError):
    """Error in workflow definition structure or content."""

    def __init__(
        self,
        message: str,
        *,
        workflow_id: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        self.workflow_id = workflow_id
        text = (
            message if workflow_id is None else f"Workflow '{workflow_id}': {message}"
        )
        super().__init__(text, details)
