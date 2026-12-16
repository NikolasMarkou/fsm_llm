"""
Exception hierarchy for the agents package.
"""

from __future__ import annotations

from fsm_llm.core.definitions import AgentError


class BudgetExhaustedError(AgentError):
    """Agent exceeded its iteration/token/time budget."""

    def __init__(self, budget_type: str, limit: int | float, detail: str = ""):
        suffix = f" ({detail})" if detail else ""
        super().__init__(
            f"Agent budget exhausted: {budget_type} limit ({limit}) reached{suffix}"
        )
        self.budget_type = budget_type
        self.limit = limit


class AgentTimeoutError(AgentError):
    """Agent exceeded its time budget."""

    def __init__(self, timeout_seconds: float):
        super().__init__(f"Agent timed out after {timeout_seconds:.1f} seconds")
        self.timeout_seconds = timeout_seconds
