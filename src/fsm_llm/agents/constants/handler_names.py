"""Handler priorities and registration names of the agent handlers."""

from __future__ import annotations


class HandlerPriorities:
    """Explicit priorities for agent handler execution order.

    Lower numbers execute first.  When multiple handlers share the same
    timing hook (e.g. PRE_TRANSITION), priority determines their order.
    """

    ITERATION_LIMITER = 50  # Budget check before transitions
    TOOL_EXECUTOR = 100  # Execute tool after approval + budget checks
    END_CONVERSATION = 200  # Finalize trace on conversation end
    ERROR = 200  # Log errors


class HandlerNames:
    """Handler names for registration."""

    TOOL_EXECUTOR = "AgentToolExecutor"
    ITERATION_LIMITER = "AgentIterationLimiter"
    THINK_FRESH_KEYS = "AgentThinkFreshKeys"
    FEEDBACK_CONSUMED = "AgentFeedbackConsumed"
    ERROR = "AgentError"

    # Pattern-specific handlers
    ADAPT_DECOMPOSE_TRACKER = "ADaPTAssessor"
    ADAPT_SUBTASK_EXECUTOR = "subtask_executor"
    CONTEXT_COMPACTOR = "AgentContextCompactor"
    OBSERVATION_SUMMARIZER = "AgentObservationSummarizer"
