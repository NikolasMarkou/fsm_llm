"""Handler priorities and registration names of the agent handlers."""

from __future__ import annotations


class HandlerPriorities:
    """Explicit priorities for agent handler execution order.

    Lower numbers execute first.  When multiple handlers share the same
    timing hook (e.g. PRE_TRANSITION), priority determines their order.
    """

    END_CONVERSATION = 200  # Finalize trace on conversation end
    ERROR = 200  # Log errors


class HandlerNames:
    """Handler names for registration."""

    ERROR = "AgentError"

    # Pattern-specific handlers
    CONTEXT_COMPACTOR = "AgentContextCompactor"
    OBSERVATION_SUMMARIZER = "AgentObservationSummarizer"
