"""Constants of the policy layer: what the HITL manager reads."""

from __future__ import annotations


class Defaults:
    """Default configuration values of the policy layer."""

    # Escalate to a human when an agent's confidence falls below this.
    CONFIDENCE_THRESHOLD = 0.3


class LogMessages:
    """Log message templates of the policy layer."""

    APPROVAL_REQUESTED = "Requesting approval for: {action}"
    APPROVAL_RESULT = "Approval {result} for: {action}"
    ESCALATION = "Escalating to human: {reason}"
