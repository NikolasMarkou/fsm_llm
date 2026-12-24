"""Constants of the policy layer: what the HITL manager reads."""

from __future__ import annotations


class LogMessages:
    """Log message templates of the policy layer."""

    APPROVAL_REQUESTED = "Requesting approval for: {action}"
    APPROVAL_RESULT = "Approval {result} for: {action}"
