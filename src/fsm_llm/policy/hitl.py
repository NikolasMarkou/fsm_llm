"""
Human-in-the-Loop (HITL) manager of the policy layer.

``HumanInTheLoop`` says whether a tool call needs approval, asks the host's
approver and escalates. It holds no grant and stores no answer: a grant bound to
one call is made by the engine. This module knows nothing about an agent run.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fsm_llm.constants import has_internal_prefix, is_forbidden_context_entry
from fsm_llm.core.codes import Reason
from fsm_llm.core.tool_observer import begin_approval, end_approval
from fsm_llm.logging import logger
from fsm_llm.tools import (
    ToolCall,
    ToolTimedOut,
    call_with_timeout,
    check_timeout,
    redact_secret_entries,
)

from .approval import (
    ApprovalCallback,
    ApprovalDeniedError,
    ApprovalPolicy,
    ApprovalRequest,
)
from .constants import Defaults, LogMessages

EscalationCallback = Callable[[str, dict[str, Any]], None]


class HumanInTheLoop:
    """The approval and escalation manager a host gives an agent or an ``API``.

    ``True`` is the only yes: ``request_approval`` returns the callback's answer
    as given, so a gating caller compares with ``is True``.

    Usage::

        hitl = HumanInTheLoop(
            approval_policy=lambda call, ctx: call.tool_name in ["send_email"],
            approval_callback=my_approval_handler,
            confidence_threshold=0.3,
        )
        agent = create_agent("react", registry, hitl=hitl)
    """

    def __init__(
        self,
        approval_policy: ApprovalPolicy | None = None,
        approval_callback: ApprovalCallback | None = None,
        on_escalation: EscalationCallback | None = None,
        confidence_threshold: float = Defaults.CONFIDENCE_THRESHOLD,
        approval_timeout: float | None = None,
    ) -> None:
        """
        :param approval_policy: ``(tool_call, context) -> bool``: True when the call
            needs approval.
        :param approval_callback: Asks a human. Receives an ``ApprovalRequest`` and
            returns True if approved, or ``Reason.AWAITING_APPROVAL`` while the
            answer is pending (asked again later).
        :param on_escalation: Called with ``(reason, context)`` on an escalation.
        :param confidence_threshold: Escalate if agent confidence falls below this.
        :param approval_timeout: Seconds to wait for the callback; ``None`` is no
            limit. Past it the call is treated as denied. A value that is not a
            finite number in ``(0, Defaults.MAX_TOOL_TIMEOUT_S]`` raises
            ``ToolExecutionError`` here, at construction.
        """
        if approval_timeout is not None:
            check_timeout("approval_callback", approval_timeout)
        self._approval_policy = approval_policy
        self._approval_timeout = approval_timeout
        self._approval_callback = approval_callback
        self._on_escalation = on_escalation
        self.confidence_threshold = confidence_threshold

    def requires_approval(self, tool_call: ToolCall, context: dict[str, Any]) -> bool:
        """The policy's answer for this call; False with no policy.

        It does not read the tool's ``requires_approval`` flag: the caller
        combines the two.
        """
        if self._approval_policy is None:
            return False
        return self._approval_policy(tool_call, context)

    def request_approval(
        self,
        tool_call: ToolCall,
        context: dict[str, Any],
    ) -> bool | Reason:
        """Ask the approval callback and return its answer as given.

        True is approved; a timeout returns False. A callback that answers
        ``Reason.AWAITING_APPROVAL`` (that member itself, not its string) says
        the decision is PENDING: the member is returned and recorded as
        ``pending``; it is no yes (the engine asks again at a later entry).
        Raises ``ApprovalDeniedError`` if no callback is set; an exception of
        the callback is re-raised unchanged.
        """
        logger.info(
            LogMessages.APPROVAL_REQUESTED.format(
                action=f"{tool_call.tool_name}"
                f"({redact_secret_entries(tool_call.parameters)})"
            )
        )

        callback = self._approval_callback
        # The ask is evidence only: `approval/request` before the callback, `approval/outcome` after, best effort; never read an event back into a decision.
        handle = begin_approval(
            tool_call.tool_name, tool_call.parameters, has_callback=callback is not None
        )
        if callback is None:
            end_approval(handle, approved=False, reason="no_callback")
            raise ApprovalDeniedError(
                "No approval callback configured; cannot request approval"
            )

        # `parameters` stays raw: the approver must see the exact call, so never redact it; the context summary drops or redacts secret-looking entries.
        request = ApprovalRequest(
            tool_name=tool_call.tool_name,
            parameters=tool_call.parameters,
            reasoning=tool_call.reasoning,
            call_digest=getattr(tool_call, "call_digest", None),
            conversation_id=getattr(tool_call, "conversation_id", None),
            # This summary reaches a human-facing callback: never re-inline `k.startswith("_")` (it misses the other internal prefixes and is case-sensitive).
            context_summary=redact_secret_entries(
                {
                    k: v
                    for k, v in context.items()
                    if not has_internal_prefix(k)
                    and k != "observations"
                    and not is_forbidden_context_entry(k, v)
                }
            ),
        )

        reason = None
        try:
            if self._approval_timeout is None:
                approved = callback(request)
            else:
                # The callback runs as a timed tool does: in a copy of the caller's
                # context variables, its exception (SystemExit too) raised here, a
                # late one logged, a bad timeout refused.
                try:
                    approved = call_with_timeout(
                        lambda: callback(request),
                        "approval_callback",
                        self._approval_timeout,
                    )
                except ToolTimedOut:
                    logger.warning(
                        f"Approval timed out after {self._approval_timeout}s, "
                        "treating as denied"
                    )
                    approved = False
                    reason = "timeout"
        except BaseException as exc:
            end_approval(
                handle, approved=False, reason="error", error_type=type(exc).__name__
            )
            raise
        pending = approved is Reason.AWAITING_APPROVAL
        reason = reason or (
            "approved" if approved is True else "pending" if pending else "denied"
        )
        end_approval(handle, approved=approved is True, reason=reason)

        logger.info(
            LogMessages.APPROVAL_RESULT.format(
                result="PENDING" if pending else "APPROVED" if approved else "DENIED",
                action=f"{tool_call.tool_name}",
            )
        )

        return approved

    def escalate(self, reason: str, context: dict[str, Any]) -> None:
        """Escalate to a human with a reason and context."""
        logger.info(LogMessages.ESCALATION.format(reason=reason))

        if self._on_escalation is not None:
            self._on_escalation(reason, context)

    def should_escalate_on_confidence(self, confidence: float) -> bool:
        """Check if confidence is low enough to warrant escalation."""
        return confidence < self.confidence_threshold

    @property
    def has_approval_policy(self) -> bool:
        """Whether an approval policy is configured."""
        return self._approval_policy is not None

    @property
    def has_approval_callback(self) -> bool:
        """Whether an approval callback is configured."""
        return self._approval_callback is not None
