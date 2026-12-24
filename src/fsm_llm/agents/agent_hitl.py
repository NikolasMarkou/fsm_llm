"""``HitlGateMixin``: when a run of ``Agent`` needs approval and what is refused.

The ask and the grant are the ENGINE's: an agent holds no grant and writes no
approval key. This is a security boundary: read the comments below before editing.
"""

from __future__ import annotations

from fsm_llm.agents.tools import flagged_tool_names
from fsm_llm.core.definitions import AgentError
from fsm_llm.logging import logger
from fsm_llm.policy import HumanInTheLoop


def approving_patterns() -> str:
    """The shipped patterns that ask an approval, as text: those with the approval variant."""
    from fsm_llm.agents.pattern_files import PATTERN_ORDER, load_envelope
    from fsm_llm.agents.pattern_inputs import APPROVAL_VARIANT

    names = [
        name
        for name in PATTERN_ORDER
        if APPROVAL_VARIANT in load_envelope(name).body.variants
    ]
    return ", ".join([*names, "reasoning_react"])


class HitlGateMixin:
    """The HITL side of ``Agent``: the predicate and the two refusals."""

    @property
    def _hitl_active(self) -> bool:
        # Single source of truth for "this run needs HITL approval gating": it
        # selects the ``approval`` variant of a graph, whose call states carry
        # ``approval_required``; the engine asks for them.
        # React, Reflexion and ReasoningReact share one predicate; no per-agent copy, and never AND it with "some tool is flagged" (a policy may gate any tool).
        # A policy decides alone; a callback with no policy gates the flagged tools only, and "no policy means no gating" (the flag was a no-op) must not come back.
        hitl: HumanInTheLoop | None = getattr(self, "hitl", None)
        if hitl is None:
            return False
        if hitl.has_approval_policy:
            return True
        return hitl.has_approval_callback and bool(
            flagged_tool_names(getattr(self, "tools", None))
        )

    def _refuse_unapprovable_flagged_tools(self) -> None:
        """Raise ``AgentError`` when flagged tools exist and nobody can decide on them.

        For the files with an HITL path. With a policy and no callback it only WARNS:
        the policy owns the decision. Called at construction and at every run start.
        """
        # Fail closed: a requires_approval tool with nobody to approve raises, never a warning; an explicit policy owns its decision and never raises here.
        flagged = flagged_tool_names(getattr(self, "tools", None))
        if not flagged:
            return
        hitl: HumanInTheLoop | None = getattr(self, "hitl", None)
        if hitl is None or not (hitl.has_approval_callback or hitl.has_approval_policy):
            raise AgentError(
                f"{type(self).__name__}: tools {flagged} have requires_approval="
                f"True but nobody can approve them. Pass "
                f"hitl=HumanInTheLoop(approval_callback=...), or register these "
                f"tools without requires_approval."
            )
        if not hitl.has_approval_callback:
            logger.warning(
                f"{type(self).__name__}: tools {flagged} have requires_approval="
                f"True and no HumanInTheLoop approval_callback is configured; "
                f"the approval policy decides, and a call it gates raises "
                f"ApprovalDeniedError"
            )

    def _refuse_flagged_tools(self) -> None:
        """Raise ``AgentError`` when ``self.tools`` holds a ``requires_approval`` tool.

        For the files with no HITL path. Called at construction and at every run start.
        """
        # Fail closed, never a warning, and keep the run() re-check: these patterns run tools with no approval gate, so a flagged tool would run unapproved.
        flagged = flagged_tool_names(getattr(self, "tools", None))
        if flagged:
            raise AgentError(
                f"{type(self).__name__} has no human-in-the-loop approval, but "
                f"tools {flagged} have requires_approval=True. Use a pattern that "
                f"asks one ({approving_patterns()}) with a HumanInTheLoop, "
                f"or register these tools without requires_approval."
            )
