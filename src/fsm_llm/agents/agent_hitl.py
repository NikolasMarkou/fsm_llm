"""The HITL side of ``Agent`` (``HitlGateMixin``): when a run needs approval and what is refused (a
mixin so that ``agent.py`` stays under its size ceiling).

``_hitl_active`` selects the ``approval`` variant of a graph pattern; the two refusals keep a
flagged tool out of a run nobody can decide on. The ask and the grant are the ENGINE's, once,
inside the ``call`` form (``engine/api/primitive_approval.py``, ``API(approver=)``): an agent holds
no grant and writes no approval key. This is a security boundary: read the comments below
before editing.
"""

from __future__ import annotations

from fsm_llm.agents.tools import flagged_tool_names
from fsm_llm.core.definitions import AgentError
from fsm_llm.logging import logger
from fsm_llm.policy import HumanInTheLoop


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

        For the files with an HITL path (``react``, ``reflexion``, ``reasoning_react``). Call it in
        ``__init__`` after ``self.tools`` and ``self.hitl`` are set and at the
        start of ``run()``/``arun()`` (a registry can gain a flagged tool
        after construction). Raises when ``self.tools`` holds a
        ``requires_approval`` tool and ``self.hitl`` is ``None`` or has neither
        an approval callback nor a policy. With a policy and no callback it
        only WARNS: the policy owns the decision, and a call it gates raises
        ``ApprovalDeniedError``. No-op without a flagged tool.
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

        For the files with no HITL path (``rewoo``, ``plan_execute``, ``parallel_react``,
        ``native_fc``). Call it in ``__init__`` after ``self.tools`` is set and at
        the start of ``run()``, before any LLM call: a registry can gain a
        flagged tool after construction. No-op without a registry.
        """
        # Fail closed, never a warning, and keep the run() re-check: these patterns run tools with no approval gate, so a flagged tool would run unapproved.
        flagged = flagged_tool_names(getattr(self, "tools", None))
        if flagged:
            raise AgentError(
                f"{type(self).__name__} has no human-in-the-loop approval, but "
                f"tools {flagged} have requires_approval=True. Use the react or "
                f"reflexion pattern with a HumanInTheLoop, "
                f"or register these tools without requires_approval."
            )
