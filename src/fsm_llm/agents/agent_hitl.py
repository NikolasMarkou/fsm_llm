"""The HITL side of ``Agent`` (``HitlGateMixin``): when a run needs approval and what is refused (a pure move of
``agents/base/hitl_gate.py``, plan f2de25c6 step 7.2 D-015, as ``agent_verdict`` and ``agent_context`` were moved out of
``agent.py``, which has to stay under its size ceiling).

``_hitl_active`` selects the ``approval`` variant of a graph pattern; the two refusals keep a
flagged tool out of a run nobody can decide on. The ask and the grant are the ENGINE's, once,
inside the ``call`` form (``engine/api/primitive_approval.py``, ``API(approver=)``): an agent holds
no grant and writes no approval key. This is a security boundary: read the ``# DECISION`` anchors
below before editing.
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
        # DECISION plan-2026-09-24T091842-c1d5bfbc/D-005
        # React, Reflexion and ReasoningReact share ONE predicate. Do NOT
        # re-add a per-agent copy, and do NOT AND it with "some tool is
        # flagged": a policy may gate any tool.
        # DECISION plan-2026-09-29T103145-06a5ec0a/D-004
        # With a policy, the policy alone decides (unchanged). With a callback
        # and NO policy, requires_approval=True tools are the default policy:
        # active iff some registered tool is flagged. Do NOT go back to
        # "no policy means no gating" (the flag was a no-op, SEC-03), and do
        # NOT gate a policy-less run with no flagged tool (callback-only HITL
        # with no flagged tool must keep running). See decisions.md D-004.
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

        For the HITL patterns (ReAct, Reflexion, ReasoningReact). Call it in
        ``__init__`` after ``self.tools`` and ``self.hitl`` are set and at the
        start of ``run()``/``run_stream()`` (a registry can gain a flagged tool
        after construction). Raises when ``self.tools`` holds a
        ``requires_approval`` tool and ``self.hitl`` is ``None`` or has neither
        an approval callback nor a policy. With a policy and no callback it
        only WARNS: the policy owns the decision, and a call it gates raises
        ``ApprovalDeniedError``. No-op without a flagged tool.
        """
        # DECISION plan-2026-09-29T103145-06a5ec0a/D-052: fail closed, as D-005
        # does for the patterns without HITL. With `hitl=None` or an empty
        # HumanInTheLoop() a requires_approval tool ran unasked (a construction
        # WARNING only). Do NOT downgrade this back to a warning, and do NOT
        # raise when a policy is set: an explicit policy owns its decision
        # (D-004 never ANDs it with the flag).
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

        For patterns with no HITL path (REWOO, PlanExecute, ParallelReact,
        native_fc). Call it in ``__init__`` after ``self.tools`` is set and at
        the start of ``run()``, before any LLM call: a registry can gain a
        flagged tool after construction. No-op without a registry.
        """
        # DECISION plan-2026-09-29T103145-06a5ec0a/D-005: fail closed. Do NOT
        # downgrade this to a warning, and do NOT drop the run() re-check: these
        # patterns execute tools with no approval gate, so a flagged tool would
        # run unapproved. Lift it only when the pattern gains real HITL (Track B).
        flagged = flagged_tool_names(getattr(self, "tools", None))
        if flagged:
            raise AgentError(
                f"{type(self).__name__} has no human-in-the-loop approval, but "
                f"tools {flagged} have requires_approval=True. Use ReactAgent, "
                f"ReflexionAgent or ReasoningReactAgent with a HumanInTheLoop, "
                f"or register these tools without requires_approval."
            )
