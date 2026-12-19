from __future__ import annotations

"""Tests for the degenerate-completion guard (DECISION
plan_2026-05-30_26c9510a/D-001 [STALE]) — a run with neither an answer key nor a tool
call must report success=False instead of leaking planner prose."""

from fsm_llm.agents.constants import ContextKeys
from tests.agent_reads import run_outcome, trace_of

_trace = trace_of


class TestPlannerExecutionEvidence:
    """Planner mode (DECISION plan_2026-05-31_cb91a9d5/D-001 [STALE]): when
    execution_evidence_keys is supplied, success requires REAL execution
    evidence — an answer key and/or a `delegate` control-action ToolCall are
    NOT sufficient. Covers orchestrator/rewoo/plan_execute B6 filler-success."""

    def test_rewoo_empty_evidence_is_not_real(self):
        ctx = {ContextKeys.FINAL_ANSWER: "synthesized prose", ContextKeys.EVIDENCE: {}}
        assert run_outcome(ctx, _trace(), None, [ContextKeys.EVIDENCE])[0] is False

    def test_rewoo_nonempty_evidence_is_real(self):
        ctx = {ContextKeys.EVIDENCE: {"E1": "17*23 = 391"}}
        assert run_outcome(ctx, _trace(), None, [ContextKeys.EVIDENCE])[0]
