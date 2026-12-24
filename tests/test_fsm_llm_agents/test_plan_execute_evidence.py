from __future__ import annotations

"""Regression tests for the plan_execute honesty hole.

The plan_execute step tracker appends entries to ``step_results`` that carry a
``success`` flag, so they hit the ``has_execution_evidence`` "list of dicts all
carrying success" branch (``agents/outcome.py``). Before the fix, ``success`` was
``not step_failed`` and ``step_failed`` defaults False, so a weak model that
NARRATES a step (zero tool calls) produced an all-``success=True`` entry and the
guard reported ``success=True`` on filler. The fix ties the per-entry flag to a
REAL tool execution via ``ContextKeys.TOOL_STATUS == "success"`` (written by
``StepTools.execute_tool`` only when a tool genuinely ran)."""


from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.outcome import completion_is_real
from tests.agent_reads import trace_of


def _trace():
    return trace_of()


class TestPlanExecuteEvidenceGuard:
    """End-to-end through completion_is_real: a narrated-only run must report
    success=False; a real-tool run must report evidence True."""

    def test_none_mode_unchanged(self):
        # Regression: execution_evidence_keys=None keeps the original
        # has_answer_key-OR-tools_executed behavior (answer keys are the
        # pattern's extra_answer_keys; final_answer is none, D-046).
        assert completion_is_real({}, _trace(), None) is False
        assert completion_is_real(
            {ContextKeys.DRAFT_OUTPUT: "answer"}, _trace(), [ContextKeys.DRAFT_OUTPUT]
        )
