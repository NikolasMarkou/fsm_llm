"""The 0.16 adoption in agents: StopReason is an Enum and maps to a core status.

Plan ace7a8c8 step 10, decision D-046; the result half moved to ``RunResult`` with plan f2de25c6 (step 6, D-040:
``RunResult`` is gone, a run returns ``RunResult`` and keeps the stop reason in ``detail``). The truth table
below is the OLD one, as literals: success only for ``answered`` and ``evidence``.
"""

from __future__ import annotations

import pytest

from fsm_llm.agents.constants import StopReason
from fsm_llm.agents.remote import RemoteAgentTool
from fsm_llm.core.codes import Reason, Status, status_of_stop_reason

# (member name, wire string, old success)
OLD_TABLE = [
    ("ANSWERED", "answered", True),
    ("EVIDENCE", "evidence", True),
    ("MAX_ITERATIONS", "max_iterations", False),
    ("FORCED_PASS", "forced_pass", False),
    ("STALLED", "stalled", False),
    ("VERIFICATION_FAILED", "verification_failed", False),
    ("NO_RESULT", "no_result", False),
    ("GATE_FAILED", "gate_failed", False),
    ("ENDED", "ended", False),
    ("TRUNCATED", "truncated", False),
]
OLD_FORCED = {
    "max_iterations",
    "forced_pass",
    "stalled",
    "gate_failed",
    "ended",
    "truncated",
}


class TestStopReasonIsAnEnum:
    def test_from_string_refuses_unknown_values(self):
        with pytest.raises(ValueError, match="stop_reason"):
            StopReason.from_string("brand_new")


class TestSuccessIsDerivedFromStatus:
    def test_the_budget_stop_carries_the_budget_reason(self):
        status, reason = status_of_stop_reason(StopReason.MAX_ITERATIONS)
        assert status is Status.ABORTED
        assert reason is Reason.BUDGET_SPENT

    def test_an_unknown_stop_reason_is_refused(self):
        with pytest.raises(ValueError):
            status_of_stop_reason("brand_new")


class TestAPeerStopReasonStaysText:
    """A peer over A2A may send a stop_reason this version has never seen."""

    @staticmethod
    def _tool() -> RemoteAgentTool:
        return RemoteAgentTool(url="http://agent.test", name="peer", description="d")

    def test_a_successful_peer_is_ok_and_a_missing_flag_counts_as_success(self):
        ok = self._tool()._run_result(
            {"answer": "x", "success": True, "stop_reason": "from_the_future"}
        )
        assert ok.status is Status.OK
        assert ok.detail["stop_reason"] == "from_the_future"
        assert self._tool()._run_result({"answer": "x"}).status is Status.OK

    def test_an_unknown_stop_reason_does_not_stop_the_answer(self):
        tool = self._tool()
        body = {"answer": "x", "success": True, "stop_reason": "from_the_future"}
        assert tool._answer(body) == "x"

    def test_a_null_answer_is_empty_text_not_the_word_none(self):
        tool = self._tool()
        run = tool._run_result({"answer": None, "success": True})
        assert (run.status, run.answer) == (Status.OK, "")
        assert tool._answer({"answer": None}) == ""


class TestTheServerKeepsTheWireString:
    """An A2A server answers with the plain wire string of a StopReason member, read from the ``RunResult`` an
    ``Agent`` returns (its stop reason, iterations and tools are ``detail`` keys)."""
