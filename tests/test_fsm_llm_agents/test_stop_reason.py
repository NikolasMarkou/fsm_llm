"""The 0.16 adoption in agents: StopReason is an Enum and labels the status of the engine."""

from __future__ import annotations

import pytest

from fsm_llm.agents.constants import StopReason
from fsm_llm.agents.outcome import stop_reason_of
from fsm_llm.agents.remote import RemoteAgentTool
from fsm_llm.core.codes import Status


class TestStopReasonIsAnEnum:
    def test_from_string_refuses_unknown_values(self):
        with pytest.raises(ValueError, match="stop_reason"):
            StopReason.from_string("brand_new")


class TestTheLabelOfAVerdict:
    @pytest.mark.parametrize(
        ("status", "context", "cut", "label"),
        [
            ("ok", {}, {}, "answered"),
            ("ok", {"worker_results": [{"success": True}]}, {}, "evidence"),
            ("ok", {}, {"fields": ["reflection"]}, "answered"),
            ("aborted", {"max_iterations_reached": True}, {}, "max_iterations"),
            ("failed", {"forced_stop_reason": "stalled"}, {"reply": True}, "stalled"),
            ("failed", {"forced_stop_reason": "no_result"}, {}, "no_result"),
            (
                "failed",
                {"forced_stop_reason": "no_result"},
                {"reply": True},
                "truncated",
            ),
            ("failed", {}, {"fields": ["proposition"]}, "truncated"),
            ("failed", {"step_results": [{}]}, {"fields": ["x"]}, "no_result"),
            ("failed", {}, {}, "no_result"),
        ],
    )
    def test_it_follows_the_status_the_recorded_stop_and_the_cut(
        self, status, context, cut, label
    ):
        assert stop_reason_of(Status(status), context, cut) == label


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
