"""The 0.16 adoption in agents: StopReason is an Enum and maps to a core status.

Plan ace7a8c8 step 10, decision D-046; the result half moved to ``RunResult`` with plan f2de25c6 (step 6, D-040:
``RunResult`` is gone, a run returns ``RunResult`` and keeps the stop reason in ``detail``). The truth table
below is the OLD one, as literals: success only for ``answered`` and ``evidence``.
"""

from __future__ import annotations

import json
from enum import Enum

import pytest
from pydantic import ValidationError

from fsm_llm.agents.constants import FORCED_STOP_REASONS, StopReason
from fsm_llm.agents.definitions import MetaBuilderResult
from fsm_llm.agents.remote import RemoteAgentTool
from fsm_llm.core.codes import Reason, Status, status_of_stop_reason
from fsm_llm.core.results import RunResult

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
    def test_a_str_enum_with_upper_members_and_snake_values(self):
        assert issubclass(StopReason, str) and issubclass(StopReason, Enum)
        assert [m.name for m in StopReason] == [n for n, _, _ in OLD_TABLE]

    def test_every_member_keeps_its_wire_string(self, subtests):
        for name, wire, _ok in OLD_TABLE:
            with subtests.test(name=name, wire=wire, _ok=_ok):
                member = StopReason[name]
                assert member.value == wire
                assert member == wire
                assert hash(member) == hash(wire)
                assert StopReason.from_string(wire) is member
                assert StopReason.from_string(member) is member

    def test_from_string_refuses_unknown_values(self):
        with pytest.raises(ValueError, match="stop_reason"):
            StopReason.from_string("brand_new")

    def test_forced_stop_reasons_is_the_old_set_and_left_the_class(self):
        assert set(FORCED_STOP_REASONS) == OLD_FORCED
        assert isinstance(FORCED_STOP_REASONS, frozenset)
        assert "FORCED" not in StopReason.__members__
        assert not hasattr(StopReason, "FORCED")
        assert "stalled" in FORCED_STOP_REASONS
        assert "answered" not in FORCED_STOP_REASONS


class TestSuccessIsDerivedFromStatus:
    def test_success_equals_status_ok_with_the_old_truth_table(self, subtests):
        for name, wire, old_success in OLD_TABLE:
            with subtests.test(name=name, wire=wire, old_success=old_success):
                status, reason = status_of_stop_reason(StopReason[name])
                run = RunResult(
                    status=status,
                    reason=reason,
                    detail={"stop_reason": StopReason[name].value},
                )
                assert run.success is old_success
                assert run.success == (run.status is Status.OK)
                assert (status, reason) == status_of_stop_reason(wire)

    def test_a_wire_string_is_a_member_and_dumps_as_the_wire_string(self, subtests):
        for name, wire, _ok in OLD_TABLE:
            with subtests.test(name=name, wire=wire, _ok=_ok):
                assert StopReason.from_string(wire) is StopReason[name]
                assert json.dumps({"s": StopReason[name]}) == json.dumps({"s": wire})

    def test_the_budget_stop_carries_the_budget_reason(self):
        status, reason = status_of_stop_reason(StopReason.MAX_ITERATIONS)
        assert status is Status.ABORTED
        assert reason is Reason.BUDGET_SPENT

    def test_the_answered_stops_are_ok_with_no_reason(self):
        for stop in (StopReason.ANSWERED, StopReason.EVIDENCE):
            assert status_of_stop_reason(stop) == (Status.OK, None)

    def test_an_unknown_stop_reason_is_refused(self):
        with pytest.raises(ValueError):
            status_of_stop_reason("brand_new")

    def test_meta_builder_result_keeps_its_default_ok(self):
        assert MetaBuilderResult().success is True
        assert MetaBuilderResult(status=Status.FAILED).success is False
        with pytest.raises(ValidationError):
            MetaBuilderResult(success=False)


class TestAPeerStopReasonStaysText:
    """A peer over A2A may send a stop_reason this version has never seen."""

    @staticmethod
    def _tool() -> RemoteAgentTool:
        return RemoteAgentTool(url="http://agent.test", name="peer", description="d")

    def test_the_peer_text_goes_to_detail_with_status_from_the_flag(self, subtests):
        for stop in ["max_iterations", "brand_new_reason", None, 7]:
            with subtests.test(stop=stop):
                body = {"answer": "x", "success": False, "stop_reason": stop}
                run = self._tool()._run_result(body)
                assert run.status is Status.FAILED
                assert run.detail["stop_reason"] == stop
                assert run.answer == "x"

    def test_a_successful_peer_is_ok_and_a_missing_flag_counts_as_success(self):
        ok = self._tool()._run_result(
            {"answer": "x", "success": True, "stop_reason": "from_the_future"}
        )
        assert ok.status is Status.OK
        assert ok.detail["stop_reason"] == "from_the_future"
        assert self._tool()._run_result({"answer": "x"}).status is Status.OK

    def test_a_body_that_is_not_a_mapping_is_the_text_of_an_ok_run(self):
        run = self._tool()._run_result("plain")
        assert (run.status, run.answer) == (Status.OK, "plain")

    def test_an_unknown_stop_reason_does_not_stop_the_answer(self):
        tool = self._tool()
        body = {"answer": "x", "success": True, "stop_reason": "from_the_future"}
        assert tool._answer(body) == "x"

    def test_a_null_answer_is_empty_text_not_the_word_none(self):
        tool = self._tool()
        run = tool._run_result({"answer": None, "success": True})
        assert (run.status, run.answer) == (Status.OK, "")
        assert tool._answer({"answer": None}) == ""

    def test_an_absent_answer_key_keeps_the_text_of_the_whole_body(self):
        run = self._tool()._run_result({"success": True})
        assert run.answer == str({"success": True})


class TestTheServerKeepsTheWireString:
    """An A2A server answers with the plain wire string of a StopReason member, read from the ``RunResult`` an
    ``Agent`` returns (its stop reason, iterations and tools are ``detail`` keys)."""

    @pytest.mark.parametrize("route", ["/invoke", "/stream"])
    def test_a_real_agent_result_goes_out_as_text(self, route):
        pytest.importorskip("fastapi")
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient

        from fsm_llm.agents.remote import AgentServer

        class _Agent:
            def run(self, task, initial_context=None):
                return RunResult(
                    status=Status.ABORTED,
                    reason=Reason.BUDGET_SPENT,
                    answer="a",
                    detail={
                        "stop_reason": "max_iterations",
                        "iterations_used": 3,
                        "tools_used": ["search"],
                    },
                )

        client = TestClient(AgentServer(agent=_Agent()).app)
        resp = client.post(route, json={"task": "t"})
        assert resp.status_code == 200
        body = resp.text
        if route == "/stream":
            body = body.removeprefix("data: ").strip()
        data = json.loads(body)
        assert data["stop_reason"] == "max_iterations"
        assert data["success"] is False
        assert data["iterations"] == 3
        if route == "/invoke":
            assert data["tools_used"] == ["search"]
