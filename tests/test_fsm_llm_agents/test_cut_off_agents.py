"""A final reply cut by ``max_tokens`` ends an agent run with ``truncated``."""

from __future__ import annotations

from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import (
    ContextKeys,
    StopReason,
)
from fsm_llm.core.definitions import (
    CONTEXT_KEY_CUT_OFF,
)
from fsm_llm.testing import PromptGroundedLLM
from fsm_llm.tools import ToolRegistry
from tests.agent_reads import run_outcome, trace_of
from tests.test_fsm_llm_agents.support import (
    _registry,
)
from tests.test_fsm_llm_agents.test_grounded_patterns import (
    _rewoo_registry,
)


def _react(llm: PromptGroundedLLM, runs: list[str]) -> Any:
    return Agent("react", tools=_registry(runs), llm_interface=llm)


_REWOO_TASK = "What is the capital of France?"


class TestRewooCutPlan:
    def test_a_plan_that_is_just_missing_is_still_the_old_no_result(self):
        """RED guard: no cut, no plan: the old empty-plan outcome is unchanged."""
        calls: list[str] = []
        llm = PromptGroundedLLM(default_response="I have planned the tool executions.")
        agent = Agent("rewoo", tools=_rewoo_registry(calls), llm_interface=llm)

        result = agent.run(_REWOO_TASK)

        assert calls == []
        assert (result.success, result.detail["stop_reason"]) == (
            False,
            StopReason.NO_RESULT,
        )
        assert result.answer == "I have planned the tool executions."


class TestAnswerWasCutOffSeam:
    """``Agent._answer_was_cut_off`` and the judged last-round path."""

    @staticmethod
    def _agent(**kw: Any):
        return Agent(
            "maker_checker",
            maker_instructions="m",
            checker_instructions="c",
            llm_interface=PromptGroundedLLM(),
            **kw,
        )

    def test_an_empty_answer_key_falls_back_to_the_reply(self):
        agent = self._agent()
        assert agent._answer_was_cut_off(
            {"draft_output": "", CONTEXT_KEY_CUT_OFF: {"reply": True}},
            ["draft_output"],
        )

    def test_a_judged_pattern_on_the_limiter_round_still_reports_a_cut(self):
        """Review pass 3 note 4: the bare limiter flag hid the cut."""
        agent = self._agent()
        ctx = {
            ContextKeys.MAX_ITERATIONS_REACHED: True,
            CONTEXT_KEY_CUT_OFF: {"reply": True},
        }
        cut = agent._answer_was_cut_off(ctx, None)
        trace = trace_of()

        assert run_outcome(ctx, trace, None, judged=True, answer_cut_off=cut) == (
            False,
            StopReason.TRUNCATED,
        )


class TestLastTurnCutOffReader:
    """``Agent._run_cut_off``: core's record of the run's last turn."""

    class _Manager:
        def __init__(self, raw: Any, calls: list[str]) -> None:
            self._raw = raw
            self._calls = calls

        def copy_raw_context_data(self, conversation_id: str) -> Any:
            self._calls.append(conversation_id)
            return self._raw

    class _Api:
        def __init__(self, active: list[str], raw: Any = None) -> None:
            self.calls: list[str] = []
            self._active = active
            self.fsm_manager = TestLastTurnCutOffReader._Manager(raw, self.calls)

        def list_active_conversations(self) -> list[str]:
            return list(self._active)

        def get_sub_conversation_id(self, conversation_id: str) -> str:
            if conversation_id not in self._active:
                raise ValueError(f"Conversation {conversation_id} not found")
            return f"{conversation_id}/sub"

    @staticmethod
    def _read(api: Any, conversation_id: str = "c1") -> dict[str, Any]:
        tools = ToolRegistry()
        tools.register_function(lambda params: "ok", name="t", description="a tool")
        agent = Agent("react", tools, model="mock/model")
        return agent._run_cut_off(api, conversation_id)

    def test_an_absent_or_malformed_record_reads_as_empty(self, subtests):
        for case_id, raw in zip(
            ["none", "empty", "absent", "null", "not-a-mapping"],
            [
                None,
                {},
                {"other": 1},
                {CONTEXT_KEY_CUT_OFF: None},
                {CONTEXT_KEY_CUT_OFF: []},
            ],
            strict=True,
        ):
            with subtests.test(msg=case_id, raw=raw):
                assert self._read(self._Api(active=["c1"], raw=raw)) == {}
