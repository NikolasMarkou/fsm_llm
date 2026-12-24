from __future__ import annotations

"""Tests for fsm_llm.agents.self_consistency module."""

from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.agents import Agent
from fsm_llm.agents.agent_context import AgentRunContext
from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    ErrorMessages,
)
from fsm_llm.agents.self_consistency_steps import (
    SAMPLE_FSM,
    majority_vote,
    tally,
)
from fsm_llm.core.definitions import AgentError, FSMDefinition
from fsm_llm.testing import PromptGroundedLLM


class TestSelfConsistencyCreation:
    """Tests for self_consistency agent initialization."""

    def test_create_with_num_samples_zero_raises(self):
        with pytest.raises(AgentError, match="num_samples must be an int from 1"):
            Agent("self_consistency", num_samples=0)

    def test_create_with_num_samples_negative_raises(self):
        with pytest.raises(AgentError, match="num_samples must be an int from 1"):
            Agent("self_consistency", num_samples=-5)


class TestSelfConsistencySampleFSM:
    """Tests for ``SAMPLE_FSM``, the one-state FSM a sample runs."""

    def test_fsm_is_valid_definition(self):
        """The sample FSM should be parseable as an FSMDefinition."""
        fsm_def = FSMDefinition(**SAMPLE_FSM)
        assert fsm_def.name == "self_consistency_sample"


class TestSelfConsistencyConstants:
    """Tests for self-consistency related constants."""


class TestMajorityVote:
    """Tests for the majority_vote default aggregation function."""

    def test_majority_vote_empty_list(self):
        result = majority_vote([])
        assert result == ""

    def test_majority_vote_skips_empty_strings(self):
        result = majority_vote(["", "", "answer", "answer"])
        assert result == "answer"

    def test_majority_vote_all_empty(self):
        result = majority_vote(["", "  ", ""])
        assert result == ""


# ---------------------------------------------------------------------------
# Plan 07ad3f8c step 13: a sample is one turn (the dead loop is gone)
# ---------------------------------------------------------------------------


class _SampleProbe:
    """A self_consistency agent on a recording fake, plus every ``API`` entry
    its samples called and each sample conversation's history."""

    REPLY = "Canberra is the capital.\nAnswer: Canberra"

    def __init__(self, monkeypatch: pytest.MonkeyPatch, num_samples: int = 3) -> None:
        self.llm = PromptGroundedLLM(default_response=self.REPLY)
        self.calls: list[str] = []
        self.sample_apis: list[API] = []
        create = AgentRunContext._create_api
        probe = self

        def _create(agent: Any, fsm_def: dict[str, Any], **kw: Any) -> API:
            api = create(agent, fsm_def, **kw)
            if fsm_def["name"] == SAMPLE_FSM["name"]:
                probe.sample_apis.append(api)
            return api

        monkeypatch.setattr(AgentRunContext, "_create_api", _create)
        self.histories: list[list[dict[str, str]]] = []
        for name in (
            "start_conversation",
            "converse",
            "converse_stream",
            "advance",
            "advance_stream",
            "run_until_terminal",
            "run_until_terminal_stream",
        ):
            self._record(monkeypatch, name)
        end = API.end_conversation
        probe = self

        def _end(api: API, conversation_id: str) -> None:
            if api in probe.sample_apis:
                probe.histories.append(api.get_conversation_history(conversation_id))
            end(api, conversation_id)

        monkeypatch.setattr(API, "end_conversation", _end)
        self.agent = Agent(
            "self_consistency",
            model="mock/model",
            num_samples=num_samples,
            llm_interface=self.llm,
        )

    def _record(self, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        real = getattr(API, name)

        def _entry(api: API, *args: Any, **kwargs: Any) -> Any:
            if api in self.sample_apis:
                self.calls.append(name)
            return real(api, *args, **kwargs)

        monkeypatch.setattr(API, name, _entry)


class TestSampleIsOneTurn:
    """A sample is the greeting reply of the terminal initial state: one
    ``start_conversation``, one reply request, and no further turn. On d4b1626
    a dead ``iteration < 5`` loop stood ready to send "Continue." turns."""


class TestAnAggregateWithNoAnswer:
    """An ``aggregation_fn`` that gives nothing is a failed run (``test_document_verdicts``)."""

    def _agent(self, fn) -> Agent:
        return Agent(
            "self_consistency",
            max_iterations=5,
            num_samples=2,
            aggregation_fn=fn,
            llm_interface=PromptGroundedLLM(default_response="Paris"),
        )

    def test_none_is_no_result(self):
        result = self._agent(lambda _s: None).run("Capital of France?")
        # D-041: the answer is the shared no-answer text of every pattern, no longer ""
        assert (result.answer, result.success, result.detail["stop_reason"]) == (
            ErrorMessages.NO_ANSWER,
            False,
            "no_result",
        )


class TestTally:
    """``tally``, the body of the vote primitive."""

    @staticmethod
    def _entries(*samples: str | None) -> dict[str, Any]:
        return {
            ContextKeys.SAMPLE_ENTRIES: [
                {"status": "ok", "reason": None, "value": {"sample": s}}
                if s is not None
                else {"status": "failed", "reason": "tool_error", "value": None}
                for s in samples
            ]
        }

    def test_failed_entries_do_not_vote_and_order_is_kept(self):
        out = tally(self._entries("a", None, "b", "a"), None)
        assert out[ContextKeys.SAMPLES] == ["a", "b", "a"]
        assert out[ContextKeys.AGGREGATED_ANSWER] == "a"
        assert out[ContextKeys.CONFIDENCE] == pytest.approx(2 / 3)
        assert out[ContextKeys.ITERATION_COUNT] == 3

    def test_no_samples_is_all_samples_failed(self, subtests):
        for context in [
            {},
            {ContextKeys.SAMPLE_ENTRIES: []},
            {ContextKeys.SAMPLE_ENTRIES: "x"},
        ]:
            with subtests.test(context=context):
                with pytest.raises(AgentError, match="All samples failed"):
                    tally(context, None)


class TestPrivatePrimitives:
    """The two primitives are private to the pattern file and bound by code."""


class TestSelfConsistencySampleTemperatures:
    """Each sample's temperature reaches the provider, with the interface
    injected or built by core."""

    @staticmethod
    def _expected(n: int) -> list[float]:
        low, high = Defaults.SAMPLE_TEMPERATURE_RANGE
        return [low + (high - low) * i / (n - 1) for i in range(n)]
