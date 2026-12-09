from __future__ import annotations

"""Tests for fsm_llm.agents.self_consistency module."""

import ast
import inspect
import textwrap
from functools import partial
from typing import Any

import pytest

from fsm_llm import API, LiteLLMInterface
from fsm_llm.agents.base.runs import RunsMixin
from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    ErrorMessages,
    SelfConsistencyStates,
)
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.self_consistency import SelfConsistencyAgent
from fsm_llm.agents.self_consistency_steps import (
    SAMPLE_FSM,
    majority_vote,
    take_sample,
    tally,
)
from fsm_llm.core.definitions import AgentError, FSMDefinition
from fsm_llm.testing import PromptGroundedLLM
from tests.test_fsm_llm.test_llm_complete import _Provider, _reply


class TestSelfConsistencyCreation:
    """Tests for SelfConsistencyAgent initialization."""

    def test_create_with_defaults(self):
        agent = SelfConsistencyAgent()
        assert agent.num_samples == Defaults.NUM_SAMPLES
        assert agent.config is not None
        assert agent.aggregation_fn is majority_vote

    def test_create_with_custom_num_samples(self):
        agent = SelfConsistencyAgent(num_samples=7)
        assert agent.num_samples == 7

    def test_create_with_custom_aggregation_fn(self):
        custom_fn = lambda samples: max(samples, key=len)  # noqa: E731
        agent = SelfConsistencyAgent(aggregation_fn=custom_fn)
        assert agent.aggregation_fn is custom_fn

    def test_create_with_num_samples_zero_raises(self):
        with pytest.raises(AgentError, match="num_samples must be an int from 1"):
            SelfConsistencyAgent(num_samples=0)

    def test_create_with_num_samples_negative_raises(self):
        with pytest.raises(AgentError, match="num_samples must be an int from 1"):
            SelfConsistencyAgent(num_samples=-5)

    def test_create_with_config_override(self):
        config = AgentConfig(max_iterations=3, model="gpt-4o-mini")
        agent = SelfConsistencyAgent(config=config, num_samples=3)
        assert agent.config.max_iterations == 3
        assert agent.config.model == "gpt-4o-mini"
        assert agent.num_samples == 3

    def test_create_with_num_samples_one(self):
        agent = SelfConsistencyAgent(num_samples=1)
        assert agent.num_samples == 1

    def test_no_tool_registry_needed(self):
        """SelfConsistencyAgent does not require a ToolRegistry."""
        agent = SelfConsistencyAgent()
        assert not hasattr(agent, "tools") or agent.__dict__.get("tools") is None

    def test_has_run_method(self):
        agent = SelfConsistencyAgent()
        assert callable(getattr(agent, "run", None))


class TestSelfConsistencySampleFSM:
    """Tests for ``SAMPLE_FSM``, the one-state FSM a sample runs."""

    def test_basic_fsm_structure(self):
        assert SAMPLE_FSM["name"] == "self_consistency_sample"
        assert SAMPLE_FSM["initial_state"] == "generate"
        assert set(SAMPLE_FSM["states"]) == {SelfConsistencyStates.GENERATE}

    def test_fsm_is_valid_definition(self):
        """The sample FSM should be parseable as an FSMDefinition."""
        fsm_def = FSMDefinition(**SAMPLE_FSM)
        assert fsm_def.name == "self_consistency_sample"

    def test_generate_state_is_terminal(self):
        assert SAMPLE_FSM["states"]["generate"]["transitions"] == []

    def test_description_and_persona(self):
        assert SAMPLE_FSM["description"] == "Self-consistency single sample"
        assert "precise" in SAMPLE_FSM["persona"].lower()

    def test_generate_state_asks_for_an_answer_line_and_extracts_nothing(self):
        # PAT-05: a terminal initial state never extracts, so its bulk
        # instructions were dead; the reply's Answer: line is what is voted on.
        generate = SAMPLE_FSM["states"]["generate"]
        assert generate["extraction_instructions"] == ""
        assert "Answer:" in generate["response_instructions"]


class TestSelfConsistencyConstants:
    """Tests for self-consistency related constants."""

    def test_self_consistency_states_generate(self):
        assert SelfConsistencyStates.GENERATE == "generate"

    def test_context_keys_samples(self):
        assert ContextKeys.SAMPLES == "samples"

    def test_context_keys_aggregated_answer(self):
        assert ContextKeys.AGGREGATED_ANSWER == "aggregated_answer"

    def test_defaults_num_samples(self):
        assert Defaults.NUM_SAMPLES == 5

    def test_defaults_sample_temperature_range(self):
        assert isinstance(Defaults.SAMPLE_TEMPERATURE_RANGE, tuple)
        assert len(Defaults.SAMPLE_TEMPERATURE_RANGE) == 2
        low, high = Defaults.SAMPLE_TEMPERATURE_RANGE
        assert low < high


class TestMajorityVote:
    """Tests for the majority_vote default aggregation function."""

    def test_majority_vote_simple(self):
        result = majority_vote(["Paris", "Paris", "London"])
        assert result == "Paris"

    def test_majority_vote_all_same(self):
        result = majority_vote(["yes", "yes", "yes"])
        assert result == "yes"

    def test_majority_vote_empty_list(self):
        result = majority_vote([])
        assert result == ""

    def test_majority_vote_whitespace_normalization(self):
        result = majority_vote(["  Paris ", "Paris", " Paris"])
        assert result == "Paris"

    def test_majority_vote_single_element(self):
        result = majority_vote(["only"])
        assert result == "only"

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
    """A SelfConsistencyAgent on a recording fake, plus every ``API`` entry
    its samples called and each sample conversation's history."""

    REPLY = "Canberra is the capital.\nAnswer: Canberra"

    def __init__(self, monkeypatch: pytest.MonkeyPatch, num_samples: int = 3) -> None:
        self.llm = PromptGroundedLLM(default_response=self.REPLY)
        self.calls: list[str] = []
        self.sample_apis: list[API] = []
        create = RunsMixin._create_api
        probe = self

        def _create(agent: Any, fsm_def: dict[str, Any], **kw: Any) -> API:
            api = create(agent, fsm_def, **kw)
            if fsm_def["name"] == SAMPLE_FSM["name"]:
                probe.sample_apis.append(api)
            return api

        monkeypatch.setattr(RunsMixin, "_create_api", _create)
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
        self.agent = SelfConsistencyAgent(
            config=AgentConfig(model="mock/model"),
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

    def test_each_sample_makes_exactly_one_turn(self, monkeypatch):
        probe = _SampleProbe(monkeypatch, num_samples=3)

        result = probe.agent.run("What is the capital of Australia?")

        assert probe.calls == ["start_conversation"] * 3
        assert [kind for kind, _ in probe.llm.requests] == ["generate_response"] * 3
        assert result.final_context[ContextKeys.SAMPLES] == [_SampleProbe.REPLY] * 3
        assert result.trace.total_iterations == 3
        assert (result.success, result.stop_reason) == (True, "answered")
        assert result.answer == _SampleProbe.REPLY

    def test_sample_history_is_the_reply_alone(self, monkeypatch):
        probe = _SampleProbe(monkeypatch, num_samples=2)

        probe.agent.run("What is the capital of Australia?")

        assert probe.histories == [[{"system": _SampleProbe.REPLY}]] * 2

    def test_sample_request_carries_no_synthetic_message(self, monkeypatch):
        probe = _SampleProbe(monkeypatch, num_samples=1)

        probe.agent.run("What is the capital of Australia?")

        (request,) = probe.llm.calls("generate_response")
        assert request.user_message is None
        assert "Continue" not in request.system_prompt
        assert "What is the capital of Australia?" in request.system_prompt

    def test_take_sample_holds_no_loop(self):
        source = textwrap.dedent(inspect.getsource(take_sample))
        nodes = list(ast.walk(ast.parse(source)))

        assert not [n for n in nodes if isinstance(n, ast.While | ast.For)]
        called = {
            n.func.attr
            for n in nodes
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        }
        assert {"start_conversation", "end_conversation"} <= called
        assert not called & {"converse", "advance", "run_until_terminal"}

    def test_sample_fsm_loads_and_greets(self):
        definition = FSMDefinition(**SAMPLE_FSM)
        assert definition.initial_state == SelfConsistencyStates.GENERATE
        assert definition.states[SelfConsistencyStates.GENERATE].transitions == []
        api = API.from_definition(SAMPLE_FSM, llm_interface=PromptGroundedLLM())
        conv_id, greeting = api.start_conversation({"task": "x"})
        assert greeting == "ok"
        assert api.has_conversation_ended(conv_id) is True


class TestAggregationFailureIsAnAgentError:
    """F-AP-04: a failing or non-str ``aggregation_fn`` ends as ``AgentError``."""

    def _agent(self, fn) -> SelfConsistencyAgent:
        return SelfConsistencyAgent(
            num_samples=2,
            aggregation_fn=fn,
            config=AgentConfig(max_iterations=5),
            llm_interface=PromptGroundedLLM(default_response="Paris"),
        )

    def test_a_raising_function(self):
        with pytest.raises(AgentError) as info:
            self._agent(lambda _s: 1 / 0).run("Capital of France?")
        # D-041: the run wrapper adds one AgentError link ("execution failed") to the chain
        chain = []
        error: BaseException | None = info.value
        while error is not None:
            chain.append(type(error))
            error = error.__cause__
        assert chain[-1] is ZeroDivisionError
        assert "aggregation_fn failed" in str(info.value)

    def test_a_non_str_result(self):
        with pytest.raises(AgentError):
            self._agent(lambda _s: 4).run("Capital of France?")

    def test_none_is_no_result(self):
        result = self._agent(lambda _s: None).run("Capital of France?")
        # D-041: the answer is the shared no-answer text of every pattern, no longer ""
        assert (result.answer, result.success, result.stop_reason) == (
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

    @pytest.mark.parametrize(
        "context",
        [{}, {ContextKeys.SAMPLE_ENTRIES: []}, {ContextKeys.SAMPLE_ENTRIES: "x"}],
    )
    def test_no_samples_is_all_samples_failed(self, context):
        with pytest.raises(AgentError, match="All samples failed"):
            tally(context, None)

    def test_malformed_entries_are_ignored(self):
        context = {
            ContextKeys.SAMPLE_ENTRIES: [
                "x",
                {"status": "ok", "value": "not a dict"},
                {"status": "ok", "value": {"sample": 3}},
                {"status": "ok", "value": {"sample": "fine"}},
            ]
        }
        assert tally(context, None)[ContextKeys.SAMPLES] == ["fine"]

    def test_a_custom_aggregation_gets_the_samples(self):
        out = tally(self._entries("aa", "b"), lambda samples: max(samples, key=len))
        assert out[ContextKeys.AGGREGATED_ANSWER] == "aa"


class TestPrivatePrimitives:
    """The two primitives are private to the pattern file and bound by code."""

    def test_the_file_applies_exactly_the_two_primitives(self):
        from fsm_llm.agents.pattern_files import load_envelope
        from fsm_llm.agents.pattern_primitives import (
            SAMPLE_TOOL,
            VOTE_TOOL,
            applied_primitives,
        )

        assert set(applied_primitives(load_envelope("self_consistency"))) == {
            SAMPLE_TOOL,
            VOTE_TOOL,
        }

    def test_the_sample_binds_the_api_without_the_graph_extras(self):
        agent = SelfConsistencyAgent(llm_interface=PromptGroundedLLM())
        from fsm_llm.agents.pattern_primitives import _PRIMITIVES, SAMPLE_TOOL

        body = _PRIMITIVES[SAMPLE_TOOL].bind(agent)
        assert isinstance(body, partial)
        assert body.keywords["create_api"].keywords == {"with_extras": False}


class TestSelfConsistencySampleTemperatures:
    """Each sample's temperature reaches the provider, with the interface
    injected or built by core."""

    @staticmethod
    def _expected(n: int) -> list[float]:
        low, high = Defaults.SAMPLE_TEMPERATURE_RANGE
        return [low + (high - low) * i / (n - 1) for i in range(n)]

    def test_through_an_injected_interface(self):
        agent = SelfConsistencyAgent(
            config=AgentConfig(model="gpt-4o"),
            num_samples=3,
            llm_interface=LiteLLMInterface("gpt-4o", temperature=0.1),
        )
        with _Provider(_reply('{"message": "Answer: 4"}')) as provider:
            result = agent.run("What is 2 + 2?")
        assert result.answer
        sent = [call["temperature"] for call in provider.calls]
        assert sent == pytest.approx(self._expected(3))

    def test_through_the_interface_core_builds(self):
        agent = SelfConsistencyAgent(config=AgentConfig(model="gpt-4o"), num_samples=3)
        with _Provider(_reply('{"message": "Answer: 4"}')) as provider:
            agent.run("What is 2 + 2?")
        sent = [call["temperature"] for call in provider.calls]
        assert sent == pytest.approx(self._expected(3))
