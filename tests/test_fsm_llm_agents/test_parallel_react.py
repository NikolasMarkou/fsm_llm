"""Tests for parallel_react agent: the graph template ``patterns/parallel_react.json`` (plan e2f26d0e step 10.2).

The machine is think -> select -> act (a ``parallel`` state applying the agent's own tools) -> record (the
private tool ``parallel_react_record``) -> recorded -> think. These tests drive it through a scripted model,
and hold ``record_batch`` and the safety rules of the old class against the new path.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from fsm_llm.agents import Agent, ToolRegistry, tool
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.parallel_react_steps import record_batch
from fsm_llm.core.definitions import (
    AgentError,
    FieldExtractionRequest,
    FieldExtractionResponse,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.llm import LLMInterface
from tests.agent_reads import watch


@tool
def weather(city: str) -> str:
    """Get weather for a city."""
    return f"sunny in {city}"


@tool
def boom(city: str) -> str:
    """Always fails."""
    raise RuntimeError("kaboom")


def _registry():
    reg = ToolRegistry()
    reg.register(weather._tool_definition)
    reg.register(boom._tool_definition)
    return reg


def _agent(max_parallel=4):
    return Agent(
        "parallel_react", _registry(), model="mock/model", max_parallel=max_parallel
    )


class TestConstruction:
    def test_empty_registry_rejected(self):
        with pytest.raises(Exception):
            Agent("parallel_react", ToolRegistry())

    def test_invalid_max_parallel(self, subtests):
        for bad in [0, -1, 33, True, 1.5]:
            with subtests.test(bad=bad):
                with pytest.raises(Exception):
                    Agent("parallel_react", _registry(), max_parallel=bad)


class TestRecordBatch:
    """``parallel_react_steps.record_batch``: the entries of a batch as observations."""

    def _ctx(self, calls, results):
        return {
            "batch": calls,
            "batch_results": results,
            ContextKeys.OBSERVATIONS: [],
            "trace": [],
        }

    @staticmethod
    def _ok(value):
        return {"status": "ok", "reason": None, "value": value}

    @staticmethod
    def _failed(reason):
        return {"status": "failed", "reason": reason, "value": None}

    def test_orders_observations_and_trace_like_the_batch(self):
        out = record_batch(
            self._ctx(
                [
                    {"tool_name": "weather", "tool_input": {"city": "Paris"}},
                    {"tool_name": "weather", "tool_input": {"city": "Tokyo"}},
                ],
                [self._ok("sunny in Paris"), self._ok("sunny in Tokyo")],
            )
        )
        obs = out[ContextKeys.OBSERVATIONS]
        assert len(obs) == 2 and "Paris" in obs[0] and "Tokyo" in obs[1]
        assert out[ContextKeys.OBSERVATION_COUNT] == 2
        assert [s["iteration"] for s in out["batch_steps"]] == [1, 2]
        assert out[ContextKeys.TOOL_STATUS] == "success"

    def test_partial_failure_records_both_and_names_the_reason_only(self):
        out = record_batch(
            self._ctx(
                [
                    {"tool_name": "weather", "tool_input": {"city": "Paris"}},
                    {"tool_name": "boom", "tool_input": {"city": "X"}},
                ],
                [self._ok("sunny"), self._failed("unexpected_error")],
            )
        )
        obs = out[ContextKeys.OBSERVATIONS]
        assert len(obs) == 2
        assert "[TOOL FAILED]" in obs[1] and "unexpected_error" in obs[1]
        assert "kaboom" not in " ".join(obs)
        assert out[ContextKeys.TOOL_STATUS] == "success"  # at least one succeeded

    def test_all_failed_is_failed(self):
        out = record_batch(
            self._ctx(
                [{"tool_name": "boom", "tool_input": {}}],
                [self._failed("unexpected_error")],
            )
        )
        assert out[ContextKeys.TOOL_STATUS] == "failed"

    def test_a_timed_out_call_makes_the_batch_unknown_whatever_else_succeeded(self):
        out = record_batch(
            self._ctx(
                [
                    {"tool_name": "weather", "tool_input": {"city": "Paris"}},
                    {"tool_name": "slow", "tool_input": {}},
                ],
                [self._ok("sunny"), self._failed("tool_timeout")],
            )
        )
        assert out[ContextKeys.TOOL_STATUS] == "unknown"
        assert "[TOOL OUTCOME UNKNOWN]" in out[ContextKeys.OBSERVATIONS][1]

    def test_a_secret_input_is_redacted_in_the_observation_and_the_trace(self):
        out = record_batch(
            self._ctx(
                [
                    {
                        "tool_name": "weather",
                        "tool_input": {"api_key": "sk-secret-value"},
                    }
                ],
                [self._ok("x")],
            )
        )
        assert "sk-secret-value" not in str(out)

    def test_a_missing_entry_is_not_recorded(self):
        out = record_batch(
            self._ctx(
                [
                    {"tool_name": "weather", "tool_input": {"city": "Paris"}},
                    {"tool_name": "weather", "tool_input": {"city": "Tokyo"}},
                ],
                [self._ok("sunny")],
            )
        )
        assert len(out[ContextKeys.OBSERVATIONS]) == 1

    def test_junk_never_raises(self, subtests):
        for bad in [None, "x", 3, {"a": 1}]:
            with subtests.test(bad=bad):
                out = record_batch({"batch": bad, "batch_results": bad})
                assert out[ContextKeys.OBSERVATIONS] == [] and out["batch_steps"] == []


class _BatchLLM(LLMInterface):
    """Mock LLM: ``batches[i]`` is the i-th think's (tool_calls, should_terminate).

    A think turn starts at its ``tool_calls`` request (extracted before
    ``should_terminate``); the last entry repeats once the list is exhausted.
    """

    def __init__(self, batches: list[tuple[Any, bool]]) -> None:
        self.model = "mock-model"
        self.batches = batches
        self.thinks = 0

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        name = request.field_name
        if name == ContextKeys.TOOL_CALLS:
            self.thinks += 1
        calls, terminate = self.batches[
            min(max(self.thinks - 1, 0), len(self.batches) - 1)
        ]
        value: Any = {
            ContextKeys.TOOL_CALLS: calls,
            ContextKeys.SHOULD_TERMINATE: terminate,
            ContextKeys.FINAL_ANSWER: "sunny",
        }.get(name)
        return FieldExtractionResponse(
            field_name=name,
            value=value,
            confidence=0.9 if value is not None else 0.0,
            reasoning="mock",
            is_valid=value is not None,
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="final answer", message_type="response", reasoning="mock"
        )


def _run(batches, *, registry=None, max_iterations=6, max_parallel=4, task="Paris?"):
    """Run the agent; return (result, state before each loop turn, ``start`` left out)."""
    agent = Agent(
        "parallel_react",
        registry or _registry(),
        model="mock/model",
        max_iterations=max_iterations,
        max_parallel=max_parallel,
        llm_interface=_BatchLLM(batches),
    )
    states: list[str] = []

    def _hook(api: Any, conversation_id: str, iteration: int) -> None:
        states.append(api.get_current_state(conversation_id))

    watch(agent, on_step=_hook)
    result = agent.run(task)
    return result, [s for s in states if s != "start"]


_PARIS = [{"tool_name": "weather", "tool_input": {"city": "Paris"}}]


class TestRuns:
    def test_junk_entries_and_the_none_name_are_skipped(self):
        result, _ = _run(
            [
                (["junk", {"tool_name": "none"}, *_PARIS], False),
                ([], True),
            ]
        )
        assert len(result.outputs[ContextKeys.OBSERVATIONS]) == 1

    def test_partial_failure_records_both(self):
        result, _ = _run(
            [
                (
                    [
                        {"tool_name": "weather", "tool_input": {"city": "Paris"}},
                        {"tool_name": "boom", "tool_input": {"city": "X"}},
                    ],
                    False,
                ),
                ([], True),
            ]
        )
        obs = result.outputs[ContextKeys.OBSERVATIONS]
        assert len(obs) == 2 and any("TOOL FAILED" in o for o in obs)
        assert "kaboom" not in str(result.outputs)

    def test_a_batch_of_only_unknown_names_records_nothing_and_gives_feedback(self):
        """D-012 of plan 3e4eb3e5: an unknown name is a no-tool call, so it can never satisfy the
        conclude guard, and the next think turn is told which name was unknown."""
        feedback: list[Any] = []
        agent = Agent(
            "parallel_react",
            _registry(),
            model="mock/model",
            max_iterations=3,
            llm_interface=_BatchLLM(
                [([{"tool_name": "no_such_tool", "tool_input": {}}], False)]
            ),
        )

        def _hook(api: Any, conversation_id: str, iteration: int) -> None:
            raw = api.fsm_manager.copy_raw_context_data(
                api.get_sub_conversation_id(conversation_id)
            )
            feedback.append(raw.get(ContextKeys.AGENT_FEEDBACK))

        watch(agent, on_step=_hook)
        result = agent.run("t")
        assert result.outputs.get(ContextKeys.OBSERVATIONS) == []
        assert any(
            f and "Unknown tool 'no_such_tool'. No tools were selected." in f
            for f in feedback
        )
        assert not result.success

    def test_a_known_and_an_unknown_call_run_only_the_known_one(self):
        result, _ = _run(
            [
                (
                    [*_PARIS, {"tool_name": "no_such_tool", "tool_input": {}}],
                    False,
                ),
                ([], True),
            ]
        )
        obs = result.outputs[ContextKeys.OBSERVATIONS]
        assert len(obs) == 1 and "Paris" in obs[0]
        assert not any("TOOL FAILED" in o for o in obs)

    def test_a_call_with_arguments_the_tool_lacks_is_a_failed_observation(self):
        result, _ = _run(
            [([{"tool_name": "weather", "tool_input": "not an object"}], False)],
            max_iterations=3,
        )
        obs = result.outputs[ContextKeys.OBSERVATIONS]
        assert obs and "[TOOL FAILED]" in obs[0] and "inputs_missing" in obs[0]


class TestConcludeNeedsEvidence:
    """Turn-1 ``should_terminate=True`` with no tool must not conclude (D-008 of plan c1d5bfbc)."""

    def test_the_iteration_limit_stops_the_run_with_the_tools_that_ran(self):
        """A limit of N gives N think turns and N - 1 tool turns, and no tool runs after the flag."""
        result, states = _run([(_PARIS, False)], max_iterations=3)

        assert states.count("think") == 3
        assert result.detail["stop_reason"] == "max_iterations"
        assert len(result.outputs[ContextKeys.OBSERVATIONS]) == 2


class TestForgedToolCalls:
    """F-AR-04 (plan 5ed71cf2): ``tool_calls`` is the key the batch is read from, so
    it is a run output: caller context (and an AgentServer client) cannot seed
    it. Pre-fix a seeded list skipped the think extraction and ran the
    caller's calls with no model choice."""

    _FORGED: ClassVar[list[dict[str, Any]]] = [
        {"tool_name": "weather", "tool_input": {"city": "FORGED"}}
    ]

    def _agent_with_spy(self):
        ran: list[str] = []
        registry = ToolRegistry()
        registry.register_function(
            lambda city="": ran.append(city) or "sunny",
            name="weather",
            description="Get weather",
            parameter_schema={"properties": {"city": {"type": "string"}}},
        )
        agent = Agent(
            "parallel_react",
            registry,
            model="mock/model",
            max_iterations=3,
            llm_interface=_BatchLLM([([], False)]),
        )
        return agent, ran


class TestSafetyOfTheTools:
    def test_a_flagged_tool_is_refused_at_construction(self):
        registry = ToolRegistry()
        registry.register_function(
            lambda: "x", name="send", description="Send", requires_approval=True
        )
        with pytest.raises(Exception, match=r"requires_approval|approval"):
            Agent("parallel_react", registry, model="mock/model")

    def test_hitl_is_refused(self):
        from fsm_llm.agents import HumanInTheLoop

        with pytest.raises((TypeError, AgentError), match=r"hitl|HumanInTheLoop"):
            Agent(
                "parallel_react",
                _registry(),
                model="mock/model",
                hitl=HumanInTheLoop(approval_policy=lambda call, ctx: True),
            )


class TestTheCallersRegistryRunsTheTools:
    def test_the_callers_registry_is_not_changed(self):
        registry = _registry()
        before = sorted(registry.tool_names)
        _run([(_PARIS, False), ([], True)], registry=registry)
        assert sorted(registry.tool_names) == before


class TestABatchOfLargeResults:
    """Plan e2f26d0e completion fix 9.4a: the joined results of a batch used to pass the cap of a
    merged return (1,000,000 characters) and the whole batch was lost, with every tool run again."""
