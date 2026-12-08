from __future__ import annotations

"""Tests for fsm_llm.agents.react module."""

import threading
from unittest.mock import MagicMock

import pytest

from fsm_llm.agents.base.loop import ThinkTurnLimiter
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.parallel_react import ParallelReactAgent
from fsm_llm.agents.react import ReactAgent
from fsm_llm.core.definitions import (
    AgentError,
    FieldExtractionRequest,
    FieldExtractionResponse,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.testing import PromptGroundedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm_agents.support import _make_registry


class TestReactAgentCreation:
    """Tests for ReactAgent initialization."""

    def test_create_with_tools(self):
        registry = _make_registry()
        agent = ReactAgent(tools=registry)
        assert agent.tools is registry
        assert agent.config is not None
        assert agent.hitl is None

    def test_create_with_config(self):
        registry = _make_registry()
        config = AgentConfig(max_iterations=5, model="gpt-4o-mini")
        agent = ReactAgent(tools=registry, config=config)
        assert agent.config.max_iterations == 5
        assert agent.config.model == "gpt-4o-mini"

    def test_create_empty_registry_raises(self):
        registry = ToolRegistry()
        with pytest.raises(AgentError, match="empty tool registry"):
            ReactAgent(tools=registry)

    def test_create_with_hitl(self):
        from fsm_llm.policy import HumanInTheLoop

        registry = _make_registry()
        hitl = HumanInTheLoop(
            approval_policy=lambda call, ctx: True,
            approval_callback=lambda req: True,
        )
        agent = ReactAgent(tools=registry, hitl=hitl)
        assert agent.hitl is hitl


class TestReactAgentHitlGating:
    """Regression tests for F-01 (plan_2026-05-29_1d66f861 / D-001).

    The approval variant of the graph must be built whenever the runtime
    approval gate is active. Approval is policy-driven; a per-tool requires_approval
    attribute must NOT be required to activate gating, otherwise a policy-only
    HITL config (the documented usage) executes tools un-gated.
    """

    @staticmethod
    def _policy_only_hitl():
        from fsm_llm.policy import HumanInTheLoop

        # Tools from _make_registry() default to requires_approval=False.
        return HumanInTheLoop(
            approval_policy=lambda call, ctx: True,
            approval_callback=lambda req: True,
        )

    def test_hitl_active_true_for_policy_only(self):
        agent = ReactAgent(tools=_make_registry(), hitl=self._policy_only_hitl())
        assert agent._hitl_active is True

    def test_hitl_inactive_without_hitl(self):
        agent = ReactAgent(tools=_make_registry())
        assert agent._hitl_active is False

    def test_hitl_inactive_without_policy(self):
        from fsm_llm.policy import HumanInTheLoop

        hitl = HumanInTheLoop(approval_callback=lambda req: True)  # no policy
        agent = ReactAgent(tools=_make_registry(), hitl=hitl)
        assert agent._hitl_active is False

    def test_policy_only_flags_every_call_state_for_approval(self):
        # The FSM that run() builds for a policy-only HITL must ask: without the flag a
        # call state applies the tool and the policy is never consulted.
        agent = ReactAgent(tools=_make_registry(), hitl=self._policy_only_hitl())
        states = agent._fsm_for_run("t", None)["states"]
        calls = {name: s for name, s in states.items() if "call" in s}
        assert calls
        assert all(s["set"]["approval_required"] is True for s in calls.values())


class _DeterministicMockLLM(LLMInterface):
    """Field-name-keyed mock LLM: every extract_field call's answer depends
    ONLY on the requested field_name, never on call order/index.

    This makes it safe to share a single instance across two CONCURRENT
    conversations (as F9's regression test below needs): whichever thread
    asks for a given field always gets the same deterministic answer,
    unlike a call-index-based mock (see SequenceMockLLM in
    support.py), which would itself race under concurrent use.
    """

    def __init__(self) -> None:
        self.model = "mock-model"

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        value = {
            "tool_name": "noop",
            "tool_input": {},
            "reasoning": "call the tool",
            "should_terminate": False,
            "final_answer": "done",
        }.get(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=1.0 if value is not None else 0.0,
            reasoning="mock field extraction",
            is_valid=value is not None,
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="ok", message_type="response", reasoning="mock response"
        )


class _BatchMockLLM(_DeterministicMockLLM):
    """Asks for one ``noop`` call on every think turn and never terminates."""

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        value = {
            "tool_calls": [{"tool_name": "noop", "tool_input": {}}],
            "should_terminate": False,
        }.get(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=1.0 if value is not None else 0.0,
            reasoning="mock field extraction",
            is_valid=value is not None,
        )


class TestParallelReactConcurrentRuns:
    """F9 regression (D-004, D-014 of plan 089d0ec7): two overlapping ``run()`` calls on ONE
    instance (the AgentServer ``/invoke`` scenario) must each use their own call-local
    ``ThinkTurnLimiter``. The barrier sits right after the limiter is built, so a shared
    ``self`` attribute would be overwritten before either run registers it."""

    def test_two_concurrent_runs_use_two_limiters(self, monkeypatch):
        import fsm_llm.agents.parallel_react as module

        registry = ToolRegistry()
        registry.register_function(
            lambda params: "noop-result", name="noop", description="No-op tool"
        )
        agent = ParallelReactAgent(
            tools=registry,
            config=AgentConfig(max_iterations=3, model="mock/model"),
            llm_interface=_BatchMockLLM(),
        )
        agent.run(
            "warm-up"
        )  # the first pydantic validation is not thread safe on first use

        barrier = threading.Barrier(2, timeout=10)
        original_build = module.build_parallel_react_fsm

        def meeting(*args, **kwargs):
            barrier.wait()
            return original_build(*args, **kwargs)

        monkeypatch.setattr(module, "build_parallel_react_fsm", meeting)
        seen: list[int] = []
        lock = threading.Lock()
        original_check = ThinkTurnLimiter.check_iteration_limit

        def spy(self, context):
            with lock:
                seen.append(id(self))
            return original_check(self, context)

        monkeypatch.setattr(ThinkTurnLimiter, "check_iteration_limit", spy)
        results: dict[str, object] = {}

        def _run(key: str, task: str) -> None:
            results[key] = agent.run(task)

        threads = [
            threading.Thread(target=_run, args=("a", "Task A")),
            threading.Thread(target=_run, args=("b", "Task B")),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        assert not any(thread.is_alive() for thread in threads)
        assert len(set(seen)) == 2, "both runs counted on one limiter (D-014 regressed)"
        assert len({seen.count(i) for i in set(seen)}) == 1
        for key, task in (("a", "Task A"), ("b", "Task B")):
            assert results[key].final_context["task"] == task
            assert results[key].stop_reason == "max_iterations"


class TestGraphReactAgentConcurrentRuns:
    """The graph path of ``ReactAgent`` keeps no per-run state on the agent: two overlapping ``run()``
    calls on ONE instance each get their own FSM, context, ``API`` and result (the F9 boundary, now
    that a graph run registers no handler to isolate)."""

    def test_two_concurrent_runs_on_one_instance_stay_apart(self, monkeypatch):
        import fsm_llm.agents.pattern_agent as pattern_agent_module

        calls: list[str] = []
        lock = threading.Lock()
        registry = ToolRegistry()

        def noop(params):
            with lock:
                calls.append("noop")
            return "noop-result"

        registry.register_function(noop, name="noop", description="No-op tool")
        agent = ReactAgent(
            tools=registry,
            config=AgentConfig(max_iterations=3, model="mock/model"),
            llm_interface=_DeterministicMockLLM(),
        )
        agent.run(
            "warm-up"
        )  # the first pydantic validation is not thread safe (see above)
        calls.clear()

        barrier = threading.Barrier(2, timeout=10)
        original = pattern_agent_module.graph_fsm

        def meeting(*args, **kwargs):
            barrier.wait()  # both runs hold their own FSM before either goes on
            return original(*args, **kwargs)

        monkeypatch.setattr(pattern_agent_module, "graph_fsm", meeting)
        results: dict[str, object] = {}

        def _run(key: str, task: str) -> None:
            results[key] = agent.run(task)

        threads = [
            threading.Thread(target=_run, args=("a", "Task A")),
            threading.Thread(target=_run, args=("b", "Task B")),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert not any(thread.is_alive() for thread in threads)
        for key, task in (("a", "Task A"), ("b", "Task B")):
            result = results[key]
            assert result.final_context["task"] == task
            assert result.answer == "ok"
            assert result.stop_reason == "max_iterations"
        assert len(calls) == sum(len(r.trace.tool_calls) for r in results.values())
        assert all(len(r.trace.tool_calls) >= 1 for r in results.values())


class _GatedToolMockLLM(_DeterministicMockLLM):
    """Selects the approval-gated ``danger`` tool on every think turn."""

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        value = {
            "tool_name": "danger",
            "tool_input": {"x": "1"},
            "reasoning": "call the gated tool",
            "should_terminate": False,
        }.get(request.field_name, "text")
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=0.9,
            reasoning="mock field extraction",
            is_valid=True,
        )


class TestReactAgentApprovalIsSingleUse:
    """D-015: an approval covers the one tool call it was granted for.

    The policy gates every call, so each execution of ``danger`` must be
    preceded by its own approval request. Before D-015 ``approval_granted``
    was never reset: after one grant the callback was skipped and
    ``await_approval`` routed to ``act`` on the stale True.
    """

    @staticmethod
    def _run(decide):
        from fsm_llm.core.definitions import AgentError
        from fsm_llm.policy import HumanInTheLoop

        executions: list[dict] = []
        asks: list[bool] = []

        def danger(params):
            executions.append(params)
            return "done"

        def callback(request):
            approved = decide(len(asks))
            asks.append(approved)
            return approved

        registry = ToolRegistry()
        registry.register_function(
            danger,
            name="danger",
            description="Gated tool",
            parameter_schema={"properties": {"x": {"type": "string"}}},
        )
        hitl = HumanInTheLoop(
            approval_policy=lambda call, ctx: True, approval_callback=callback
        )
        agent = ReactAgent(
            tools=registry,
            config=AgentConfig(max_iterations=8, model="mock/model"),
            llm_interface=_GatedToolMockLLM(),
            hitl=hitl,
        )
        try:
            agent.run("do it")
        except AgentError:
            pass
        return asks, executions

    def test_approval_of_first_call_does_not_cover_later_calls(self):
        asks, executions = self._run(lambda n: n == 0)
        assert len(asks) >= 2, "a later gated call skipped the approval callback"
        assert len(executions) == 1

    def test_each_gated_execution_is_asked_for(self):
        asks, executions = self._run(lambda n: True)
        assert len(executions) >= 2
        # One ask per execution; the last grant may be cut off by the budget
        # before its act turn runs.
        assert len(asks) - len(executions) in (0, 1)

    def test_denial_then_new_call_asks_again(self):
        asks, executions = self._run(lambda n: n >= 1)
        assert asks[:2] == [False, True]
        assert len(executions) >= 1
        assert asks.count(True) - len(executions) in (0, 1)


class TestReactFamilySharedSkeleton:
    """F-AR-01, F-AR-09, F-AR-11: the ReAct family shares its run pieces."""

    @staticmethod
    def _registry() -> ToolRegistry:
        registry = ToolRegistry()
        registry.register_function(lambda p: "ok", name="t", description="a tool")
        return registry

    def test_run_and_run_stream_build_the_same_fsm_and_context(self):
        agent = ReactAgent(tools=self._registry(), llm_interface=PromptGroundedLLM())
        fsm_def, context, hooks = agent._run_inputs("a task", {"hint": "x"})
        again = agent._run_inputs("a task", {"hint": "x"})
        assert fsm_def == again[0]
        assert context == again[1]
        assert hooks is not again[2]  # call-local, never shared
        # a graph run keeps its observations in the graph (``set``), not in a seeded key
        assert ContextKeys.OBSERVATIONS not in context
        assert context[ContextKeys.AGENT_TRACE] == []
        assert context["task"] == "a task" and context["hint"] == "x"

    def test_register_handlers_without_handlers_names_the_class(self):
        agent = ParallelReactAgent(
            tools=self._registry(), llm_interface=PromptGroundedLLM()
        )
        with pytest.raises(
            AgentError, match=r"ParallelReactAgent\._register_handlers called"
        ):
            agent._register_handlers(MagicMock(), None)

    def test_reflexion_registers_no_evaluator_handler_and_takes_no_evaluation_fn(self):
        """The evaluator handler and ``evaluation_fn`` are gone (D-002 of plan b6b24aef): the evaluation
        is a state of the graph."""
        from fsm_llm.agents import ReflexionAgent

        agent = ReflexionAgent(
            tools=self._registry(), llm_interface=PromptGroundedLLM()
        )
        api = MagicMock()
        agent._register_handlers(api)
        names = [c.args[0].name for c in api.register_handler.call_args_list]
        assert not any("evaluator" in name for name in names)
        with pytest.raises(AgentError, match="evaluation_fn"):
            ReflexionAgent(
                tools=self._registry(),
                llm_interface=PromptGroundedLLM(),
                evaluation_fn=lambda ctx: None,
            )

    def test_rewoo_trace_is_the_base_trace_and_keeps_a_name_with_a_paren(self):
        from fsm_llm.agents.rewoo import REWOOAgent

        assert "_build_trace" not in vars(REWOOAgent)
        agent = REWOOAgent(tools=self._registry(), llm_interface=PromptGroundedLLM())
        trace = agent._build_trace(
            {
                ContextKeys.AGENT_TRACE: [
                    {
                        "action": "calc(x)(1)",
                        "tool_name": "calc(x)",
                        "tool_input": {"a": 1},
                        "thought": "why",
                    },
                    {"action": "plain(2)", "thought": "t"},
                ],
                ContextKeys.ITERATION_COUNT: 2,
            },
            2,
        )
        assert [c.tool_name for c in trace.tool_calls] == ["calc(x)", "plain"]
        assert trace.tool_calls[0].parameters == {"a": 1}
        assert trace.tool_calls[0].reasoning == "why"
