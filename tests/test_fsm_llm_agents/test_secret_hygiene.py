"""Secret-looking values stay out of memory listings, observations, traces, logs.

Plan: plan-2026-09-29T103145-06a5ec0a / D-016 (SEC-05, SEC-06).

Before the fix ``list_memories`` printed the hidden ``metadata`` buffer and any
``api_key`` value verbatim, and every tool executor wrote its raw tool input
into the observation text, the trace step action, the trace ``tool_input`` and
an INFO log. The fix redacts a COPY: the tool still receives the real input
and ``ApprovalRequest.parameters`` stays raw (the approver sees the exact
call). Each test drives the real handler or run and asserts the secret string
appears nowhere in what the run hands back or logs.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.memory_tools import create_memory_tools
from fsm_llm.agents.plan_execute_steps import StepTools
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import CompletionResponse, ModelToolCall
from fsm_llm.core.results import RunResult
from fsm_llm.logging import logger
from fsm_llm.memory import BUFFER_CORE, BUFFER_METADATA, WorkingMemory
from fsm_llm.policy import ApprovalRequest, HumanInTheLoop
from fsm_llm.testing import PromptGroundedLLM
from fsm_llm.tools import ToolCall, ToolRegistry, redact_secret_entries
from tests.agent_reads import tool_calls
from tests.pattern_runs import (
    ScriptedModel,
)
from tests.pattern_seams import execute_all_plans
from tests.test_fsm_llm.test_llm_state import _ScriptedLLM

_SECRET = "sk-SECRET-abc123def456ghi789"
_INPUT = {"q": "weather", "api_key": _SECRET}


def _dump(value: Any) -> str:
    return json.dumps(value, default=repr)


class _Capture:
    """Capture every library log line at DEBUG and above for one block."""

    def __enter__(self) -> list[str]:
        self.lines: list[str] = []
        logger.enable("fsm_llm")  # library logging is off by default
        self._sink = logger.add(lambda m: self.lines.append(str(m)), level="DEBUG")
        return self.lines

    def __exit__(self, *exc: object) -> None:
        logger.remove(self._sink)
        logger.disable("fsm_llm")


class _Tool:
    """A ``lookup(q, api_key)`` tool recording the real arguments it got."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.registry = ToolRegistry()

        def lookup(q: str, api_key: str) -> str:
            self.calls.append({"q": q, "api_key": api_key})
            return "sunny"

        self.registry.register_function(
            lookup,
            name="lookup",
            description="Look something up",
            parameter_schema={
                "properties": {
                    "q": {"type": "string"},
                    "api_key": {"type": "string"},
                },
                "required": ["q", "api_key"],
            },
        )

    def assert_got_real_input(self) -> None:
        assert self.calls == [{"q": "weather", "api_key": _SECRET}]


class TestRedactHelper:
    def test_redacts_nested_and_keeps_keys(self):
        value = {"q": "x", "creds": {"password": "hunter2"}, "items": [_INPUT]}
        out = redact_secret_entries(value)
        assert "hunter2" not in _dump(out) and _SECRET not in _dump(out)
        assert out["q"] == "x"
        assert set(out["creds"]) == {"password"}
        assert out["items"][0]["q"] == "weather"

    def test_never_mutates_the_input(self):
        value = {"api_key": _SECRET, "nested": {"password": "p"}}
        redact_secret_entries(value)
        assert value == {"api_key": _SECRET, "nested": {"password": "p"}}

    def test_non_mapping_passes_through(self):
        assert redact_secret_entries("plain text") == "plain text"
        assert redact_secret_entries(None) is None


class TestMemoryTools:
    """SEC-05: hidden buffers and secret values never reach the model."""

    @staticmethod
    def _tools(memory: WorkingMemory) -> dict[str, Any]:
        return {t.name: t.execute_fn for t in create_memory_tools(memory)}

    def _memory(self) -> WorkingMemory:
        memory = WorkingMemory()
        memory.set(BUFFER_METADATA, "session_note", _SECRET)
        memory.set(BUFFER_CORE, "api_key", _SECRET)
        memory.set(BUFFER_CORE, "user_name", "Alice")
        return memory

    def test_list_all_skips_hidden_and_redacts(self):
        out = self._tools(self._memory())["list_memories"]()
        assert _SECRET not in out
        assert BUFFER_METADATA not in out
        assert "user_name = Alice" in out
        assert "api_key" in out  # the key stays visible, only its value goes

    def test_list_hidden_buffer_is_refused(self):
        out = self._tools(self._memory())["list_memories"](buffer=BUFFER_METADATA)
        assert _SECRET not in out
        assert "does not exist" in out

    def test_list_one_buffer_redacts(self):
        out = self._tools(self._memory())["list_memories"](buffer=BUFFER_CORE)
        assert _SECRET not in out
        assert "user_name = Alice" in out

    def test_recall_redacts(self):
        memory = WorkingMemory()
        memory.set(BUFFER_CORE, "api_key", _SECRET)
        out = self._tools(memory)["recall"](query="api")
        assert "api_key" in out
        assert _SECRET not in out

    def test_forget_skips_hidden(self):
        memory = self._memory()
        out = self._tools(memory)["forget"](key="session_note")
        assert "not found" in out
        assert memory.get(BUFFER_METADATA, "session_note") == _SECRET

    def test_remember_rejects_hidden_buffer(self):
        memory = WorkingMemory()
        with pytest.raises(ValueError, match="hidden"):
            self._tools(memory)["remember"](key="k", value="v", buffer=BUFFER_METADATA)
        assert not memory.has_buffer(BUFFER_METADATA)

    def test_remember_via_registry_is_a_failed_call(self):
        registry = ToolRegistry()
        for tool_def in create_memory_tools(WorkingMemory()):
            registry.register(tool_def)
        result = registry.execute(
            ToolCall(
                tool_name="remember",
                parameters={"key": "k", "value": "v", "buffer": BUFFER_METADATA},
            )
        )
        assert result.success is False


class TestToolInputIsRedacted:
    """SEC-06: the step runner of Plan-and-Execute and the graph ``react``."""

    def test_no_secret_in_delta_or_logs_tool_gets_real_input(self):
        tool = _Tool()
        handlers = StepTools(tool.registry)
        context = {
            ContextKeys.TOOL_NAME: "lookup",
            ContextKeys.TOOL_INPUT: dict(_INPUT),
            ContextKeys.OBSERVATIONS: [],
            ContextKeys.AGENT_TRACE: [],
        }
        with _Capture() as lines:
            delta = handlers.execute_tool(context)
        tool.assert_got_real_input()
        assert delta[ContextKeys.TOOL_STATUS] == "success"
        assert _SECRET not in _dump(delta)
        assert _SECRET not in "\n".join(lines)
        trace_step = delta[ContextKeys.AGENT_TRACE][0]
        assert trace_step["tool_input"]["q"] == "weather"
        assert "api_key" in trace_step["tool_input"]
        assert "weather" in delta[ContextKeys.OBSERVATIONS][0]

    def test_react_graph_records_no_secret(self):
        tool = _Tool()
        agent = Agent(
            "react",
            tool.registry,
            model="mock/model",
            max_iterations=4,
            llm_interface=ScriptedModel("lookup", tool_input=_INPUT),
        )
        with _Capture() as lines:
            result = agent.run("q")
        assert tool.calls and tool.calls[0] == {"q": "weather", "api_key": _SECRET}
        assert [c.tool_name for c in tool_calls(result)][:1] == ["lookup"]
        assert _SECRET not in json.dumps(result.detail["trace"], default=str)
        assert _SECRET not in _dump(result.outputs.get(ContextKeys.OBSERVATIONS))
        # the lines of the agent, the tool layer and the primitive call (core's own
        # DEBUG line of an extracted field value is not part of this rule)
        own = ("fsm_llm.agents", "fsm_llm.tools", "fsm_llm.engine.api")
        assert _SECRET not in "\n".join(x for x in lines if any(m in x for m in own))


class TestSiblingExecutors:
    """The same redaction on every other executor that records tool input."""

    def test_parallel_react_record(self):
        from fsm_llm.agents.parallel_react_steps import record_batch

        context = {
            "batch": [{"tool_name": "lookup", "tool_input": dict(_INPUT)}],
            "batch_results": [{"status": "ok", "reason": None, "value": "sunny"}],
            ContextKeys.OBSERVATIONS: [],
            "trace": [],
        }
        with _Capture() as lines:
            delta = record_batch(context)
        assert _SECRET not in _dump(delta)
        assert _SECRET not in "\n".join(lines)

    def test_parallel_react_run(self):
        """The whole graph: the tool gets the real input, nothing the run keeps or logs holds it."""
        from tests.test_fsm_llm_agents.test_parallel_react import _BatchLLM

        tool = _Tool()
        agent = Agent(
            "parallel_react",
            tool.registry,
            model="mock/model",
            max_iterations=3,
            llm_interface=_BatchLLM(
                [
                    ([{"tool_name": "lookup", "tool_input": dict(_INPUT)}], False),
                    ([], True),
                ]
            ),
        )
        with _Capture() as lines:
            result = agent.run("t")
        tool.assert_got_real_input()
        assert _SECRET not in _dump(result.outputs)
        assert _SECRET not in _dump(result.detail["trace"])
        assert _SECRET not in "\n".join(lines)

    def test_rewoo_execute_all_plans(self):
        tool = _Tool()
        agent = Agent("rewoo", tool.registry, model="mock/model")
        context = {
            ContextKeys.PLAN_BLUEPRINT: [
                {"plan_id": 1, "tool_name": "lookup", "tool_input": dict(_INPUT)}
            ],
        }
        with _Capture() as lines:
            delta = execute_all_plans(agent, context)
        tool.assert_got_real_input()
        assert _SECRET not in _dump(delta[ContextKeys.REWOO_TRACE])
        assert _SECRET not in "\n".join(lines)

    def test_native_fc_trace(self):
        tool = _Tool()
        llm = _ScriptedLLM(
            CompletionResponse(
                kind="calls",
                calls=(ModelToolCall(id="c1", name="lookup", arguments=dict(_INPUT)),),
            ),
            CompletionResponse(kind="final", text="done"),
        )
        agent = Agent(
            "native_fc",
            tools=tool.registry,
            model="mock/model",
            llm_interface=llm,
        )
        with _Capture() as lines:
            result = agent.run("q")
        tool.assert_got_real_input()
        assert [c.tool_name for c in tool_calls(result)] == ["lookup"]
        assert _SECRET not in json.dumps(result.detail["trace"], default=str)
        assert _SECRET not in _dump(result.outputs)
        assert _SECRET not in "\n".join(lines)

    @pytest.mark.parametrize(
        ("tool_input", "problem"),
        [
            ({"problem": "why", "api_key": _SECRET}, "why"),
            ({"problem": f"why {_SECRET}"}, f"why {_SECRET}"),
        ],
        ids=["undeclared-key", "inside-the-problem"],
    )
    def test_reasoning_react_reason_tool(self, tool_input, problem):

        registry = ToolRegistry()
        registry.register_function(lambda q: "x", name="noop", description="No-op")

        class _OneCall(PromptGroundedLLM):
            """Selects ``reason`` once; after its observation it only stops."""

            def _grounded(self, name: str, text: str) -> object | None:
                if "[Step 1]" in text:
                    return True if name == "should_terminate" else None
                return {"tool_name": "reason", "tool_input": tool_input}.get(name)

        llm = _OneCall(default_response="done")
        agent = Agent(
            "reasoning_react",
            registry,
            model="mock/model",
            max_iterations=4,
            llm_interface=llm,
        )
        problems: list[str] = []

        def solve(text: str) -> RunResult:
            problems.append(text)
            return RunResult(status=Status.OK, answer="solved")

        with (
            patch.object(getattr(agent, "agent", agent), "_solve", side_effect=solve),
            _Capture() as lines,
        ):
            result = agent.run("Question")
        assert problems == [problem]  # the engine gets the declared argument
        assert _SECRET not in json.dumps(result.detail["trace"], default=str)
        assert _SECRET not in _dump(result.outputs)
        # the engine's DEBUG line of a field extraction prints the model's reply,
        # as for every graph tool: no line of the call itself carries the value
        assert not [
            line
            for line in lines
            if _SECRET in line
            and "fsm_llm.engine.kinds.conversation.fields" not in line
        ]


class TestApprovalSummary:
    """SEC-06: the approval context summary drops secret-looking entries."""

    def test_summary_drops_forbidden_parameters_stay_raw(self):
        seen: list[ApprovalRequest] = []

        def approve(request: ApprovalRequest) -> bool:
            seen.append(request)
            return True

        hitl = HumanInTheLoop(approval_callback=approve)
        call = ToolCall(tool_name="send", parameters=dict(_INPUT))
        context = {
            "task": "send it",
            "password": "hunter2",
            "profile": {"name": "Bob", "api_key": _SECRET},
        }
        with _Capture() as lines:
            assert hitl.request_approval(call, context) is True
        summary = seen[0].context_summary
        assert "password" not in summary
        assert summary["task"] == "send it"
        assert summary["profile"]["name"] == "Bob"
        assert "hunter2" not in _dump(summary)
        assert _SECRET not in _dump(summary)
        # D-016: the approver must see the exact call.
        assert seen[0].parameters == _INPUT
        assert _SECRET not in "\n".join(lines)


_FALLBACK_SECRET = "sk-live-ABCDEF1234567890abcdef"


def _debug_lines(action: Any) -> list[str]:
    from fsm_llm.logging import logger

    captured: list[str] = []
    logger.enable("fsm_llm")
    sink_id = logger.add(lambda m: captured.append(str(m)), level="DEBUG")
    try:
        action()
    finally:
        logger.remove(sink_id)
        logger.disable("fsm_llm")
    return captured


class TestFallbackLogsRedacted:
    def test_single_param_fallback(self):
        def login(api_key: str) -> str:
            return "ok"

        registry = ToolRegistry()
        registry.register_function(login, name="login", description="d")
        lines = _debug_lines(
            lambda: registry.execute(
                ToolCall(tool_name="login", parameters={"key": _FALLBACK_SECRET})
            )
        )
        assert any("kwarg mismatch" in line for line in lines)
        assert not any(_FALLBACK_SECRET in line for line in lines)

    def test_positional_mapping_fallback(self):
        def login(api_key: str, region: str = "eu") -> str:
            return "ok"

        registry = ToolRegistry()
        registry.register_function(login, name="login", description="d")
        lines = _debug_lines(
            lambda: registry.execute(
                ToolCall(tool_name="login", parameters={"key": _FALLBACK_SECRET})
            )
        )
        assert any("positional mapping" in line for line in lines)
        assert not any(_FALLBACK_SECRET in line for line in lines)


_SEED = {
    "api_key": "sk-live-SECRET123456789",
    "db_password": "hunter2-hunter2",
    "city": "Paris",
}


class TestOutputsOfAnAgentRunKeepNoSecret:
    """``RunResult.outputs`` of an ``Agent`` is the public context (D-006 of plan f2de25c6) and so holds no
    internal-prefixed and no secret-looking entry (``is_forbidden_context_entry``; step 9.3, D-052). A caller's
    ``initial_context`` may name its own credentials (an agent is in process), the result must not hand them back:
    the executable path prints ``outputs`` (``fsm-llm-run``), the workflow step maps them into its context."""

    def test_a_secret_seed_does_not_come_back_in_the_outputs(self):
        agent = Agent("react", _search_tools(), llm_interface=ScriptedModel())
        result = agent.run("find it", initial_context=dict(_SEED))
        assert result.outputs["city"] == "Paris"  # a public seed key stays
        assert "api_key" not in result.outputs
        assert "db_password" not in result.outputs
        assert "SECRET123456789" not in _dump(result.model_dump(mode="json"))
        assert "hunter2" not in _dump(result.model_dump(mode="json"))

    def test_a_secret_looking_value_under_a_plain_name_is_dropped_too(self):
        # the value-shape layer: a `*_key` name with a key-shaped value
        result = Agent("react", _search_tools(), llm_interface=ScriptedModel()).run(
            "find it", initial_context={"note_token": _SECRET, "city": "Paris"}
        )
        assert "note_token" not in result.outputs

    def test_the_executable_result_and_the_cli_report_carry_none(self):
        from fsm_llm.engine.context import RunContext
        from fsm_llm.engine.executables import ExecutableRegistry
        from fsm_llm.run_cli import _report, _show

        registry = ExecutableRegistry()
        assert not registry.load_sources().failed
        executable = registry.get("debate")
        result = executable.run(
            {"task": "summarise the text", "initial_context": dict(_SEED)},
            context=RunContext(llm_interface=ScriptedModel()),
        )
        assert result.status is Status.OK
        assert result.outputs["city"] == "Paris"
        report = _report(executable, result, "mock", 0.1)
        text = _dump(report) + _show(report)
        for secret in ("SECRET123456789", "hunter2", "api_key", "db_password"):
            assert secret not in text

    def test_a_swarm_hands_none_back_either(self):
        from fsm_llm.agents.swarm import SwarmAgent

        member = Agent("react", _search_tools(), llm_interface=ScriptedModel())
        result = SwarmAgent({"a": member}, entry_agent="a").run(
            "find it", initial_context=dict(_SEED)
        )
        assert "api_key" not in result.outputs and "db_password" not in result.outputs
        assert result.outputs["city"] == "Paris"


def _search_tools() -> ToolRegistry:
    from tests import pattern_runs as runs

    return runs._tools()
