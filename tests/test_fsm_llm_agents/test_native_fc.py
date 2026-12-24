"""Tests for native_fc agent (provider-native tool calling).

The agent is an FSM run by core (plan 944e2692 step 16, D-009, D-028): every
model turn is a core completion state. The loop tests inject a scripted
``LLMInterface`` through ``llm_interface=`` (the seam that replaced
``complete_fn``); the argument-shape tests stub the one provider binding
``fsm_llm.llm.providers.litellm.completion`` under the agent's own ``LiteLLMInterface``. The
request rules (tools XOR response_format, Ollama preparation, seed, reply
normalisation) are core's and tested in ``tests/test_fsm_llm/test_llm_complete.py``;
the request bytes are pinned by ``test_native_fc_golden.py``.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm.agents import Agent, ToolRegistry, tool
from fsm_llm.agents.constants import (
    ContextKeys,
    NativeFCContextKeys,
    StopReason,
)
from fsm_llm.agents.outcome import _output_response_format
from fsm_llm.core.definitions import (
    AgentError,
    CompletionResponse,
    ModelToolCall,
)
from fsm_llm.testing import final_reply
from fsm_llm.tools import ToolCall
from tests.agent_reads import run_outcome, tool_calls, trace_of
from tests.test_fsm_llm.test_llm_state import _ScriptedLLM
from tests.test_fsm_llm_agents import test_native_fc_golden as golden


@tool
def weather(city: str) -> str:
    """Get weather for a city."""
    return f"sunny in {city}"


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(weather._tool_definition)
    return reg


def _calls(*calls: tuple[str, dict[str, Any]], text: str | None = None) -> Any:
    """A ``calls`` reply: ``(name, arguments)`` pairs, ids ``c1``, ``c2``..."""
    return CompletionResponse(
        kind="calls",
        text=text,
        calls=tuple(
            ModelToolCall(id=f"c{i}", name=name, arguments=args)
            for i, (name, args) in enumerate(calls, start=1)
        ),
    )


_MALFORMED = CompletionResponse(kind="malformed")


def _agent(llm: Any, *, registry: ToolRegistry | None = None, **config: Any) -> Agent:
    return Agent(
        "native_fc",
        tools=registry or _registry(),
        model="mock/model",
        **config,
        llm_interface=llm,
    )


# ---------------------------------------------------------------------------
# Provider-binding stub (argument shapes a scripted interface cannot carry)
# ---------------------------------------------------------------------------


def _provider_reply(content: Any = None, calls: list[Any] | None = None) -> Any:
    """A provider reply read by attribute, like litellm's: any argument value."""
    tool_calls = [
        SimpleNamespace(
            id=call_id, function=SimpleNamespace(name=name, arguments=arguments)
        )
        for call_id, name, arguments in calls or []
    ]
    message = SimpleNamespace(content=content, tool_calls=tool_calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def _stub_provider(
    monkeypatch: pytest.MonkeyPatch, *replies: Any
) -> list[dict[str, Any]]:
    """Patch core's one ``completion`` binding; return the recorded requests."""
    sent: list[dict[str, Any]] = []
    queue = list(replies)

    def fake(**kwargs: Any) -> Any:
        sent.append(kwargs)
        return queue.pop(0)

    monkeypatch.setattr("fsm_llm.llm.providers.litellm.completion", fake)
    monkeypatch.setattr(
        "fsm_llm.llm.providers.litellm.get_supported_openai_params",
        lambda **_: ["response_format", "tools", "tool_choice"],
    )
    return sent


# ---------------------------------------------------------------------------
# Construction and API (kept)
# ---------------------------------------------------------------------------


class _Answer(BaseModel):
    findings_count: int
    needs_explore: bool


_VALID_PAYLOAD = '{"findings_count": 3, "needs_explore": false}'


class TestOutputResponseFormatHelper:
    """``base.helpers._output_response_format`` is the single envelope builder shared by
    ``_init_context`` (which the native repair state reads) and Pass 2.
    """

    def test_none_schema_returns_none(self):
        assert _output_response_format(None) is None

    def test_non_pydantic_object_returns_none(self):
        assert _output_response_format(object()) is None


# ---------------------------------------------------------------------------
# The model loop (ported from the private loop to the FSM run)
# ---------------------------------------------------------------------------


class TestTerminalConstrainedDecoding:
    """After the loop, when a
    schema is configured and the free-text answer does not validate, make
    EXACTLY ONE extra completion carrying ``response_format`` and NO tools.
    """

    def test_repair_can_rescue_an_empty_final_answer(self):
        """The measured live failure: Ollama returns empty content on the final
        turn. Success is decided AFTER the repair, so the rescue counts."""
        llm = _ScriptedLLM(final_reply(""), final_reply(_VALID_PAYLOAD))
        agent = _agent(llm, output_schema=_Answer)
        result = agent.run("q")
        assert result.answer == _VALID_PAYLOAD
        assert result.success is True


class TestMalformedToolCallDegrades:
    """A provider that garbles ONE tool-call turn (core returns
    ``kind="malformed"``) must not delete the run's trace and answer. A
    genuine outage (core raises) still ends the run.
    """

    def test_the_already_populated_trace_and_answer_survive(self):
        llm = _ScriptedLLM(
            _calls(("weather", {"city": "Oslo"}), text="checking the weather"),
            _MALFORMED,
        )
        agent = _agent(llm, max_iterations=6)
        result = agent.run("q")

        assert [c.tool_name for c in tool_calls(result)] == ["weather"]
        assert result.success is False
        assert result.detail["stop_reason"] == StopReason.NO_RESULT
        assert len(llm.requests) == 2


# ---------------------------------------------------------------------------
# On core (plan 944e2692 step 16; RED on the parent commit ced9eb5)
# ---------------------------------------------------------------------------


class TestRunsOnCore:
    def test_requests_carry_the_interface_timeout(self, monkeypatch):
        """D-009: a native request now has core's per-call timeout (120 s by
        default). Parent: no ``timeout`` key (no bound on a hung provider)."""
        sent = _stub_provider(monkeypatch, _provider_reply("done"))

        Agent("native_fc", _registry(), model="mock/model").run("q")

        assert sent[0]["timeout"] == 120.0


class TestSuccessSeam:
    """D-028: the one seam honours a handler-recorded ``no_result``."""

    def test_recorded_no_result_beats_a_traced_tool_call(self):
        """Parent: a run with a tool call read as ``(True, "answered")``."""
        trace = trace_of("weather", total_iterations=2)
        outcome = run_outcome(
            {ContextKeys.FORCED_STOP_REASON: StopReason.NO_RESULT},
            trace,
            [NativeFCContextKeys.ANSWER],
        )
        assert outcome == (False, StopReason.NO_RESULT)


_K = NativeFCContextKeys


_SECRET = "sk-test-0123456789abcdef0123456789abcdef"


class _FakeClock:
    """Stands in for the ``time`` of ``fsm_llm.engine.api``; each model call costs time."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def _native(**config: Any) -> Agent:
    settings: dict[str, Any] = {"model": "gpt-4o-mini", "max_iterations": 5, **config}
    return Agent("native_fc", golden._registry(), **settings)


class TestRawArgumentsStayOut:
    def test_a_refused_turn_keeps_no_reply(self, monkeypatch):
        recorder = golden._Recorder([golden._calls(("c", "", {"api_key": _SECRET}))])
        for binding in golden._BINDINGS:
            monkeypatch.setattr(binding, recorder)
        result = _native().run("t")
        assert result.detail["stop_reason"] == "no_result"
        assert _SECRET not in json.dumps(result.outputs, default=str)


class TestSystemPolicyType:
    def test_a_callable_in_the_old_complete_fn_slot_is_refused(self):
        def legacy_complete(*args: Any) -> dict[str, Any]:
            return {}

        with pytest.raises(TypeError, match="system_policy must be a str or None"):
            Agent(
                "native_fc",
                golden._registry(),
                model="m",
                system_policy=legacy_complete,
            )


def _scripted(monkeypatch: pytest.MonkeyPatch, script: list[Any]) -> golden._Recorder:
    recorder = golden._Recorder(script)
    for binding in golden._BINDINGS:
        monkeypatch.setattr(binding, recorder)
    return recorder


class TestSurvivingMutants:
    def test_m19_a_raising_registry_fails_the_run(self, monkeypatch):
        class Broken(ToolRegistry):
            def execute(self, tool_call: ToolCall, *, gated: bool = False) -> Any:
                raise RuntimeError("registry broke its never-raise contract")

        registry = Broken()
        for tool_def in golden._registry().list_tools():
            registry.register(tool_def)
        recorder = _scripted(
            monkeypatch, [golden._calls(golden._PARIS), golden._final("x")]
        )
        agent = Agent("native_fc", registry, model="gpt-4o-mini")
        with pytest.raises(AgentError, match="never-raise"):
            agent.run("t")
        assert len(recorder.requests) == 1
