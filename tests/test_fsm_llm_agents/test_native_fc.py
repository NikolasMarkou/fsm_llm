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
from tests.conftest import bind_api_clock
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


class TestSystemPolicy:
    """Standing instructions go in the SYSTEM message, not the user turn.

    Measured on `ollama_chat/qwen3.5:4b` (see decisions.md D-021 of plan
    bf7ffe24): a role prompt delivered entirely in the user turn
    produced ZERO writes in 5/5 dispatches; the same text with its standing
    half moved here produced 4/5. These tests pin the seam: the no-policy path
    is the base prompt and the policy, when set, lands in the system message
    and nowhere else.
    """

    @staticmethod
    def _first_request(agent, llm, task="q"):
        agent.run(task)
        return llm.requests[0].messages

    def _agent(self, llm, **kwargs):
        return Agent(
            "native_fc", _registry(), model="mock/model", llm_interface=llm, **kwargs
        )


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


class TestSuccessSignal:
    """DECISION plan-2026-07-21T191807-bf7ffe24/D-005 (carried by D-027 of plan
    944e2692): ``success`` must distinguish a working run from a doomed one.
    The old ``bool(answer) or bool(trace_calls)`` reported True on three live
    runs that wrote nothing and answered nothing.
    """


class TestTerminalConstrainedDecoding:
    """DECISION plan-2026-07-21T191807-bf7ffe24/D-002: after the loop, when a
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


class TestForcedFinalTool:
    """DECISION plan-2026-07-23T073649-bb230f18/D-003 (carried by D-027 of plan
    944e2692): when ``force_final_tool`` is set and the loop never called that
    tool, the agent makes EXACTLY ONE post-loop model turn with ``tool_choice``
    pinned to that function, so the MODEL itself emits the write, run through
    ``self.tools.execute``. Default ``None`` adds no turn.
    """


class TestMalformedToolCallDegrades:
    """DECISION plan-2026-07-21T191807-bf7ffe24/D-016 (carried by D-027 of plan
    944e2692): a provider that garbles ONE tool-call turn (core returns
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


class TestMalformedArgumentsAreNotExecuted:
    """REACT-11 (D-025 of plan 06a5ec0a, carried by D-027 of plan 944e2692): a
    tool call whose arguments are not a JSON object makes the whole turn
    malformed in core: no call of it runs, the loop ends, the trace is kept.
    Driven through the agent's own ``LiteLLMInterface`` with the provider
    binding stubbed, so the arguments arrive exactly as a provider sends them.
    """

    @staticmethod
    def _counting_registry() -> tuple[ToolRegistry, list[dict]]:
        invocations: list[dict] = []

        def ping(note: str = "") -> str:
            """Record a call."""
            invocations.append({"note": note})
            return f"pong {note}"

        reg = ToolRegistry()
        reg.register_function(ping, name="ping", description="Record a call.")
        return reg, invocations

    @staticmethod
    def _agent(reg: ToolRegistry, **config: Any) -> Agent:
        return Agent("native_fc", tools=reg, model="mock/model", **config)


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


class TestRunToolsFinishesPastTheDeadline:
    """Each model call costs 1.2 s of a 1.0 s budget, so the deadline passes
    during the first calls turn. e1f63a9 ran that turn's tools; with
    ``RUN_TOOLS`` removed from ``SECONDS_EXEMPT`` the run raised before."""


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


def _timed_recorder(
    monkeypatch: pytest.MonkeyPatch, script: list[Any], seconds: float
) -> golden._Recorder:
    clock = _FakeClock()
    bind_api_clock(monkeypatch, clock)
    recorder = golden._Recorder(script)

    def call(**kwargs: Any) -> Any:
        clock.now += seconds
        return recorder(**kwargs)

    for binding in golden._BINDINGS:
        monkeypatch.setattr(binding, call)
    return recorder


def _native(**config: Any) -> Agent:
    settings: dict[str, Any] = {"model": "gpt-4o-mini", "max_iterations": 5, **config}
    return Agent("native_fc", golden._registry(), **settings)


class TestPostLoopTurnsFinishPastTheDeadline:
    """Each call costs 0.6 s of a 1.0 s budget, the loop ends with a final answer at 1.2 s. The
    forced write and the repair still run and the answer ships (D-032 of plan 944e2692, carried by
    the ``seconds_exempt_states`` of ``FsmInstance.arun``; step 9.1 of plan f2de25c6, D-050)."""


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
