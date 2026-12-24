"""The native function-calling graph (plan 944e2692 step 15, D-009; handler-free since plan
86494fb1 step 5).

``tests.pattern_fsms.build_native_fc_fsm`` (the file over ``native_fc_options``) is the graph of ``native_fc agent``: ``call_model`` (llm
state with tools), ``run_tools`` (a ``call`` state applying a private primitive of
``native_fc_turns``), optional ``force_final``/``run_forced`` and ``repair``/``check_repair``,
``conclude``. ``_run`` drives it on a bare ``API`` with the agent's own context and primitives;
the request bytes are pinned by ``test_native_fc_golden.py`` through the agent.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm import API
from fsm_llm.agents import Agent, ToolRegistry
from fsm_llm.agents.constants import (
    ContextKeys,
    NativeFCContextKeys,
    NativeFCStates,
    NativeLoopEnd,
    StopReason,
)
from fsm_llm.agents.native_fc_turns import (
    run_turn,
)
from fsm_llm.agents.outcome import run_owned_keys
from fsm_llm.agents.pattern_graph import graph_api_kwargs, graph_run_output_keys
from fsm_llm.core.definitions import CompletionResponse
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.testing import final_reply, tool_call_reply
from tests.agent_reads import fsm_for_run
from tests.pattern_fsms import build_native_fc_fsm
from tests.test_fsm_llm.test_llm_state import _ScriptedLLM

_K = NativeFCContextKeys
_S = NativeFCStates


# --------------------------------------------------------------
# Real tools, recorded calls
# --------------------------------------------------------------


class _Tools:
    """A registry of real-signature tools that records every call it runs."""

    def __init__(self) -> None:
        self.log: list[tuple[str, dict[str, Any]]] = []
        self.registry = ToolRegistry()

        def add(a: int, b: int) -> int:
            """Add two integers."""
            self.log.append(("add", {"a": a, "b": b}))
            return a + b

        def lookup(word: str) -> str:
            """Look a word up in the dictionary."""
            self.log.append(("lookup", {"word": word}))
            return f"{word}: a word"

        def login(user: str, password: str) -> str:
            """Log a user in."""
            self.log.append(("login", {"user": user, "password": password}))
            return f"{user} logged in"

        def broken(reason: str) -> str:
            """A tool that always fails."""
            self.log.append(("broken", {"reason": reason}))
            raise RuntimeError(f"cannot: {reason}")

        def write_note(text: str) -> str:
            """Save a note with the final findings."""
            self.log.append(("write_note", {"text": text}))
            return f"saved {len(text)} chars"

        for fn in (add, lookup, login, broken, write_note):
            self.registry.register_function(fn)

    def names(self) -> list[str]:
        return [name for name, _ in self.log]


class _Answer(BaseModel):
    """The output schema of the repair tests."""

    answer: str


_MALFORMED = CompletionResponse(kind="malformed")


def _run(
    tools: _Tools,
    llm: _ScriptedLLM,
    *,
    task: str = "What is 2 + 3?",
    max_tool_turns: int = 5,
    force_final_tool: str | None = None,
    repair: bool = False,
    extra_context: dict[str, Any] | None = None,
) -> tuple[API, str, list[Any]]:
    """Run the graph through core to its terminal; return the run."""
    agent = Agent(
        "native_fc",
        tools.registry,
        model="m",
        max_iterations=max_tool_turns,
        force_final_tool=force_final_tool,
        output_schema=_Answer if repair else None,
        llm_interface=llm,
    )
    # the pieces ``Agent`` joins for one run: the FSM, the filtered caller context under the seed, the tools
    inner = agent
    caller = filter_caller_inputs(
        extra_context,
        side=InputSide.IN_PROCESS,
        source="initial_context",
        owned=run_owned_keys(graph_run_output_keys(inner.envelope)),
    )
    fsm = fsm_for_run(agent, task, extra_context)
    context = inner._seed(task, caller)
    api = API.from_definition(fsm, llm_interface=llm, **graph_api_kwargs(inner))
    conv_id, greeting = api.start_conversation(context)
    assert greeting == ""
    steps = list(api.run_until_terminal(conv_id, max_steps=40))
    assert api.has_conversation_ended(conv_id)
    return api, conv_id, steps


def _context(api: API, conv_id: str) -> dict[str, Any]:
    return api.fsm_manager.get_complete_conversation(conv_id)["collected_data"]


def _traced(context: dict[str, Any]) -> list[tuple[str, Any]]:
    return [
        (step["action"].split("(")[0], step["tool_input"])
        for step in context[ContextKeys.AGENT_TRACE]
    ]


def _schemas() -> list[dict[str, Any]]:
    return _Tools().registry.get_json_schemas()


# --------------------------------------------------------------
# Definition
# --------------------------------------------------------------


_SHAPES = [
    pytest.param({}, id="loop-only"),
    pytest.param({"force_final_tool": "write_note"}, id="forced"),
    pytest.param({"repair": True}, id="repair"),
    pytest.param({"force_final_tool": "write_note", "repair": True}, id="both"),
]


class TestDefinition:
    def test_no_state_can_block(self, subtests) -> None:
        """A model turn leaves unconditionally; a call state's last edge reads only the
        call status, and a failed call goes to ``conclude``, which always leaves for an outcome."""
        for param_set in _SHAPES:
            (options,) = param_set.values
            with subtests.test(msg=param_set.id, options=options):
                fsm = build_native_fc_fsm(_schemas(), instructions="s", **options)
                for state in fsm["states"].values():
                    if not state["transitions"]:
                        continue
                    last = max(
                        state["transitions"], key=lambda t: t.get("priority", 100)
                    )
                    if "llm" in state or state["id"] == _S.CONCLUDE:
                        assert not last.get("conditions"), state["id"]
                        continue
                    assert state["call"]["on_failure"] == _S.CONCLUDE
                    (condition,) = last["conditions"]
                    reads = json.dumps(condition["logic"])
                    assert reads.count('"var"') == 1 and '"call_result.status"' in reads


# --------------------------------------------------------------
# The turns, through a scripted interface
# --------------------------------------------------------------


class TestModelLoop:
    def test_failed_tool_is_shown_to_the_model_as_failed(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(
            tool_call_reply(("broken", {"reason": "disk full"})), final_reply("no")
        )
        _run(tools, llm)
        tool_message = llm.requests[1].messages[-1]
        assert tool_message["role"] == "tool"
        assert tool_message["content"].startswith("[TOOL FAILED] Error: ")
        assert "disk full" in tool_message["content"]

    def test_trace_is_redacted_but_the_tool_gets_the_real_arguments(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(
            tool_call_reply(("login", {"user": "ann", "password": "hunter2"})),
            final_reply("ok"),
        )
        api, conv_id, _ = _run(tools, llm)
        assert tools.log == [("login", {"user": "ann", "password": "hunter2"})]
        (step,) = _context(api, conv_id)[ContextKeys.AGENT_TRACE]
        assert step["tool_input"] == {"user": "ann", "password": "<redacted>"}
        assert "hunter2" not in step["action"]
        assert "hunter2" not in json.dumps(step["tool_input"])

    def test_empty_final_answer_is_no_result(self) -> None:
        tools = _Tools()
        api, conv_id, _ = _run(tools, _ScriptedLLM(final_reply(None)))
        data = api.get_data(conv_id)
        assert data[_K.LOOP_END] == NativeLoopEnd.FINAL
        assert data[_K.ANSWER] == ""
        assert data[ContextKeys.FORCED_STOP_REASON] == StopReason.NO_RESULT


class TestRunTurn:
    """``run_turn`` checks the whole turn before any call runs."""

    def _context(self, *calls: Any, turns: int = 1) -> dict[str, Any]:
        return {
            _K.MODEL_REPLY: {
                "status": "ok",
                "value": {"text": None, "calls": list(calls)},
            },
            _K.TRANSCRIPT: [{"role": "user", "content": "task"}],
            _K.TRACE: [],
            "turns": turns,
        }

    def _turn(
        self, tools: ToolRegistry, context: dict[str, Any], limit: int = 5
    ) -> dict[str, Any]:
        return run_turn(
            context,
            tools=tools,
            max_tool_turns=limit,
            force_final_tool=None,
            parse_structured=None,
        )

    def test_one_unrunnable_call_runs_none_of_the_turn(self, subtests) -> None:
        for bad in [
            {"id": "c2", "name": "add", "arguments": "[1, 2]"},
            {"id": "c2", "name": "add", "arguments": None},
            {"id": "c2", "name": "", "arguments": {}},
            "add",
        ]:
            with subtests.test(bad=bad):
                tools = _Tools()
                good = {"id": "c1", "name": "lookup", "arguments": {"word": "x"}}
                context = self._context(good, bad)
                delta = self._turn(tools.registry, context)
                assert tools.log == []
                assert delta[_K.LOOP_END] == NativeLoopEnd.MALFORMED
                assert delta[_K.TRANSCRIPT] == context[_K.TRANSCRIPT]
                assert delta[_K.TRACE] == []

    def test_the_turn_limit_ends_the_loop(self) -> None:
        tools = _Tools()
        call = {"id": "c1", "name": "add", "arguments": {"a": 1, "b": 1}}
        delta = self._turn(tools.registry, self._context(call, turns=4), limit=5)
        assert delta[_K.LOOP_END] == "" and delta[_K.STOP] == ""
        delta = self._turn(tools.registry, self._context(call, turns=4), limit=4)
        assert delta[_K.LOOP_END] == NativeLoopEnd.EXHAUSTED
        assert delta[_K.STOP] == StopReason.MAX_ITERATIONS.value
