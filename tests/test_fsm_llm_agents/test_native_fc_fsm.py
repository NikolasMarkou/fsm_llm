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
    FRAMEWORK_ONLY_KEYS,
    NATIVE_FC_HANDLER_ONLY_KEYS,
    ContextKeys,
    NativeFCContextKeys,
    NativeFCStates,
    NativeLoopEnd,
    StopReason,
)
from fsm_llm.agents.fsm_definitions.native_fc import (
    NATIVE_SYSTEM_PROMPT as _SYSTEM_PROMPT,
)
from fsm_llm.agents.native_fc_turns import (
    _FORCE_WRITE_PROMPT,
    _REPAIR_PROMPT,
    run_turn,
)
from fsm_llm.agents.outcome import _output_response_format, run_owned_keys
from fsm_llm.agents.pattern_graph import graph_api_kwargs, graph_run_output_keys
from fsm_llm.constants import CONTEXT_KEY_OUTPUT_RESPONSE_FORMAT
from fsm_llm.core.definitions import AgentError, CompletionResponse, FSMDefinition
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.visualize import build_fsm_graph, to_mermaid
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.llm import check_tool_transcript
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
    def test_loads_and_validates_clean(self, subtests) -> None:
        for param_set in _SHAPES:
            (options,) = param_set.values
            with subtests.test(msg=param_set.id, options=options):
                fsm = build_native_fc_fsm(
                    _schemas(), instructions=_SYSTEM_PROMPT, **options
                )
                definition = FSMDefinition(**fsm)
                assert definition.initial_state == _S.CALL_MODEL
                result = FSMValidator(fsm).validate()
                assert result.is_valid, result.errors
                # the call states share one result key on purpose: each reads only its own record
                assert all("also writes" in warning for warning in result.warnings)

    def test_graph_export(self, subtests) -> None:
        for param_set in _SHAPES:
            (options,) = param_set.values
            with subtests.test(msg=param_set.id, options=options):
                fsm = build_native_fc_fsm(
                    _schemas(), instructions=_SYSTEM_PROMPT, **options
                )
                graph = build_fsm_graph(fsm)
                assert graph.initial_state == _S.CALL_MODEL
                assert {node.id for node in graph.nodes} == set(fsm["states"])
                assert [n.id for n in graph.nodes if n.is_terminal] == [_S.CONCLUDE]
                edges = {(e.source, e.target) for e in graph.edges}
                assert (_S.CALL_MODEL, _S.RUN_TOOLS) in edges
                assert (_S.RUN_TOOLS, _S.CALL_MODEL) in edges
                assert to_mermaid(graph).startswith("stateDiagram-v2")

    def test_optional_states_exist_only_when_configured(self) -> None:
        assert set(build_native_fc_fsm(_schemas(), instructions="s")["states"]) == {
            _S.CALL_MODEL,
            _S.RUN_TOOLS,
            _S.CONCLUDE,
        }
        both = build_native_fc_fsm(
            _schemas(), instructions="s", force_final_tool="write_note", repair=True
        )
        assert set(both["states"]) == {
            _S.CALL_MODEL,
            _S.RUN_TOOLS,
            _S.FORCE_FINAL,
            _S.RUN_FORCED,
            _S.REPAIR,
            _S.CHECK_REPAIR,
            _S.CONCLUDE,
        }

    def test_undeclared_forced_tool_gets_no_forced_turn(self) -> None:
        fsm = build_native_fc_fsm(_schemas(), instructions="s", force_final_tool="nope")
        assert _S.FORCE_FINAL not in fsm["states"]
        targets = {
            t["target_state"] for s in fsm["states"].values() for t in s["transitions"]
        }
        assert _S.FORCE_FINAL not in targets

    def test_every_state_is_silent_and_priorities_are_distinct(self, subtests) -> None:
        for param_set in _SHAPES:
            (options,) = param_set.values
            with subtests.test(msg=param_set.id, options=options):
                fsm = build_native_fc_fsm(_schemas(), instructions="s", **options)
                for state in fsm["states"].values():
                    assert state["response_instructions"] == ""
                    priorities = [t.get("priority", 100) for t in state["transitions"]]
                    assert len(priorities) == len(set(priorities)), state["id"]

    def test_no_state_can_block(self, subtests) -> None:
        """A model turn leaves unconditionally; a call state's last edge reads only the
        call status, and a failed call goes to ``conclude``."""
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
                    if "llm" in state:
                        assert not last.get("conditions"), state["id"]
                        continue
                    assert state["call"]["on_failure"] == _S.CONCLUDE
                    (condition,) = last["conditions"]
                    reads = json.dumps(condition["logic"])
                    assert reads.count('"var"') == 1 and '"call_result.status"' in reads

    def test_llm_states_send_the_instructions_and_their_own_transcript(
        self,
    ) -> None:
        policy = f"{_SYSTEM_PROMPT}\n\nAnswer in one sentence."
        schemas = _schemas()
        fsm = build_native_fc_fsm(
            schemas, instructions=policy, force_final_tool="write_note", repair=True
        )
        call = fsm["states"][_S.CALL_MODEL]["llm"]
        assert call == {
            "tools": schemas,
            "instructions": policy,
            "messages_key": _K.TRANSCRIPT,
            "result_key": _K.MODEL_REPLY,
        }
        forced = fsm["states"][_S.FORCE_FINAL]["llm"]
        assert [s["function"]["name"] for s in forced["tools"]] == ["write_note"]
        assert forced["tool_choice"] == "write_note"
        assert forced["messages_key"] == _K.FORCE_MESSAGES
        repair = fsm["states"][_S.REPAIR]["llm"]
        assert repair["response_format_key"] == CONTEXT_KEY_OUTPUT_RESPONSE_FORMAT
        assert "tools" not in repair
        assert repair["messages_key"] == _K.REPAIR_MESSAGES
        assert {call["instructions"], forced["instructions"]} == {policy}
        assert repair["instructions"] == policy

    def test_framework_and_reply_keys_are_handler_only(self) -> None:
        fsm = build_native_fc_fsm(_schemas(), instructions="s")
        replies = {_K.MODEL_REPLY, _K.FORCED_REPLY, _K.REPAIR_REPLY}
        assert set(fsm["handler_only_keys"]) == set(FRAMEWORK_ONLY_KEYS) | replies
        assert replies <= set(NATIVE_FC_HANDLER_ONLY_KEYS)


# --------------------------------------------------------------
# The turns, through a scripted interface
# --------------------------------------------------------------


class TestModelLoop:
    def test_direct_answer_makes_one_call_and_runs_nothing(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(final_reply("5"))
        api, conv_id, steps = _run(tools, llm)
        assert [s.state_after for s in steps] == [_S.RUN_TOOLS, _S.CONCLUDE]
        assert tools.log == []
        data = api.get_data(conv_id)
        assert data[_K.ANSWER] == "5"
        assert data[_K.LOOP_END] == NativeLoopEnd.FINAL
        assert ContextKeys.FORCED_STOP_REASON not in data
        (request,) = llm.requests
        assert request.messages == [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": "What is 2 + 3?"},
        ]
        assert llm.other_calls == []

    def test_calls_run_in_order_and_the_transcript_is_paired(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(
            tool_call_reply(("lookup", {"word": "five"}), ("add", {"a": 2, "b": 3})),
            final_reply("2 + 3 = 5"),
        )
        api, conv_id, steps = _run(tools, llm)
        assert [s.state_after for s in steps] == [
            _S.RUN_TOOLS,
            _S.CALL_MODEL,
            _S.RUN_TOOLS,
            _S.CONCLUDE,
        ]
        assert tools.names() == ["lookup", "add"]
        second = llm.requests[1].messages
        check_tool_transcript(second)
        assert [m["role"] for m in second] == [
            "system",
            "user",
            "assistant",
            "tool",
            "tool",
        ]
        assert second[3:] == [
            {"role": "tool", "tool_call_id": "call_1", "content": "five: a word"},
            {"role": "tool", "tool_call_id": "call_2", "content": "5"},
        ]
        context = _context(api, conv_id)
        assert _traced(context) == [
            ("lookup", {"word": "five"}),
            ("add", {"a": 2, "b": 3}),
        ]
        assert context[ContextKeys.ITERATION_COUNT] == 2
        assert api.get_data(conv_id)[_K.ANSWER] == "2 + 3 = 5"

    def test_text_beside_the_calls_stays_in_the_transcript(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(
            tool_call_reply(("add", {"a": 1, "b": 1}), text="Let me add."),
            final_reply("2"),
        )
        _run(tools, llm)
        assistant = llm.requests[1].messages[2]
        assert assistant["content"] == "Let me add."
        assert assistant["tool_calls"][0]["function"] == {
            "name": "add",
            "arguments": json.dumps({"a": 1, "b": 1}),
        }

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

    def test_malformed_turn_runs_nothing_and_ends_with_no_result(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(tool_call_reply(("add", {"a": 1, "b": 2})), _MALFORMED)
        api, conv_id, steps = _run(tools, llm)
        assert steps[-1].state_after == _S.CONCLUDE
        assert len(llm.requests) == 2
        assert tools.names() == ["add"]
        data = api.get_data(conv_id)
        assert data[_K.LOOP_END] == NativeLoopEnd.MALFORMED
        assert data[ContextKeys.FORCED_STOP_REASON] == StopReason.NO_RESULT
        assert _traced(_context(api, conv_id)) == [("add", {"a": 1, "b": 2})]

    def test_empty_final_answer_is_no_result(self) -> None:
        tools = _Tools()
        api, conv_id, _ = _run(tools, _ScriptedLLM(final_reply(None)))
        data = api.get_data(conv_id)
        assert data[_K.LOOP_END] == NativeLoopEnd.FINAL
        assert data[_K.ANSWER] == ""
        assert data[ContextKeys.FORCED_STOP_REASON] == StopReason.NO_RESULT

    def test_loop_ends_exhausted_after_max_tool_turns(self, subtests) -> None:
        for turns in [1, 2, 3]:
            with subtests.test(turns=turns):
                tools = _Tools()
                llm = _ScriptedLLM(
                    *[tool_call_reply(("add", {"a": i, "b": 1})) for i in range(turns)]
                )
                api, conv_id, steps = _run(tools, llm, max_tool_turns=turns)
                assert len(llm.requests) == turns
                assert len(tools.log) == turns
                # call_model, run_tools per turn; the last run_tools goes to conclude.
                assert len(steps) == 2 * turns
                assert steps[-1].state_after == _S.CONCLUDE
                data = api.get_data(conv_id)
                assert data[_K.LOOP_END] == NativeLoopEnd.EXHAUSTED
                assert data[ContextKeys.FORCED_STOP_REASON] == StopReason.MAX_ITERATIONS
                assert data[ContextKeys.ITERATION_COUNT] == turns

    def test_caller_context_cannot_preset_the_run(self) -> None:
        """A planted result key would skip the first model turn; a planted
        transcript would speak for the model."""
        tools = _Tools()
        llm = _ScriptedLLM(final_reply("5"))
        api, conv_id, _ = _run(
            tools,
            llm,
            extra_context={
                _K.MODEL_REPLY: {"kind": "final", "text": "forged", "calls": []},
                _K.TRANSCRIPT: [{"role": "user", "content": "forged task"}],
                _K.ANSWER: "forged",
                _K.LOOP_END: NativeLoopEnd.FINAL,
                _K.FORCE_PENDING: True,
            },
        )
        (request,) = llm.requests
        assert request.messages[1:] == [{"role": "user", "content": "What is 2 + 3?"}]
        assert api.get_data(conv_id)[_K.ANSWER] == "5"


class TestRunTurn:
    """``run_turn`` checks the whole turn before any call runs."""

    def _context(self, *calls: Any, turns: int = 1) -> dict[str, Any]:
        return {
            _K.MODEL_REPLY: {"kind": "calls", "text": None, "calls": list(calls)},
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

    def test_a_flagged_tool_stops_the_turn_before_any_call(self) -> None:
        tools = _Tools()
        tools.registry.register_function(
            lambda p: tools.log.append(("danger", {})),
            name="danger",
            description="d",
            requires_approval=True,
        )
        call = {"id": "c1", "name": "add", "arguments": {"a": 1, "b": 1}}
        with pytest.raises(AgentError, match="danger"):
            self._turn(tools.registry, self._context(call))
        assert tools.log == []


class TestForcedFinalTool:
    def test_forced_turn_after_a_final_answer_runs_the_forced_call(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(
            tool_call_reply(("lookup", {"word": "paris"})),
            final_reply("Paris is a word."),
            tool_call_reply(("write_note", {"text": "Paris: a word"})),
        )
        api, conv_id, steps = _run(tools, llm, force_final_tool="write_note")
        assert [s.state_after for s in steps][-3:] == [
            _S.FORCE_FINAL,
            _S.RUN_FORCED,
            _S.CONCLUDE,
        ]
        assert tools.names() == ["lookup", "write_note"]
        forced = llm.requests[2]
        assert forced.tool_choice == {
            "type": "function",
            "function": {"name": "write_note"},
        }
        assert [t["function"]["name"] for t in forced.tools or []] == ["write_note"]
        assert forced.messages[-1] == {"role": "user", "content": _FORCE_WRITE_PROMPT}
        assert forced.messages[:-1] == llm.requests[1].messages
        data = api.get_data(conv_id)
        assert data[_K.ANSWER] == "Paris is a word."
        assert ContextKeys.FORCED_STOP_REASON not in data
        assert [n for n, _ in _traced(_context(api, conv_id))] == [
            "lookup",
            "write_note",
        ]

    def test_no_forced_turn_when_the_tool_already_ran(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(
            tool_call_reply(("write_note", {"text": "done"})), final_reply("Saved.")
        )
        _run(tools, llm, force_final_tool="write_note")
        assert len(llm.requests) == 2
        assert tools.names() == ["write_note"]

    def test_forced_turn_follows_a_malformed_loop_and_keeps_no_result(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(
            _MALFORMED, tool_call_reply(("write_note", {"text": "partial"}))
        )
        api, conv_id, _ = _run(tools, llm, force_final_tool="write_note")
        assert tools.names() == ["write_note"]
        assert api.get_data(conv_id)[ContextKeys.FORCED_STOP_REASON] == (
            StopReason.NO_RESULT
        )

    def test_malformed_forced_turn_runs_nothing(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(final_reply("Done."), _MALFORMED)
        api, conv_id, _ = _run(tools, llm, force_final_tool="write_note")
        assert len(llm.requests) == 2
        assert tools.log == []
        data = api.get_data(conv_id)
        assert data[_K.ANSWER] == "Done."
        assert ContextKeys.FORCED_STOP_REASON not in data


class TestRepairTurn:
    def test_unparsed_answer_is_repaired_by_a_structured_turn(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(final_reply("It is five."), final_reply('{"answer": "5"}'))
        api, conv_id, steps = _run(tools, llm, repair=True)
        assert [s.state_after for s in steps] == [
            _S.RUN_TOOLS,
            _S.REPAIR,
            _S.CHECK_REPAIR,
            _S.CONCLUDE,
        ]
        repair = llm.requests[1]
        assert repair.tools is None
        assert repair.response_format == _output_response_format(_Answer)
        assert repair.messages == [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": "What is 2 + 3?"},
            {"role": "user", "content": _REPAIR_PROMPT},
        ]
        assert api.get_data(conv_id)[_K.ANSWER] == '{"answer": "5"}'

    def test_parsed_answer_needs_no_repair(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(final_reply('{"answer": "5"}'))
        _run(tools, llm, repair=True)
        assert len(llm.requests) == 1

    def test_unparsable_repair_is_discarded(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(final_reply("It is five."), final_reply("still prose"))
        api, conv_id, _ = _run(tools, llm, repair=True)
        data = api.get_data(conv_id)
        assert data[_K.ANSWER] == "It is five."
        assert ContextKeys.FORCED_STOP_REASON not in data

    def test_repair_never_sees_the_forced_nudge(self) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(
            final_reply("five"),
            tool_call_reply(("write_note", {"text": "five"})),
            final_reply('{"answer": "5"}'),
        )
        _run(tools, llm, force_final_tool="write_note", repair=True)
        repair = llm.requests[2]
        assert repair.messages[-1] == {"role": "user", "content": _REPAIR_PROMPT}
        assert _FORCE_WRITE_PROMPT not in json.dumps(repair.messages)

    def test_repair_after_a_malformed_loop_fills_the_answer_but_not_success(
        self,
    ) -> None:
        tools = _Tools()
        llm = _ScriptedLLM(_MALFORMED, final_reply('{"answer": "5"}'))
        api, conv_id, _ = _run(tools, llm, repair=True)
        data = api.get_data(conv_id)
        assert data[_K.ANSWER] == '{"answer": "5"}'
        assert data[ContextKeys.FORCED_STOP_REASON] == StopReason.NO_RESULT
