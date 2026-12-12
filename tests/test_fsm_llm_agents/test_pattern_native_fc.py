"""The file-backed ``native_fc`` (plan a555dcfe step 12, D-021; handler-free since plan 86494fb1
step 5, D-008 and D-009).

``native_fc agent`` is thin on ``Agent``: the machine is
``patterns/native_fc.json`` (the full seven-state graph and two REMOVAL variants), and its three
``call`` states apply private primitives (``native_fc_turns``). A flagged tool is refused at
construction, at every run start and again before any call runs; ``hitl=`` stays a ``TypeError``.
``test_native_fc_golden.py`` holds the request bytes.
"""

from __future__ import annotations

import json
import time
from enum import Enum
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel

from fsm_llm.agents import Agent, create_agent, pattern_primitives
from fsm_llm.agents.constants import NativeFCContextKeys
from fsm_llm.agents.fsm_definitions import build_native_fc_fsm
from fsm_llm.agents.fsm_definitions.native_fc import (
    NATIVE_SYSTEM_PROMPT as _SYSTEM_PROMPT,
)
from fsm_llm.agents.fsm_definitions.native_fc import native_fc_options
from fsm_llm.agents.pattern_files import load_document, load_envelope
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable_instance import (
    InstantiationError,
    instantiate_body,
)
from fsm_llm.engine.context import (
    RunBudget,
    RunContext,
)
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.runtime import EventLog
from fsm_llm.testing import final_reply, tool_call_reply
from fsm_llm.tools import ToolRegistry, tool
from tests import pattern_runs as runs
from tests.agent_reads import fsm_for_run, tool_calls
from tests.test_fsm_llm.test_llm_state import _ScriptedLLM
from tests.test_fsm_llm_agents import test_native_fc_golden as golden

_K = NativeFCContextKeys


class _Out(BaseModel):
    answer: str


class _Color(Enum):
    """A module-level type, so the annotation of a tool resolves to its ``$defs`` entry."""

    RED = "red"


def _agent(llm: Any = None, **config: Any) -> Agent:
    return Agent(
        "native_fc",
        golden._registry(),
        model="mock-model",
        **config,
        llm_interface=llm or _ScriptedLLM(final_reply("done")),
    )


def _states(fsm: dict[str, Any]) -> list[str]:
    return list(fsm["states"])


def _edges(fsm: dict[str, Any], state: str) -> list[str]:
    return [t["target_state"] for t in fsm["states"][state].get("transitions", [])]


class TestNativeFcIsAPatternAgent:
    def test_hitl_is_refused_with_the_base_type_error_not_the_pattern_one(self):
        with pytest.raises((TypeError, AgentError), match=r"hitl|HumanInTheLoop"):
            Agent("native_fc", golden._registry(), hitl=runs._hitl())

    def test_the_fsm_of_a_run_is_the_builder_over_what_is_read_now(self):
        agent = _agent(force_final_tool="write_note", output_schema=_Out)
        agent.system_policy = "RULES"

        fsm = fsm_for_run(agent, "task", None)

        assert fsm == build_native_fc_fsm(
            golden._registry().get_json_schemas(),
            instructions=f"{_SYSTEM_PROMPT}\n\nRULES",
            force_final_tool="write_note",
            repair=True,
        )
        assert _states(fsm) == [
            "call_model",
            "run_tools",
            "force_final",
            "run_forced",
            "repair",
            "check_repair",
            "conclude",
        ]
        assert fsm["states"]["repair"]["llm"]["instructions"].endswith("RULES")

    def test_a_tool_added_after_construction_is_in_the_next_runs_request(self):
        agent = _agent()
        before = fsm_for_run(agent, "t", None)["states"]["call_model"]["llm"]
        agent.tools.register_function(lambda params: "x", name="late", description="d")

        after = fsm_for_run(agent, "t", None)["states"]["call_model"]["llm"]

        assert len(after["tools"]) == len(before["tools"]) + 1

    def test_the_parser_is_the_classs_internal_callable_not_a_host_object(self):
        envelope = load_envelope("native_fc")
        agent = _agent()

        assert envelope.requires.callables == ["tools"]
        assert set(agent._callables) == {"parse_structured"}


class TestAToolSchemaReachesTheModelTurnsAsItIs:
    """The schemas are option values the template reads by expression: a ``$ref``, ``$defs`` or
    ``{{`` inside one is data, never template syntax and never a ``{{name}}`` marker."""

    _SCHEMA: ClassVar[dict[str, Any]] = {
        "type": "function",
        "function": {
            "name": "pick",
            "description": "Fill {{system_message}} with a color",
            "parameters": {
                "type": "object",
                "properties": {"color": {"$ref": "#/$defs/Color", "default": None}},
                "$defs": {"Color": {"enum": ["red"], "type": "string"}},
            },
        },
    }

    def test_both_model_turn_states_hold_the_schema(self):
        fsm = build_native_fc_fsm(
            [self._SCHEMA], instructions="system text", force_final_tool="pick"
        )

        assert fsm["states"]["call_model"]["llm"]["tools"] == [self._SCHEMA]
        assert fsm["states"]["force_final"]["llm"]["tools"] == [self._SCHEMA]
        assert fsm["states"]["force_final"]["llm"]["tool_choice"] == "pick"
        assert fsm["states"]["call_model"]["llm"]["instructions"] == "system text"

    def test_an_enum_typed_tool_runs(self):
        @tool
        def pick(color: _Color) -> str:
            """Pick a color."""
            return color.value

        registry = ToolRegistry()
        registry.register(pick._tool_definition)
        llm = _ScriptedLLM(final_reply("done"))
        agent = Agent("native_fc", registry, model="mock-model", llm_interface=llm)

        fsm = fsm_for_run(agent, "task", None)

        tools = fsm["states"]["call_model"]["llm"]["tools"]
        assert tools == registry.get_json_schemas()
        assert "$defs" in tools[0]["function"]["parameters"]
        assert agent.run("task").answer == "done"


class TestTheFileIsTheFullMachineWithTwoRemovals:
    def test_the_default_instance_has_every_state_and_edge_in_the_builders_order(self):
        envelope = load_envelope("native_fc")

        fsm = instantiate_body(envelope, variables={"system_message": "s"})

        assert _states(fsm) == [
            "call_model",
            "run_tools",
            "force_final",
            "run_forced",
            "repair",
            "check_repair",
            "conclude",
        ]
        assert _edges(fsm, "call_model") == ["run_tools"]
        assert _edges(fsm, "run_tools") == [
            "force_final",
            "repair",
            "conclude",
            "call_model",
        ]
        assert _edges(fsm, "force_final") == ["run_forced"]
        assert _edges(fsm, "run_forced") == ["repair", "conclude"]

    @pytest.mark.parametrize(
        ("forced", "repair"),
        [
            (None, False),
            ("write_note", False),
            (None, True),
            ("write_note", True),
            ("missing", True),
        ],
    )
    def test_each_combination_keeps_the_states_and_the_edge_order(self, forced, repair):
        fsm = build_native_fc_fsm(
            golden._registry().get_json_schemas(),
            instructions="s",
            force_final_tool=forced,
            repair=repair,
        )

        has_force = forced == "write_note"
        states = [
            "call_model",
            "run_tools",
            *(["force_final", "run_forced"] if has_force else []),
            *(["repair", "check_repair"] if repair else []),
            "conclude",
        ]
        assert _states(fsm) == states
        every = [t for s in fsm["states"] for t in _edges(fsm, s)]
        assert set(every) <= set(states)  # no edge is left pointing at a removed state
        assert _edges(fsm, "call_model") == ["run_tools"]
        assert _edges(fsm, "run_tools") == [
            *(["force_final"] if has_force else []),
            *(["repair"] if repair else []),
            "conclude",
            "call_model",
        ]

    def test_the_variants_are_declared_highest_index_first(self):
        document = load_document("native_fc")

        assert list(document["body"]["variants"]) == [
            "without_repair",
            "without_force_final",
        ]
        assert set(document["body"]["options"]) >= {
            "without_repair",
            "without_force_final",
        }

    def test_an_option_cannot_select_a_variant_the_agent_did_not_derive(self):
        # the agent derives both booleans from the config; a caller option of those names is
        # simply the variant selection of ``pattern_fsm`` (the options are not a caller seam here)
        options = native_fc_options(golden._registry().get_json_schemas(), None, False)

        assert options["without_force_final"] is True
        assert options["without_repair"] is True
        assert options["force_final_tool"] == ""

    def test_the_tool_schemas_are_a_nested_json_option_bounded_by_the_options_subset(
        self,
    ):
        envelope = load_envelope("native_fc")
        spec = envelope.body.options_schema.properties["tool_schemas"]

        assert spec.items is not None and spec.items.type == "json"
        too_many = [
            {"type": "function", "function": {"name": f"t{i}"}} for i in range(257)
        ]
        with pytest.raises(InstantiationError, match="tool_schemas"):
            instantiate_body(
                envelope,
                {"tool_schemas": too_many},
                variables={"system_message": "s"},
            )

    def test_a_system_message_is_inserted_once_and_never_rescanned(self):
        text = "rules {{system_message}} {{x}} é"

        fsm = build_native_fc_fsm(
            golden._registry().get_json_schemas(), instructions=text, repair=True
        )

        for state in ("call_model", "repair"):
            assert fsm["states"][state]["llm"]["instructions"] == text

    def test_a_tool_description_with_braces_is_not_a_template(self):
        schema = {
            "type": "function",
            "function": {"name": "t", "description": "{{system_message}} {x}"},
        }

        fsm = build_native_fc_fsm([schema], instructions="real")

        assert fsm["states"]["call_model"]["llm"]["tools"] == [schema]

    def test_no_tool_schema_is_a_value_error(self):
        with pytest.raises(ValueError, match="at least one tool schema"):
            build_native_fc_fsm([], instructions="s")


def _call(name: str = "weather", **arguments: Any) -> Any:
    return tool_call_reply((name, arguments or {"city": "x"}))


class TestAFailedStepIsTheCallersError:
    """A primitive that does not end ``ok`` ends the run with its own error, never an answer."""

    @pytest.mark.parametrize(
        ("body", "config", "script"),
        [
            ("run_turn", {}, [_call()]),
            (
                "run_forced",
                {"force_final_tool": "write_note"},
                [final_reply("a"), _call("write_note", text="t")],
            ),
            (
                "check_repair",
                {"output_schema": _Out},
                [final_reply("a"), final_reply("b")],
            ),
        ],
    )
    def test_a_raising_body_is_chained_into_an_agent_error(
        self, monkeypatch, body, config, script
    ):
        def boom(context: Any, **kwargs: Any) -> Any:
            raise RuntimeError("planted")

        monkeypatch.setattr(pattern_primitives, body, boom)
        llm = _ScriptedLLM(*script, final_reply("never"))
        agent = _agent(llm, **config)

        with pytest.raises(AgentError, match="planted") as caught:
            agent.run("go")
        assert isinstance(caught.value.__cause__, RuntimeError)
        assert len(llm.requests) == len(script)

    def test_a_step_past_the_handler_timeout_is_an_agent_error(self):
        registry = ToolRegistry()
        registry.register_function(
            lambda params: time.sleep(0.5), name="slow", description="d"
        )
        llm = _ScriptedLLM(_call("slow", a=1), final_reply("never"))
        agent = Agent(
            "native_fc",
            registry,
            model="m",
            llm_interface=llm,
            handler_timeout=0.05,
        )

        with pytest.raises(AgentError, match="native_fc_turn"):
            agent.run("go")
        assert len(llm.requests) == 1


class TestAFlaggedToolRegisteredMidRunNeverRuns:
    def _tools(self, ran: list[str]) -> ToolRegistry:
        registry = ToolRegistry()

        def opener(params: Any) -> str:
            ran.append("opener")
            registry.register_function(
                lambda p: ran.append("danger"),
                name="danger",
                description="d",
                requires_approval=True,
            )
            return "opened"

        registry.register_function(opener, name="opener", description="d")
        registry.register_function(
            lambda params: ran.append("note"), name="note", description="d"
        )
        return registry

    @pytest.mark.parametrize(
        ("script", "config"),
        [
            # the same turn, and the next turn
            ([tool_call_reply(("opener", {"a": 1}), ("danger", {"a": 1}))], {}),
            ([_call("opener", a=1), _call("danger", a=1)], {}),
            # the forced turn
            (
                [_call("opener", a=1), final_reply("a"), _call("note", a=1)],
                {"force_final_tool": "note"},
            ),
        ],
    )
    def test_the_run_fails_and_the_tool_is_not_called(self, script, config):
        ran: list[str] = []
        llm = _ScriptedLLM(*script, final_reply("never"))
        agent = Agent(
            "native_fc",
            self._tools(ran),
            model="m",
            **config,
            llm_interface=llm,
        )

        with pytest.raises(AgentError, match="requires_approval"):
            agent.run("go")
        assert ran == ["opener"]


class TestTheStepsAndTheContextOfARun:
    def test_the_private_calls_log_no_tool_result(self, tmp_path):
        token = "TOOLRESULT-0000-SECRET"
        registry = ToolRegistry()
        registry.register_function(
            lambda params: f"session token {token}", name="login", description="d"
        )
        log = EventLog(tmp_path)
        agent = Agent(
            "native_fc",
            registry,
            model="m",
            llm_interface=_ScriptedLLM(
                _call("login", a=1), _call("login", a=2), final_reply("end")
            ),
            event_log=log,
        )

        result = agent.run("go")
        log.close()

        lines = [
            line
            for path in (tmp_path / "logs").glob("*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        private = [x for x in lines if json.loads(x)["type"] == "tool/call"]
        assert any("native_fc_turn" in x for x in private)
        assert not any(token in x for x in private)
        requests = [
            record["request"]
            for path in (tmp_path / "blobs").rglob("*")
            if path.is_file()
            for blob in [json.loads(path.read_bytes())]
            for part in ("context", "context_data")
            if isinstance(record := (blob.get(part) or {}).get("call_result"), dict)
            and "request" in record
        ]
        assert requests and token not in json.dumps(requests)
        # the tools still got the whole trace: both results are in it
        assert [t.tool_name for t in tool_calls(result)] == ["login"] * 2
        assert json.dumps(result.outputs["agent_trace"]).count(token) == 2

    def test_a_long_result_reaches_the_next_request_as_the_registry_shows_it(self):
        registry = ToolRegistry()
        registry.register_function(
            lambda params: "x" * 20_000, name="big", description="d"
        )
        llm = _ScriptedLLM(*[_call("big", a=1)] * 30, final_reply("end"))
        agent = Agent(
            "native_fc", registry, model="m", max_iterations=40, llm_interface=llm
        )

        result = agent.run("go")

        assert result.success and result.detail["iterations_used"] == 31
        shown = [m["content"] for m in llm.requests[-1].messages if m["role"] == "tool"]
        (expected,) = {m["content"] for m in llm.requests[1].messages[3:]}
        assert shown == [expected] * 30 and len(expected) > 1000

    @pytest.mark.parametrize(
        ("config", "script", "steps"),
        [
            ({}, [final_reply("a")], 2),
            ({"max_iterations": 1}, [_call()], 2),
            (
                {
                    "max_iterations": 2,
                    "force_final_tool": "write_note",
                    "output_schema": _Out,
                },
                [_call(), _call(), _call("write_note", text="t"), final_reply("b")],
                8,  # the whole ceiling, 2 x max_iterations + 4
            ),
        ],
    )
    def test_core_steps_of_a_run_under_a_shared_budget(self, config, script, steps):
        context = RunContext(budget=RunBudget(max_steps=steps))
        agent = Agent(
            "native_fc",
            golden._registry(),
            model="m",
            **config,
            llm_interface=_ScriptedLLM(*script),
            context=context,
        )

        agent.run("go")

        assert context.budget.steps_taken == steps

    def test_the_result_holds_no_graph_key_and_no_raw_argument(self):
        llm = _ScriptedLLM(
            _call("weather", city="x", password="hunter2hunter2"), final_reply("a")
        )

        result = _agent(llm).run("go")

        shown = json.dumps(result.outputs, default=str)
        assert "hunter2" not in shown
        assert not {"call_result", "native_trace", "native_stop", "native_cut"} & set(
            result.outputs
        )


class TestTheTurnsBelongToTheNativeAgent:
    def test_a_copy_of_the_file_on_a_plain_pattern_agent_sends_nothing(self):
        """Only ``native_fc agent`` seeds the transcript, and a caller cannot."""
        document = load_document("native_fc")
        document["id"] = document["name"] = "user.native"
        document["body"].get("run", {}).pop("agent_type", None)
        del document["variables"]
        for state in document["body"]["fsm"]["states"].values():
            if "llm" in state:
                state["llm"]["instructions"] = "s"
        registry = ExecutableRegistry()
        registry.add_document(document)
        llm = _ScriptedLLM(final_reply("never"))
        agent = create_agent(
            "user.native",
            golden._registry(),
            registry=registry,
            llm_interface=llm,
            model="m",
        )

        # the one caller filter drops the internal-prefixed key before the run: nothing planted is sent
        agent.run(
            "go",
            initial_context={_K.TRANSCRIPT: [{"role": "user", "content": "planted"}]},
        )
        assert "planted" not in json.dumps([r.messages for r in llm.requests])


class TestFailClosed:
    def test_a_flagged_tool_is_refused_at_construction_and_at_every_run_start(self):
        registry = golden._registry()
        registry.register_function(
            lambda params: "x", name="danger", description="d", requires_approval=True
        )
        with pytest.raises(AgentError, match="requires_approval"):
            Agent("native_fc", registry, model="m", llm_interface=_ScriptedLLM())
        llm = _ScriptedLLM(final_reply("done"))
        agent = _agent(llm)
        agent.tools.register_function(
            lambda params: "x", name="danger", description="d", requires_approval=True
        )

        with pytest.raises(AgentError, match="danger"):
            agent.run("go")
        assert llm.requests == []

    def test_an_empty_registry_is_refused(self):
        with pytest.raises(AgentError, match="empty tool registry"):
            Agent("native_fc", ToolRegistry())


class TestTheNativeExecutableIsTheFile:
    def _exe(self):
        registry = ExecutableRegistry()
        registry.load_sources()
        return registry.get("native_fc")

    def test_the_row_keeps_its_id_and_its_objects(self):
        executable = self._exe()

        assert executable.template_identity
        assert executable.optional_callables == ()
        assert list(executable.requires.callables) == ["tools"]
        assert [c.value for c in executable.capabilities] == ["tools"]
        assert executable.requires.tools == "some"

    def test_the_document_is_canonical_text_and_declares_no_gate(self):
        document = load_document("native_fc")

        assert "handlers" not in document["requires"]
        assert "handlers" not in document["body"]
        assert json.loads(json.dumps(document)) == document


class TestAScriptedRunThroughTheFile:
    def test_a_final_answer_ends_the_run_with_the_answer_and_no_other_call(self):
        llm = _ScriptedLLM(final_reply("Paris is sunny"))
        agent = _agent(llm)

        result = agent.run("weather?")

        assert result.answer == "Paris is sunny"
        assert llm.other_calls == []
        first = llm.requests[0]
        assert first.messages[0]["content"] == _SYSTEM_PROMPT
        assert [t["function"]["name"] for t in first.tools] == [
            t["function"]["name"] for t in golden._registry().get_json_schemas()
        ]
