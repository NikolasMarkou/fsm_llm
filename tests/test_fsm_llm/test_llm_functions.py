"""``llm.functions``: executable ids offered to the model as native tool calls (plan 2026-12-18
D-007).

A name resolves to a primitive (a tool: its parameter schema is used) or a frame (a graph, an
agent, a pattern: its declared inputs become string parameters). Fail closed on a name that
resolves to neither. This is the one turn kind the ``llm`` form allows beside ``tools``,
``response_format_key`` and ``plain``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.errors import LLMResponseError
from fsm_llm.engine.kinds.llm import _function_schemas
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm.support import _state
from tests.test_fsm_llm.test_llm_state import (
    _ScriptedLLM,
    _start,
    _to_call_model,
    tool_call_reply,
)


def _fsm(*names: str) -> dict[str, Any]:
    return {
        "name": "FnTurns",
        "description": "A functions turn",
        "initial_state": "intake",
        "states": {
            "intake": _state(
                "intake",
                transitions=[
                    {"target_state": "call_model", "description": "Ask the model"}
                ],
            ),
            "call_model": _state(
                "call_model",
                llm={"functions": list(names), "instructions": "Call the tool."},
                transitions=[
                    {
                        "target_state": "done",
                        "description": "The model answered",
                        "priority": 1,
                        "conditions": [
                            {
                                "description": "final",
                                "requires_context_keys": ["completion_result"],
                                "logic": {
                                    "==": [{"var": "completion_result.kind"}, "final"]
                                },
                            }
                        ],
                    }
                ],
            ),
            "done": _state("done"),
        },
    }


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(
        lambda a, b: a + b,
        name="add",
        description="Add two numbers",
        parameter_schema={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    )
    return registry


class TestFunctionsLoad:
    def test_a_functions_list_loads(self):
        definition = FSMDefinition(**_fsm("add"))
        assert definition.states["call_model"].llm.functions == ["add"]

    def test_a_duplicate_functions_name_is_refused(self):
        with pytest.raises(ValidationError, match="more than once"):
            FSMDefinition(**_fsm("add", "add"))

    def test_functions_and_tools_together_are_refused(self):
        fsm = _fsm("add")
        fsm["states"]["call_model"]["llm"]["tools"] = [
            {"type": "function", "function": {"name": "x"}}
        ]
        with pytest.raises(ValidationError, match="exactly one"):
            FSMDefinition(**fsm)

    def test_plain_and_functions_together_are_refused(self):
        fsm = _fsm("add")
        fsm["states"]["call_model"]["llm"]["plain"] = True
        with pytest.raises(ValidationError, match="plain"):
            FSMDefinition(**fsm)

    def test_a_tool_choice_may_name_a_function(self):
        fsm = _fsm("add")
        fsm["states"]["call_model"]["llm"]["tool_choice"] = "add"
        assert FSMDefinition(**fsm).states["call_model"].llm.tool_choice == "add"


class TestFunctionSchemas:
    def test_a_tool_function_uses_its_parameter_schema(self):
        schemas, mapping = _function_schemas(["add"], None, _registry())
        (schema,) = schemas
        assert schema["function"]["name"] == "add"
        assert schema["function"]["parameters"]["required"] == ["a", "b"]
        assert mapping == {"add": "add"}

    def test_a_dotted_id_is_offered_under_a_wire_name(self):
        """A provider function name allows no dot: a dotted id is mapped and mapped back."""

        class _Resolver:
            def resolve_primitive(self, name: str, **_: Any) -> None:
                return None

            def resolve_target(self, name: str, **_: Any) -> Any:
                return SimpleNamespace(inputs=("topic",)) if name == "flow.v2" else None

        schemas, mapping = _function_schemas(["flow.v2"], _Resolver(), None)
        (schema,) = schemas
        assert schema["function"]["name"] == "flow_v2"
        assert schema["function"]["parameters"]["required"] == ["topic"]
        assert schema["function"]["parameters"]["properties"] == {
            "topic": {"type": "string"}
        }
        assert mapping == {"flow.v2": "flow_v2"}

    def test_two_ids_that_share_a_wire_name_are_refused(self):
        class _Resolver:
            def resolve_primitive(self, name: str, **_: Any) -> None:
                return None

            def resolve_target(self, name: str, **_: Any) -> Any:
                return SimpleNamespace(inputs=())

        with pytest.raises(LLMResponseError, match="share the provider function name"):
            _function_schemas(["a.b", "a_b"], _Resolver(), None)

    def test_an_unresolvable_name_is_refused(self):
        with pytest.raises(LLMResponseError, match="no tool and no executable"):
            _function_schemas(["nope"], None, _registry())


def test_a_tool_source_that_cannot_answer_yields_no_definition():
    """A lazy source whose `in` raises is read as holding no definition (no raw error)."""
    from fsm_llm.engine.kinds.llm import _tool_definition

    class _Unreadable:
        def __contains__(self, name: str) -> bool:
            raise RuntimeError("unreadable")

    assert _tool_definition("add", _Unreadable(), None) is None


def test_a_returned_wire_name_is_rewritten_to_the_id():
    from fsm_llm.core.definitions import CompletionResponse, ModelToolCall
    from fsm_llm.engine.kinds.llm import _rename_calls

    reply = CompletionResponse(
        kind="calls",
        calls=(ModelToolCall(id="c1", name="flow_v2", arguments={}),),
    )
    renamed = _rename_calls(reply, {"flow.v2": "flow_v2"})
    assert renamed.calls[0].name == "flow.v2"
    assert _rename_calls(reply, None) is reply
    # a map whose wire names do not match the reply leaves it unchanged (same object)
    assert _rename_calls(reply, {"other": "other_wire"}) is reply


def test_the_request_offers_the_tool_schema_and_runs():
    llm = _ScriptedLLM(tool_call_reply(("add", {"a": 1, "b": 2})))
    api = API.from_definition(_fsm("add"), llm_interface=llm, tools=_registry())
    conv_id = _start(api)
    _to_call_model(api, conv_id)
    api.advance(conv_id)

    (request,) = llm.requests
    assert [t["function"]["name"] for t in request.tools] == ["add"]
    assert request.tools[0]["function"]["parameters"]["required"] == ["a", "b"]
    assert api.get_data(conv_id)["completion_result"]["calls"][0]["name"] == "add"
