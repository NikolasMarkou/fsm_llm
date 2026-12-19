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
    _MESSAGES,
    _ScriptedLLM,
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


class TestFunctionSchemas:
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


def _expr_fsm(functions: Any, *, state_scope: Any = None) -> dict[str, Any]:
    fsm = _fsm("add")
    fsm["states"]["call_model"] = {
        **fsm["states"]["call_model"],
        "llm": {"functions": functions, "instructions": "Call the tool."},
    }
    if state_scope is not None:
        fsm["states"]["call_model"]["context_scope"] = state_scope
    return fsm


def _run_expr(
    fsm: dict[str, Any], *, wanted: Any = None, roles: Any = None
) -> _ScriptedLLM:
    llm = _ScriptedLLM(tool_call_reply(("add", {"a": 1, "b": 2})))
    initial: dict[str, Any] = {_MESSAGES: [{"role": "user", "content": "hi"}]}
    if wanted is not None:
        initial["wanted"] = wanted
    api = API.from_definition(fsm, llm_interface=llm, tools=_registry(), roles=roles)
    conv_id, _ = api.start_conversation(initial_context=initial)
    api.advance(conv_id)  # intake -> call_model
    api.advance(conv_id)  # the call
    return llm


def test_a_functions_expression_that_yields_no_list_is_refused():
    with pytest.raises(LLMResponseError, match="must yield a list of names"):
        _run_expr(_expr_fsm({"var": "nope"}))
