"""One namespace: a tool is a primitive target of the ``call`` kind."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from fsm_llm import API, FSMManager, RoleCatalog
from fsm_llm.core.definitions import MissingExecutorError
from fsm_llm.core.names import NameCollisionError
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.code_backed import CodeBackedExecutable
from fsm_llm.engine.kinds.primitives import (
    NoTargets,
    check_tools,
    primitive_of,
    resolve_primitive,
    tool_id_problem,
)
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm.test_call_executor import _initial_call, _record
from tests.test_fsm_llm.test_call_state import _call, _parent


def _add(a: int, b: int = 1) -> int:
    """Add two numbers."""
    return a + b


def _ping() -> str:
    """Ping."""
    return "pong"


def _registry(*names: str) -> ToolRegistry:
    tools = ToolRegistry()
    for name in names or ("add", "ping"):
        tools.register_function(
            _add if name == "add" else _ping, name=name, description=f"the tool {name}"
        )
    return tools


def _definition(target: str = "add") -> dict[str, Any]:
    return copy.deepcopy(_parent(_call(target=target)))


def _pipeline(api: API) -> Any:
    return api.fsm_manager._pipeline


class _Executable(CodeBackedExecutable):
    """A plain code-backed executable that takes an id of the namespace."""

    def __init__(self, id: str) -> None:
        from fsm_llm.core.definitions.executable import Contract

        super().__init__(
            id=id, kind="pattern", impl="tests.probe", contract=Contract(inputs=["x"])
        )

    async def execute(self, inputs, objects, context, identity):  # pragma: no cover
        raise AssertionError("never run")


class TestAToolResolvesByName:
    def test_the_same_definition_with_no_tools_is_refused_as_before(self):
        with pytest.raises(MissingExecutorError):
            API.from_definition(_definition(), llm_interface=ScriptedLLM())

    def test_an_unknown_name_resolves_to_nothing(self):
        tools = _registry()
        assert resolve_primitive(None, tools, "nope") is None
        assert resolve_primitive(NoTargets(), tools, "nope") is None
        assert resolve_primitive(None, None, "add") is None

    async def test_a_call_to_an_unknown_name_fails_closed_with_unknown_target(self):
        api = API.from_definition(
            _initial_call(_definition("nope")),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=_registry(),
        )
        cid, _ = await api.astart_conversation({"topic": "why"})
        frame = api.conversation_stacks[cid][0].conversation_id
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "unknown_target")

    def test_a_flagged_tool_carries_its_approval_flag(self):
        tools = ToolRegistry()
        tools.register_function(
            _ping, name="mail", description="send", requires_approval=True
        )
        assert primitive_of(tools, "mail").requires_approval is True

    def test_a_value_that_is_not_a_tool_source_is_refused(self):
        with pytest.raises(TypeError, match="tools must be"):
            API.from_definition(
                _definition(), llm_interface=ScriptedLLM(), tools=object()
            )
        with pytest.raises(TypeError):
            RunContext(tools=object())
        assert check_tools(None) is None


class TestOneSourceWithTheRoleCatalog:
    def test_two_different_registries_are_refused(self):
        catalog = RoleCatalog(tools=_registry())
        with pytest.raises(ValueError, match="one source"):
            API.from_definition(
                _definition(),
                llm_interface=ScriptedLLM(),
                roles=catalog,
                tools=_registry(),
            )
        with pytest.raises(ValueError, match="one source"):
            FSMManager(llm_interface=ScriptedLLM(), roles=catalog, tools=_registry())

    def test_a_context_written_before_tools_offers_none(self):
        from types import SimpleNamespace

        from fsm_llm.engine.api.helpers import adopt_context_tools

        assert adopt_context_tools(SimpleNamespace(), None) is None
        assert adopt_context_tools(None, "x") == "x"


class TestCollisionsFailClosed:
    def test_a_name_an_executable_of_the_registry_holds_is_refused(self):
        registry = ExecutableRegistry()
        registry.register(_Executable("add"))
        with pytest.raises(NameCollisionError) as caught:
            resolve_primitive(registry, _registry(), "add")
        assert caught.value.namespace == "executables" and caught.value.name == "add"
        assert resolve_primitive(registry, _registry(), "ping").name == "ping"

    def test_the_api_seam_refuses_a_name_that_is_a_tool_and_a_frame_target(self):
        class _Frames:
            def resolve_target(self, target_id, *, conversation_id=None):
                from fsm_llm.core.definitions import FSMDefinition
                from fsm_llm.engine.kinds.targets import ResolvedTarget

                definition = FSMDefinition.model_validate(
                    {
                        "name": "c",
                        "description": "c",
                        "initial_state": "s",
                        "states": {
                            "s": {
                                "id": "s",
                                "description": "s",
                                "conversation": {
                                    "purpose": "s",
                                },
                            }
                        },
                    }
                )
                return ResolvedTarget(definition, "t", "i")

        with pytest.raises(NameCollisionError):
            resolve_primitive(_Frames(), _registry(), "add")


class TestInvalidToolIdsAreRefused:
    def test_a_name_with_a_character_the_id_rule_refuses_is_named(self):
        assert tool_id_problem("ok-tool_1") is None
        assert "'_x'" in tool_id_problem("_x")
        assert tool_id_problem("") is not None
