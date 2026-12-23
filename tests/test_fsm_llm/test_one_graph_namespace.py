"""One namespace: a tool is a primitive target of the ``call`` kind (plan 31d45e86, step 6, D-003).

A ``ToolRegistry`` stays the store of primitives. ``ExecutableRegistry.mount_tools`` mounts it by
id as a lazy overlay of ``ToolExecutable`` objects (kind ``primitive``), and ``API(tools=)``,
``FSMManager(tools=)``, ``MessagePipeline(tools=)`` and ``RunContext(tools=)`` make the same tools
resolvable by a ``call`` state (``resolve_primitive``; running a primitive comes with the call
form, step 7). Offline: the real core and the public test doubles, no model, no network.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from fsm_llm import API, FSMManager, RoleCatalog
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import MissingExecutorError
from fsm_llm.core.names import NameCollisionError
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.code_backed import CodeBackedExecutable
from fsm_llm.engine.executables.primitives import ToolMount
from fsm_llm.engine.executables.protocol import (
    ExecutableCollisionError,
    ExecutableNotFoundError,
)
from fsm_llm.engine.kinds.primitives import (
    ToolTargets,
    check_tools,
    resolve_primitive,
    tool_id_problem,
)
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolNotFoundError, ToolRegistry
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
        assert resolve_primitive(ToolTargets(tools), tools, "nope") is None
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
        assert ToolTargets(tools).resolve_primitive("mail").requires_approval is True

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


def object_resolver() -> Any:
    class _Nothing:
        def resolve_target(self, target_id, *, conversation_id=None):
            return None

    return _Nothing()


class TestTheMountIsALazyOverlay:
    def test_an_unknown_id_is_still_not_found(self):
        registry = ExecutableRegistry()
        registry.mount_tools(_registry())
        with pytest.raises(ExecutableNotFoundError):
            registry.get("nope")

    def test_mounting_twice_the_same_source_is_a_no_op_and_another_is_refused(self):
        tools = _registry()
        registry = ExecutableRegistry()
        first = registry.mount_tools(tools)
        assert registry.mount_tools(tools) is first
        with pytest.raises(ValueError, match="already mounted"):
            registry.mount_tools(_registry())
        with pytest.raises(TypeError):
            registry.mount_tools(None)
        with pytest.raises(TypeError):
            registry.mount_tools(object())

    async def test_a_failed_tool_is_failed_unexpected_error(self):
        def boom(a: int) -> int:
            """Boom."""
            raise RuntimeError("no")

        tools = ToolRegistry()
        tools.register_function(boom, name="boom", description="boom")
        registry = ExecutableRegistry()
        registry.mount_tools(tools)
        result = await registry.get("boom").arun({"a": 1})
        assert (result.status, result.reason) == (
            Status.FAILED,
            Reason.UNEXPECTED_ERROR,
        )
        assert result.detail["tool_status"] == "failed"

    async def test_a_flagged_tool_is_refused_not_run(self):
        ran: list[int] = []

        def mail() -> str:
            """Mail."""
            ran.append(1)
            return "sent"

        tools = ToolRegistry()
        tools.register_function(
            mail, name="mail", description="send", requires_approval=True
        )
        registry = ExecutableRegistry()
        registry.mount_tools(tools)
        result = await registry.get("mail").arun({})
        assert (result.status, result.reason) == (
            Status.FAILED,
            Reason.APPROVAL_REQUIRED,
        )
        assert ran == []


class TestCollisionsFailClosed:
    def test_a_mount_refuses_a_name_held_by_an_executable(self):
        registry = ExecutableRegistry()
        registry.register(_Executable("add"))
        with pytest.raises(NameCollisionError) as caught:
            registry.mount_tools(_registry())
        assert caught.value.namespace == "executables" and caught.value.name == "add"
        assert registry.resolve_primitive("ping") is None  # nothing was mounted

    def test_an_executable_registered_after_the_mount_is_refused(self):
        registry = ExecutableRegistry()
        registry.mount_tools(_registry())
        with pytest.raises(NameCollisionError):
            registry.register(_Executable("add"))
        with pytest.raises(NameCollisionError):
            registry.register(_Executable("ADD"))
        registry.register(_Executable("other"))  # a free name still registers

    def test_a_collision_made_later_raises_at_the_next_lookup(self):
        tools = _registry("ping")
        registry = ExecutableRegistry()
        registry.mount_tools(tools)
        registry.register(_Executable("add"))
        tools.register_function(_add, name="add", description="late clash")
        with pytest.raises(NameCollisionError):
            registry.get("add")
        with pytest.raises(NameCollisionError):
            registry.resolve_primitive("add")
        with pytest.raises(NameCollisionError):
            registry.resolve_target("add")

    def test_a_tool_that_differs_only_in_case_from_a_held_id_is_refused_at_lookup(self):
        tools = _registry("ping")
        registry = ExecutableRegistry()
        registry.mount_tools(tools)
        registry.register(_Executable("add"))
        tools.register_function(_add, name="Add", description="late clash")
        with pytest.raises(NameCollisionError):
            registry.get("Add")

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

    def test_the_collision_error_is_a_name_collision_and_not_an_executable_one(self):
        registry = ExecutableRegistry()
        registry.register(_Executable("add"))
        with pytest.raises(NameCollisionError) as caught:
            registry.mount_tools(_registry())
        assert not isinstance(caught.value, ExecutableCollisionError)


class TestInvalidToolIdsAreRefusedAtMount:
    def test_a_name_with_a_character_the_id_rule_refuses_is_named(self):
        assert tool_id_problem("ok-tool_1") is None
        assert "'_x'" in tool_id_problem("_x")
        assert tool_id_problem("") is not None

    def test_a_tool_with_more_parameters_than_a_contract_holds_is_refused(self):
        schema = {
            "type": "object",
            "properties": {f"p{i}": {"type": "string"} for i in range(300)},
            "required": [f"p{i}" for i in range(300)],
        }
        tools = ToolRegistry()
        tools.register_function(
            _ping, name="wide", description="wide", parameter_schema=schema
        )
        with pytest.raises(ValueError, match="'wide'"):
            ExecutableRegistry().mount_tools(tools)


class TestSubsetIsTheNarrowingOp:
    def test_an_unknown_name_raises(self):
        with pytest.raises(ToolNotFoundError):
            ToolMount(_registry()).subset(["nope"])
