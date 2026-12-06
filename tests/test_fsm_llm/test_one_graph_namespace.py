"""One namespace: a tool is a primitive target of the ``call`` kind (plan 31d45e86, step 6, D-003).

A ``ToolRegistry`` stays the store of primitives. ``ExecutableRegistry.mount_tools`` mounts it by
id as a lazy overlay of ``ToolExecutable`` objects (kind ``primitive``), and ``API(tools=)``,
``FSMManager(tools=)``, ``MessagePipeline(tools=)`` and ``RunContext(tools=)`` make the same tools
resolvable by a ``call`` state (``resolve_primitive``; running a primitive comes with the call
form, step 7). Offline: the real core and the public test doubles, no model, no network.
"""

from __future__ import annotations

import copy
import subprocess
import sys
from typing import Any

import pytest

from fsm_llm import API, APIBuilder, FSMManager, RoleCatalog
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import MissingExecutorError
from fsm_llm.core.names import NameCollisionError
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.code_backed import CodeBackedExecutable
from fsm_llm.engine.executables.primitives import ToolExecutable, ToolMount
from fsm_llm.engine.executables.protocol import (
    Executable,
    ExecutableCollisionError,
    ExecutableNotFoundError,
)
from fsm_llm.engine.kinds.primitives import (
    ToolTargets,
    check_tools,
    describe_tool,
    resolve_primitive,
    targets_with_tools,
    tool_id_problem,
    tools_for,
)
from fsm_llm.engine.kinds.targets import (
    TARGET_MODE_PRIMITIVE,
    ResolvedPrimitive,
    is_primitive_resolver,
)
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolDefinition, ToolNotFoundError, ToolRegistry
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
    def test_a_bare_api_with_tools_resolves_a_tool(self):
        tools = _registry()
        api = API.from_definition(
            _definition(), llm_interface=ScriptedLLM(), tools=tools
        )
        resolver = _pipeline(api).target_resolver
        found = resolver.resolve_primitive("add")
        assert isinstance(found, ResolvedPrimitive)
        assert (found.name, found.mode) == ("add", TARGET_MODE_PRIMITIVE)
        assert found.inputs == ("a",) and found.optional_inputs == ("b",)
        assert found.requires_approval is False
        assert _pipeline(api).tools is tools and api._tools is tools

    def test_the_same_definition_with_no_tools_is_refused_as_before(self):
        with pytest.raises(MissingExecutorError):
            API.from_definition(_definition(), llm_interface=ScriptedLLM())

    def test_a_tool_is_never_a_frame(self):
        api = API.from_definition(
            _definition(), llm_interface=ScriptedLLM(), tools=_registry()
        )
        assert _pipeline(api).target_resolver.resolve_target("add") is None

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

    def test_a_tool_added_after_construction_is_found(self):
        tools = _registry("ping")
        api = API.from_definition(
            _definition("ping"), llm_interface=ScriptedLLM(), tools=tools
        )
        resolver = _pipeline(api).target_resolver
        assert resolver.resolve_primitive("add") is None
        tools.register_function(_add, name="add", description="added later")
        assert resolver.resolve_primitive("add").name == "add"

    def test_the_template_identity_follows_the_claims_of_the_tool(self):
        first = _registry()
        second = _registry()
        a = ToolTargets(first).resolve_primitive("add")
        b = ToolTargets(second).resolve_primitive("add")
        assert a.template_identity == b.template_identity
        second.register_function(
            _add, name="add", description="another claim", replace=True
        )
        c = ToolTargets(second).resolve_primitive("add")
        assert c.template_identity != a.template_identity

    def test_a_flagged_tool_carries_its_approval_flag(self):
        tools = ToolRegistry()
        tools.register_function(
            _ping, name="mail", description="send", requires_approval=True
        )
        assert ToolTargets(tools).resolve_primitive("mail").requires_approval is True

    def test_the_manager_and_the_builders_take_tools(self):
        tools = _registry()
        manager = FSMManager(llm_interface=ScriptedLLM(), tools=tools)
        assert manager._pipeline.tools is tools
        assert is_primitive_resolver(manager._pipeline.target_resolver)
        api = APIBuilder().set_definition(_definition()).set_tools(tools)
        api = api.set_llm_interface(ScriptedLLM()).build()
        assert api._tools is tools

    def test_a_value_that_is_not_a_tool_source_is_refused(self):
        with pytest.raises(TypeError, match="tools must be"):
            API.from_definition(
                _definition(), llm_interface=ScriptedLLM(), tools=object()
            )
        with pytest.raises(TypeError):
            RunContext(tools=object())
        assert check_tools(None) is None

    def test_a_mock_is_no_primitive_resolver(self):
        from unittest.mock import MagicMock

        assert not is_primitive_resolver(MagicMock())
        assert not is_primitive_resolver(None)


class TestOneSourceWithTheRoleCatalog:
    def test_the_catalog_registry_is_the_default_source(self):
        tools = _registry()
        catalog = RoleCatalog(tools=tools)
        api = API.from_definition(
            _definition(),
            llm_interface=ScriptedLLM(),
            roles=catalog,
            targets=object_resolver(),
        )
        assert api._tools is tools and _pipeline(api).tools is tools

    def test_the_catalog_default_adds_no_resolver_by_itself(self):
        catalog = RoleCatalog(tools=_registry())
        with pytest.raises(MissingExecutorError):  # same as before this step
            API.from_definition(
                _definition(), llm_interface=ScriptedLLM(), roles=catalog
            )

    def test_the_same_registry_in_both_places_is_one_source(self):
        tools = _registry()
        catalog = RoleCatalog(tools=tools)
        api = API.from_definition(
            _definition(), llm_interface=ScriptedLLM(), roles=catalog, tools=tools
        )
        assert api._tools is tools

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

    def test_a_catalog_with_no_tools_leaves_the_keyword_alone(self):
        tools = _registry()
        assert tools_for(tools, RoleCatalog()) is tools
        assert tools_for(None, RoleCatalog()) is None
        assert tools_for(None, None) is None

    def test_a_context_that_offers_tools_fills_the_api(self):
        tools = _registry()
        api = API.from_definition(
            _definition(), llm_interface=ScriptedLLM(), context=RunContext(tools=tools)
        )
        assert api._tools is tools
        with pytest.raises(ValueError, match="already supplies"):
            API.from_definition(
                _definition(),
                llm_interface=ScriptedLLM(),
                context=RunContext(tools=tools),
                tools=tools,
            )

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
    def test_a_mounted_tool_is_an_executable_by_id(self):
        registry = ExecutableRegistry()
        registry.mount_tools(_registry())
        tool = registry.get("add")
        assert isinstance(tool, ToolExecutable)
        assert isinstance(tool, Executable)
        assert (tool.id, tool.kind, tool.version) == ("add", "primitive", "1")
        assert tool.contract.inputs == ["a"] and tool.contract.outputs == ["value"]
        assert tool.optional_inputs == ("b",)
        assert tool.requires_approval is False
        assert registry.get("add", "1").id == "add"
        with pytest.raises(ExecutableNotFoundError):
            registry.get("add", "2")

    def test_an_unknown_id_is_still_not_found(self):
        registry = ExecutableRegistry()
        registry.mount_tools(_registry())
        with pytest.raises(ExecutableNotFoundError):
            registry.get("nope")

    def test_a_tool_registered_after_the_mount_is_found(self):
        tools = _registry("ping")
        registry = ExecutableRegistry()
        registry.mount_tools(tools)
        with pytest.raises(ExecutableNotFoundError):
            registry.get("add")
        tools.register_function(_add, name="add", description="late")
        assert registry.get("add").id == "add"
        assert registry.resolve_primitive("add").name == "add"

    def test_the_registry_resolves_the_same_identity_as_the_tool_targets(self):
        tools = _registry()
        registry = ExecutableRegistry()
        registry.mount_tools(tools)
        mounted = registry.resolve_primitive("add")
        bare = ToolTargets(tools).resolve_primitive("add")
        assert mounted.template_identity == bare.template_identity
        assert mounted.executable is not None and bare.executable is None
        assert mounted.executable.template_identity == bare.template_identity
        assert (
            describe_tool(tools.get("add")).template_identity == bare.template_identity
        )

    def test_a_tool_is_never_a_frame_and_is_not_listed(self):
        registry = ExecutableRegistry()
        registry.mount_tools(_registry())
        assert registry.resolve_target("add") is None
        assert registry.list() == []
        assert registry.resolve_primitive("nope") is None

    def test_with_no_mount_nothing_changes(self):
        registry = ExecutableRegistry()
        assert registry.resolve_primitive("add") is None
        with pytest.raises(ExecutableNotFoundError):
            registry.get("add")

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

    def test_the_registry_answers_through_the_bare_api_seam(self):
        tools = _registry()
        registry = ExecutableRegistry()
        registry.mount_tools(tools)
        api = API.from_definition(
            _definition(), llm_interface=ScriptedLLM(), targets=registry, tools=tools
        )
        pipeline = _pipeline(api)
        found = resolve_primitive(pipeline.target_resolver, pipeline.tools, "add")
        assert found is not None and found.executable is not None
        assert pipeline.target_resolver is registry

    async def test_a_mounted_unflagged_tool_runs_once(self):
        registry = ExecutableRegistry()
        registry.mount_tools(_registry())
        result = await registry.get("add").arun({"a": 2, "b": 3})
        assert result.status is Status.OK and result.outputs == {"value": 5}
        assert (
            result.identity.template_identity == registry.get("add").template_identity
        )
        again = registry.get("add").run({"a": 2})
        assert again.outputs == {"value": 3}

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

    def test_a_case_only_difference_collides(self):
        registry = ExecutableRegistry()
        registry.register(_Executable("Add"))
        with pytest.raises(NameCollisionError):
            registry.mount_tools(_registry())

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
                            "s": {"id": "s", "description": "s", "purpose": "s"}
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
    @pytest.mark.parametrize("name", ["_hidden", "-dash"])
    def test_a_leading_underscore_or_hyphen_cannot_be_mounted(self, name):
        tools = _registry("add")
        tools.register_function(_ping, name=name, description="odd")
        registry = ExecutableRegistry()
        with pytest.raises(ValueError, match=name):
            registry.mount_tools(tools)
        assert registry.resolve_primitive("add") is None  # nothing was mounted

    def test_every_offender_is_named_once_not_skipped(self):
        tools = ToolRegistry()
        for name in ("_a", "-b"):
            tools.register_function(_ping, name=name, description="odd")
        with pytest.raises(ValueError) as caught:
            ExecutableRegistry().mount_tools(tools)
        assert "'_a'" in str(caught.value) and "'-b'" in str(caught.value)

    def test_two_tools_that_differ_only_in_case_cannot_both_be_mounted(self):
        tools = ToolRegistry()
        tools.register_function(_ping, name="Search", description="a")
        tools.register_function(_ping, name="search", description="b")
        with pytest.raises(ValueError, match="differs only in case"):
            ExecutableRegistry().mount_tools(tools)

    def test_a_name_with_a_character_the_id_rule_refuses_is_named(self):
        assert tool_id_problem("ok-tool_1") is None
        assert "'_x'" in tool_id_problem("_x")
        assert tool_id_problem("") is not None

    def test_such_a_tool_is_not_resolvable_as_a_target_either(self):
        tools = ToolRegistry()
        tools.register_function(_ping, name="_hidden", description="odd")
        assert ToolTargets(tools).resolve_primitive("_hidden") is None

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
    def test_a_narrowed_mount_serves_only_the_named_tools(self):
        tools = _registry()
        mount = ToolMount(tools).subset(["add"])
        assert mount.executable("add").id == "add"
        assert mount.executable("ping") is None
        assert mount.tools is not tools

    def test_an_unknown_name_raises(self):
        with pytest.raises(ToolNotFoundError):
            ToolMount(_registry()).subset(["nope"])

    def test_tool_targets_narrow_through_the_registry_subset(self):
        tools = _registry()
        narrow = ToolTargets(tools).subset(["ping"])
        assert narrow.resolve_primitive("ping") is not None
        assert narrow.resolve_primitive("add") is None
        assert ToolTargets(tools).resolve_primitive("add") is not None  # not changed

    def test_a_narrowed_resolver_cannot_be_widened_by_a_later_registration(self):
        tools = _registry()
        narrow = ToolTargets(tools).subset(["ping"])
        tools.register_function(_add, name="extra", description="late")
        assert narrow.resolve_primitive("extra") is None


class TestTheContextCarriesTools:
    def test_the_run_context_keeps_derives_and_checks_tools(self):
        tools = _registry()
        context = RunContext(tools=tools)
        assert context.tools is tools
        assert context.derive(parent="p").tools is tools

    def test_a_body_run_builds_its_api_with_the_context_tools(self, monkeypatch):
        from fsm_llm.engine.executables import adapters

        seen: dict[str, Any] = {}
        real = adapters.API.from_definition

        def spy(definition, **kwargs):
            seen.update(kwargs)
            return real(definition, **kwargs)

        monkeypatch.setattr(adapters.API, "from_definition", spy)
        tools = _registry()
        from tests.test_fsm_llm.test_executable_adapters import _doc

        registry = ExecutableRegistry()
        executable = registry.add_document(_doc())
        executable.run(
            {"topic": "t"},
            context=RunContext(
                llm_interface=ScriptedLLM(default_response="r"), tools=tools
            ),
        )
        assert seen["tools"] is tools


class TestTheImportStaysLazy:
    def test_import_fsm_llm_loads_neither_the_tool_layer_nor_the_mount(self):
        code = (
            "import sys, fsm_llm\n"
            "assert 'fsm_llm.tools' not in sys.modules, 'tools'\n"
            "assert 'fsm_llm.policy' not in sys.modules, 'policy'\n"
            "assert 'fsm_llm.engine.executables' not in sys.modules\n"
            "assert 'fsm_llm.engine.executables.primitives' not in sys.modules\n"
            "assert 'fsm_llm.engine.kinds.primitives' in sys.modules\n"
        )
        done = subprocess.run(
            [sys.executable, "-I", "-c", code], capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr

    def test_the_engine_peer_seam_imports_no_tool_layer(self):
        code = (
            "import sys\n"
            "import fsm_llm.engine.kinds.primitives\n"
            "assert 'fsm_llm.tools' not in sys.modules\n"
            "assert 'fsm_llm.engine.executables' not in sys.modules\n"
        )
        done = subprocess.run(
            [sys.executable, "-I", "-c", code], capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr


def test_targets_with_tools_prefers_an_explicit_resolver():
    tools = _registry()
    resolver = object_resolver()
    assert targets_with_tools(resolver, tools) is resolver
    assert isinstance(targets_with_tools(None, tools), ToolTargets)
    assert targets_with_tools(None, None) is None


def test_tool_definition_is_still_the_store():
    tools = _registry()
    assert isinstance(tools.get("add"), ToolDefinition)
