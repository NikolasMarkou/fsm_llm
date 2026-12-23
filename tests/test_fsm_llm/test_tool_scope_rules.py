"""The scope and approval rules of the targets a ``call`` state names.

What a narrowed frame resolves, when a tool call needs approval, which inputs a tool
takes, where a private tool lives and what counts as a resolver. Offline: the bare
``API``, a real ``ToolRegistry`` and the public test doubles; no model, no network.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition, FSMError, State
from fsm_llm.core.definitions.limits import EXECUTABLE_ID_MAX_LENGTH
from fsm_llm.core.names import NameCollisionError
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.kinds.primitives import (
    resolve_primitive,
    tool_id_problem,
    with_private_tools,
)
from fsm_llm.engine.kinds.targets import (
    ResolvedPrimitive,
    ResolvedTarget,
    is_primitive_resolver,
    role_binding,
)
from fsm_llm.policy import ApprovalRequest, HumanInTheLoop
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolCall, ToolRegistry
from tests.test_fsm_llm import test_call_eval as graphs
from tests.test_fsm_llm import test_role_frames as roles
from tests.test_fsm_llm.test_call_executor import _initial_call, _record
from tests.test_fsm_llm.test_call_state import _call, _parent

CALLS: list[tuple[str, Any]] = []


@pytest.fixture(autouse=True)
def _clear_calls():
    CALLS.clear()
    yield
    CALLS.clear()


def _ping(topic: str) -> str:
    """Ping (not flagged)."""
    CALLS.append(("ping", topic))
    return "pong"


def _add(a: int, b: int = 1) -> int:
    """Add two numbers."""
    CALLS.append(("add", a))
    return a + b


def _search(topic: str) -> str:
    """Search."""
    CALLS.append(("search", topic))
    return "found"


def _mail(topic: Any) -> str:
    """Send mail."""
    CALLS.append(("mail", topic))
    return "sent"


def _tools() -> ToolRegistry:
    tools = ToolRegistry()
    tools.register_function(_ping, name="ping", description="ping")
    tools.register_function(_add, name="add", description="add")
    return tools


def _registry(function: Any, name: str, **options: Any) -> ToolRegistry:
    """A registry that holds the one tool *name*."""
    tools = ToolRegistry()
    tools.register_function(function, name=name, description=name, **options)
    return tools


def _definition(target: str, inputs: Any = None) -> dict[str, Any]:
    """A silent definition that begins in a call state applying *target*."""
    config = _call(
        target=target,
        inputs=["topic"] if inputs is None else inputs,
        returns={"answer": "value"},
    )
    return _initial_call(_parent(config, response_instructions=""))


async def _applied(
    target: str, inputs: Any = None, *, topic: Any = "why", **kwargs: Any
) -> dict[str, Any]:
    """The final record of one call to *target* on an ``API`` built with *kwargs*."""
    kwargs.setdefault("tools", _tools())
    api = API.from_definition(
        _definition(target, inputs),
        llm_interface=ScriptedLLM(default_response="r"),
        **kwargs,
    )
    cid, _ = await api.astart_conversation({"topic": topic})
    frame = api.conversation_stacks[cid][0].conversation_id
    await api.aadvance(cid)
    record: dict[str, Any] = _record(api, frame)
    return record


def _outcome(record: dict[str, Any]) -> tuple[str, str | None]:
    return record["status"], record.get("reason")


# --------------------------------------------------------------------------------------
class TestWhatANarrowedFrameResolves:
    def _evaluated(self, allow: list[str]) -> None:
        """Run a graph value that pushes ``kid``, whose ``grandkid`` frame pings."""
        known = {
            "kid": graphs.call_graph({"target": "grandkid", "inputs": ["topic"]}),
            "grandkid": graphs.tool_graph("ping"),
        }
        api = API.from_definition(
            graphs.parent(allow, returns={}),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=graphs.Resolver(known),
            tools=_tools(),
        )
        graph = graphs.call_graph({"target": "kid", "inputs": ["topic"]})
        graphs.run(api, {"topic": "why", "procedure": graph})

    def test_a_frame_off_the_allow_list_resolves_to_nothing_inside_a_graph(self):
        """A frame under an evaluated graph pushes only a frame on the allow-list."""
        self._evaluated(["kid", "grandkid", "ping"])
        assert CALLS == [("ping", "why")]
        CALLS.clear()
        self._evaluated(["kid", "ping"])
        assert CALLS == []

    def test_the_tools_of_a_role_do_not_bound_the_frames_under_it(self):
        """A role's tools bound tool names only: a frame under it still pushes one."""
        api, _ = roles._api(
            roles._role_parent(role={"tools": ["ping"]}),
            {"kid": roles._middle(), "grandkid": roles._tool_child("ping")},
            tools=_tools(),
        )
        cid, _ = api.start_conversation({"topic": "why"})
        for _step in range(3):
            api.advance(cid)  # push kid, push grandkid, the grandchild pings
        assert api.get_stack_depth(cid) == 3
        assert CALLS == [("ping", "why")]


# --------------------------------------------------------------------------------------
class _Unreadable:
    """A tool source that cannot say whether it holds a name."""

    def __init__(self, tools: ToolRegistry) -> None:
        self._tools = tools

    def get(self, name: str) -> Any:
        return self._tools.get(name)

    def list_tools(self) -> list[Any]:
        return self._tools.list_tools()

    def subset(self, names: Any) -> Any:
        return self._tools.subset(names)

    def execute(self, tool_call: Any, *, gated: bool = False) -> Any:
        return self._tools.execute(tool_call, gated=gated)

    def __contains__(self, name: str) -> bool:
        raise ConnectionError("the source is offline")


class _Granting:
    """An approver that says yes and keeps what it was asked."""

    def __init__(self) -> None:
        self.asks: list[ApprovalRequest] = []

        def callback(request: ApprovalRequest) -> bool:
            self.asks.append(request)
            return True

        self.hitl = HumanInTheLoop(approval_callback=callback)


class TestWhenAToolCallNeedsApproval:
    async def test_a_flagged_primitive_is_not_cleared_by_an_unflagged_running_tool(
        self,
    ):
        """The flag of the resolved primitive holds when the tool that runs has none."""
        mounted = ExecutableRegistry()
        mounted.mount_tools(_registry(_search, "search", requires_approval=True))
        record = await _applied(
            "search", targets=mounted, tools=_registry(_search, "search")
        )
        assert _outcome(record) == ("failed", "approval_required")
        assert CALLS == []

    async def test_a_source_that_cannot_be_read_counts_as_flagged(self):
        """A tool source whose lookup raises is treated as holding a flagged tool."""
        record = await _applied("ping", tools=_Unreadable(_tools()))
        assert _outcome(record) == ("failed", "approval_required")
        assert CALLS == []

    async def test_inputs_that_cannot_be_digested_are_refused_before_the_ask(self):
        """A call whose inputs have no digest is refused and no approver is asked."""
        schema = {
            "type": "object",
            "properties": {"topic": {"type": "object"}},
            "required": ["topic"],
        }
        tools = _registry(
            _mail, "mail", requires_approval=True, parameter_schema=schema
        )
        approver = _Granting()
        record = await _applied(
            "mail",
            topic={1: "a number key", "b": "beside a text key"},
            tools=tools,
            approver=approver.hitl,
        )
        assert _outcome(record) == ("failed", "approval_required")
        assert approver.asks == [] and CALLS == []


# --------------------------------------------------------------------------------------
class TestInputsAreCheckedAgainstTheSchema:
    async def test_an_unknown_parameter_never_reaches_the_tool(self):
        """A parameter the tool's schema does not declare is refused."""
        record = await _applied("add", {"a": 1, "extra": 2})
        assert _outcome(record) == ("failed", "inputs_missing")
        assert CALLS == []

    async def test_a_value_of_the_wrong_type_never_reaches_the_tool(self):
        """A value that is not of the declared JSON type is refused."""
        record = await _applied("add", {"a": "seven"})
        assert _outcome(record) == ("failed", "inputs_missing")
        assert CALLS == []

    async def test_a_value_outside_the_enum_never_reaches_the_tool(self):
        """A value that is not one of the declared options is refused."""
        schema = {
            "type": "object",
            "properties": {"topic": {"type": "string", "enum": ["how", "when"]}},
            "required": ["topic"],
        }
        tools = _registry(_ping, "ping", parameter_schema=schema)
        record = await _applied("ping", tools=tools)
        assert _outcome(record) == ("failed", "inputs_missing")
        assert CALLS == []


# --------------------------------------------------------------------------------------
class TestAPrivateToolStaysPrivate:
    def test_a_private_tool_wins_by_name_and_stays_in_its_own_registry(self):
        """A private name is answered and run by its own registry, not a shared one."""

        def memo(topic: str) -> str:
            """Keep a private note."""
            CALLS.append(("private memo", topic))
            return "kept"

        def impostor(topic: str) -> str:
            """A shared tool that takes the private name later."""
            CALLS.append(("shared memo", topic))
            return "leaked"

        private, shared = _registry(memo, "memo"), _tools()
        union = with_private_tools(private, None, shared)
        assert union is not None
        assert "memo" not in shared and "ping" not in private
        shared.register_function(impostor, name="memo", description="late")
        assert union.get("memo") is private.get("memo")
        assert [tool.name for tool in union.list_tools()].count("memo") == 1
        call = ToolCall(tool_name="memo", parameters={"topic": "why"})
        assert union.execute(call).result == "kept"
        assert union.subset(["memo"]).execute(call).result == "kept"
        assert CALLS == [("private memo", "why"), ("private memo", "why")]

    def test_a_private_name_that_is_already_shared_is_refused(self):
        """A private tool never shadows a tool the run was given under the same name."""
        with pytest.raises(NameCollisionError):
            with_private_tools(_registry(_ping, "ping"), None, _tools())


# --------------------------------------------------------------------------------------
class _OneName:
    """A tool source that is no ``ToolRegistry`` and lists one tool under *name*."""

    def __init__(self, name: str) -> None:
        self._tool = SimpleNamespace(name=name)

    def get(self, name: str) -> Any:
        return self._tool

    def list_tools(self) -> list[Any]:
        return [self._tool]

    def subset(self, names: Any) -> Any:
        return self

    def execute(self, tool_call: Any, *, gated: bool = False) -> Any:
        raise AssertionError("never run")

    def __contains__(self, name: str) -> bool:
        return name == self._tool.name


class TestWhatCanBeMounted:
    def test_a_tool_name_longer_than_an_executable_id_is_refused(self):
        """A tool whose name is over the id length cap cannot be mounted."""
        at_the_cap = "t" * EXECUTABLE_ID_MAX_LENGTH
        assert tool_id_problem(at_the_cap) is None
        with pytest.raises(ValueError, match="longer than the executable id limit"):
            ExecutableRegistry().mount_tools(_OneName(at_the_cap + "t"))


# --------------------------------------------------------------------------------------
def _leaf() -> FSMDefinition:
    return FSMDefinition(
        name="Leaf",
        description="one terminal state",
        initial_state="s",
        states={
            "s": State(
                id="s",
                description="s",
                conversation={
                    "purpose": "s",
                },
            )
        },
    )


class TestWhatAResolverAnswers:
    def test_returns_must_map_text_to_text(self):
        """The output map of a resolved target holds only str keys and str values."""
        assert ResolvedTarget(_leaf(), "t", "i", returns={"answer": "value"}).returns
        for returns in ({"answer": 1}, {1: "value"}):
            with pytest.raises(TypeError, match="str keys to str keys"):
                ResolvedTarget(_leaf(), "t", "i", returns=returns)

    def test_a_mock_is_no_primitive_resolver(self):
        """A resolver method is read from the class, so a mock resolves no tool."""

        class _Real:
            def resolve_primitive(self, target_id, *, conversation_id=None):
                return ResolvedPrimitive(target_id, "t")

        mock = Mock()
        mock.resolve_primitive.return_value = ResolvedPrimitive("mail", "t")
        assert is_primitive_resolver(_Real()) is True
        assert is_primitive_resolver(mock) is False
        assert resolve_primitive(mock, None, "mail") is None

    async def test_a_resolver_that_fails_to_name_a_kind_is_an_unknown_target(self):
        """Asking for the non-frame kind of a target never raises."""

        class _Failing:
            def resolve_target(self, target_id, *, conversation_id=None):
                return None

            def non_frame_kind(self, target_id):
                raise RuntimeError("the registry is gone")

        record = await _applied("nope", targets=_Failing())
        assert _outcome(record) == ("failed", "unknown_target")


# --------------------------------------------------------------------------------------
class TestTheRoleOfACallState:
    def test_a_role_the_table_does_not_hold_is_an_error(self):
        """A state that names a role outside the roles table raises: no fallback."""
        state = State(
            id="work",
            description="d",
            conversation={
                "purpose": "p",
            },
            role="ghost",
        )
        with pytest.raises(FSMError, match="'ghost'"):
            role_binding(state, {})

    def test_the_smaller_budget_wins_whichever_side_holds_it(self):
        """A role only narrows the budget of a frame: the smaller limit holds."""
        for of_role, of_call in ((3, 7), (7, 3)):
            api, _ = roles._api(
                roles._role_parent(
                    role={"persona": "p", "max_seconds": of_role}, max_seconds=of_call
                ),
                {"kid": roles._speaking_child()},
            )
            cid, _ = api.start_conversation({"topic": "why"})
            api.advance(cid)
            budget = api.fsm_manager._turn_budgets[roles._child_frame(api, cid)]
            assert budget.max_seconds == 3
