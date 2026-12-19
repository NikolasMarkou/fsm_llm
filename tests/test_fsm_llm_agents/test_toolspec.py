"""ToolSpec layer (ported from 675b3cf, plan 944e2692 step 14, D-008).

``ToolAnnotations``, ``ToolDefinition.timeout_seconds``/``args_model``, the exact
argument schema that ``get_json_schemas`` emits (TOOL-04), the annotation
kwargs of ``@tool``/``register_function``, MCP annotation mapping, the
``RetryingToolRegistry`` rule (retry only idempotent/read-only tools, never a
call executed with ``gated=True``, TOOL-07), the ``gated`` keyword on every
``execute`` and the ``timeout_seconds`` enforced by ``ToolRegistry.execute``.
"""

from __future__ import annotations

import enum
import threading
import time
from typing import Any, Literal, Optional, Union
from unittest.mock import Mock

import pydantic
import pytest
from pydantic import BaseModel

from fsm_llm.agents import Agent, ToolAnnotations, tool
from fsm_llm.agents.tool_registries import CachingToolRegistry, RetryingToolRegistry
from fsm_llm.core.definitions import AgentError
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.testing import PromptGroundedLLM
from fsm_llm.tools import (
    ToolCall,
    ToolDefinition,
    ToolRegistry,
    ToolResult,
    schema_types,
)
from tests.pattern_runs import (
    ScriptedModel,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _params(fn: Any) -> dict[str, Any]:
    """The ``parameters`` object ``get_json_schemas`` emits for ``@tool`` *fn*."""
    registry = ToolRegistry()
    registry.register(fn._tool_definition)
    return registry.get_json_schemas()[0]["function"]["parameters"]


def _registered_params(fn: Any, **kwargs: Any) -> dict[str, Any]:
    registry = ToolRegistry()
    registry.register_function(fn, name="t", description="d", **kwargs)
    return registry.get_json_schemas()[0]["function"]["parameters"]


# ---------------------------------------------------------------------------
# TOOL-04: exact argument schemas (RED on the parent: every one was "string")
# ---------------------------------------------------------------------------


@tool
def typed(
    opt: Optional[int],  # noqa: UP045 - the typing spelling is the case under test
    either: Union[int, str],  # noqa: UP007
    choice: Literal["x", "y"],
    pipe: int | None = None,
) -> str:
    """A tool with non-trivial hints."""
    return "ok"


class TestExactArgumentSchema:
    def test_optional_int_is_integer_or_null(self):
        prop = _params(typed)["properties"]["opt"]
        assert prop.get("type") != "string"
        assert prop["anyOf"] == [{"type": "integer"}, {"type": "null"}]

    def test_pipe_union_with_none_is_integer_or_null(self):
        prop = _params(typed)["properties"]["pipe"]
        assert prop["anyOf"] == [{"type": "integer"}, {"type": "null"}]
        assert prop["default"] is None


# ---------------------------------------------------------------------------
# args_model: when it exists, what it validates, and that it is not dumped
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# ToolAnnotations, timeout_seconds and the decorator/registration kwargs
# ---------------------------------------------------------------------------


class TestToolAnnotations:
    def test_defaults_are_unknown(self):
        a = ToolAnnotations()
        assert (a.read_only, a.destructive, a.idempotent, a.open_world) == (
            None,
            None,
            None,
            None,
        )
        assert a.retry_safe is False

    def test_retry_safe(self, subtests):
        for kwargs, safe in [
            ({"idempotent": True}, True),
            ({"read_only": True}, True),
            ({"idempotent": False, "read_only": False}, False),
            ({"destructive": True, "open_world": True}, False),
        ]:
            with subtests.test(kwargs=kwargs, safe=safe):
                assert ToolAnnotations(**kwargs).retry_safe is safe

    def test_unknown_field_rejected(self):
        with pytest.raises(pydantic.ValidationError):
            ToolAnnotations(read_only=True, side_effect=True)  # type: ignore[call-arg]

    def test_frozen(self):
        with pytest.raises(pydantic.ValidationError):
            ToolAnnotations().idempotent = True  # type: ignore[misc]

    def test_decorator_accepts_annotations_and_timeout(self):
        @tool(annotations=ToolAnnotations(read_only=True), timeout_seconds=2.5)
        def look(q: str) -> str:
            """Look."""
            return q

        definition = look._tool_definition
        assert definition.annotations.read_only is True
        assert definition.timeout_seconds == 2.5

    def test_register_function_accepts_annotations_and_timeout(self):
        registry = ToolRegistry()
        registry.register_function(
            lambda q: q,
            name="look",
            description="d",
            annotations=ToolAnnotations(idempotent=True),
            timeout_seconds=1.0,
        )
        definition = registry.get("look")
        assert definition.annotations.idempotent is True
        assert definition.timeout_seconds == 1.0


# ---------------------------------------------------------------------------
# MCP annotations
# ---------------------------------------------------------------------------


def _mcp_tool(annotations: Any) -> Any:
    mcp_tool = Mock()
    mcp_tool.name = "remote"
    mcp_tool.description = "Remote tool"
    mcp_tool.inputSchema = None
    mcp_tool.input_schema = None  # a bare Mock invents a truthy attribute
    mcp_tool.annotations = annotations
    return mcp_tool


def _convert(mcp_tool: Any) -> ToolDefinition:
    from fsm_llm.agents.mcp import MCPToolProvider

    provider = MCPToolProvider.__new__(MCPToolProvider)
    provider._server_params = "mock_params"
    provider._server_url = None
    return provider._convert_mcp_tool(mcp_tool)


class TestMCPAnnotations:
    def test_missing_annotations_are_unknown(self):
        assert _convert(_mcp_tool(None)).annotations == ToolAnnotations()


# ---------------------------------------------------------------------------
# TOOL-07: RetryingToolRegistry retries only retry-safe, never gated calls
# ---------------------------------------------------------------------------


def _failing_registry(
    runs: list[str],
    *,
    annotations: ToolAnnotations | None = None,
    requires_approval: bool = False,
    max_retries: int = 3,
) -> RetryingToolRegistry:
    def pay(amount: str) -> str:
        runs.append(amount)
        raise RuntimeError("gateway down")

    registry = RetryingToolRegistry(max_retries=max_retries)
    registry.register_function(
        pay,
        name="pay",
        description="d",
        requires_approval=requires_approval,
        annotations=annotations,
    )
    return registry


_CALL = ToolCall(tool_name="pay", parameters={"amount": "9"})


class TestRetryRule:
    def test_unknown_tool_is_not_retried(self):
        registry = RetryingToolRegistry(max_retries=3)
        result = registry.execute(ToolCall(tool_name="ghost"))
        assert result.success is False


def _pay_run(registry: ToolRegistry, *, gate: bool) -> list[str]:
    """One graph ``react`` run that selects ``pay``; the policy gates every call (or no HITL) and only
    the first ask is approved. Returns the tools the approver was asked about."""
    asks: list[str] = []

    def approve(request: Any) -> bool:
        asks.append(request.tool_name)
        return len(asks) == 1

    hitl = (
        HumanInTheLoop(
            approval_policy=_policy_gates_everything, approval_callback=approve
        )
        if gate
        else None
    )
    Agent(
        "react",
        registry,
        model="m",
        max_iterations=4,
        hitl=hitl,
        llm_interface=ScriptedModel("pay", tool_input={"amount": "9"}),
    ).run("pay")
    return asks


def _policy_gates_everything(call: ToolCall, context: dict[str, Any]) -> bool:
    return True


class TestPolicyGatedToolIsNotRetried:
    """RED on the parent: a tool only a HITL *policy* gates (no
    ``requires_approval`` flag) was retried after its one approval."""

    def test_approved_policy_gated_call_runs_once(self):
        runs: list[str] = []
        asks = _pay_run(_failing_registry(runs), gate=True)
        assert asks and runs == ["9"], "the approved call was re-run by the registry"

    def test_approved_idempotent_call_runs_once(self):
        runs: list[str] = []
        _pay_run(
            _failing_registry(runs, annotations=ToolAnnotations(idempotent=True)),
            gate=True,
        )
        assert runs == ["9"]


# ---------------------------------------------------------------------------
# `gated` is an explicit keyword on every execute (no context variable)
# ---------------------------------------------------------------------------


def _execute_implementations() -> list[type[ToolRegistry]]:
    from fsm_llm.agents.tool_registries import OverlayToolRegistry

    return [
        ToolRegistry,
        CachingToolRegistry,
        RetryingToolRegistry,
        OverlayToolRegistry,
    ]


class TestGatedKeyword:
    def test_the_engine_passes_gated_only_for_a_granted_call(self):
        seen: list[bool] = []

        class Spy(ToolRegistry):
            def execute(self, tool_call: ToolCall, *, gated: bool = False):
                seen.append(gated)
                return super().execute(tool_call, gated=gated)

        def pay(amount: str) -> str:
            return "paid"

        registry = Spy()
        registry.register_function(pay, name="pay", description="d")
        _pay_run(registry, gate=True)
        assert seen == [True]
        seen.clear()
        _pay_run(registry, gate=False)
        assert seen and set(seen) == {False}


# ---------------------------------------------------------------------------
# timeout_seconds is enforced by ToolRegistry.execute
# ---------------------------------------------------------------------------


def _capture_warnings() -> tuple[Any, list[str], int]:
    from fsm_llm.logging import logger

    logger.enable("fsm_llm")
    captured: list[str] = []
    sink_id = logger.add(lambda msg: captured.append(str(msg)), level="WARNING")
    return logger, captured, sink_id


def _tool_thread(name: str) -> threading.Thread:
    threads = [t for t in threading.enumerate() if t.name == f"fsm-llm-tool-{name}"]
    assert len(threads) == 1, threads
    return threads[0]


class TestTimeoutEnforced:
    def test_slow_tool_fails_fast(self, timing_factor):
        def slow() -> str:
            time.sleep(2.0 * timing_factor)
            return "done"

        registry = ToolRegistry()
        registry.register_function(
            slow, name="slow", description="d", timeout_seconds=0.2
        )
        start = time.monotonic()
        result = registry.execute(ToolCall(tool_name="slow"))
        elapsed = time.monotonic() - start
        assert result.success is False
        assert "timed out after 0.2 s" in (result.error or "")
        assert elapsed < 1.0 * timing_factor

    def test_tool_raising_before_the_timeout_is_a_failed_call(self, timing_factor):
        def boom() -> str:
            raise ValueError("bad input")

        registry = ToolRegistry()
        registry.register_function(
            boom, name="boom", description="d", timeout_seconds=5.0
        )
        start = time.monotonic()
        result = registry.execute(ToolCall(tool_name="boom"))
        assert time.monotonic() - start < 1.0 * timing_factor
        assert result.success is False
        assert result.error == "bad input"

    def test_registry_lock_is_free_while_a_tool_runs(self):
        release = threading.Event()

        def hold() -> str:
            release.wait(5.0)
            return "ok"

        registry = ToolRegistry()
        registry.register_function(
            hold, name="hold", description="d", timeout_seconds=5.0
        )
        results: list[Any] = []
        caller = threading.Thread(
            target=lambda: results.append(registry.execute(ToolCall(tool_name="hold")))
        )
        caller.start()
        try:
            _wait_for_thread("fsm-llm-tool-hold")
            lock = registry._registry._lock
            acquired = lock.acquire(timeout=1.0)
            assert acquired, "the registry lock is held across the tool call"
            lock.release()
            registry.register_function(lambda: "x", name="other", description="d")
        finally:
            release.set()
            caller.join(5.0)
        assert results[0].success is True


def _wait_for_thread(name: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(t.name == name for t in threading.enumerate()):
            return
        time.sleep(0.01)
    raise AssertionError(f"thread {name} never started")


class _Color(str, enum.Enum):
    RED = "red"
    BLUE = "blue"


class _Size(enum.IntEnum):
    S = 1
    L = 2


def _paint(color: _Color, size: _Size = _Size.S) -> str:
    """Paint the fence."""
    return f"{color.value} {int(size)}"


def _enum_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(_paint, name="paint")
    return registry


class TestRefParametersKeepTheirType:
    def test_optional_enum_is_string_or_null(self):
        root = {
            "$defs": {"Color": {"enum": ["red"], "type": "string"}},
        }
        prop = {"anyOf": [{"$ref": "#/$defs/Color"}, {"type": "null"}]}
        assert schema_types(prop, root=root) == ["string", "null"]


class TestAgentsThatNeverPassGatedRunOldRegistries:
    """D-033 says REWOO and native_fc call ``execute(call)`` and so accept an override written
    against the old signature (ParallelReact's tools run in the engine, which passes ``gated=``)."""

    def test_parallel_react_refuses_the_old_registry_at_the_start_of_a_run(self):
        """Its tools are run by the engine, which passes ``gated=`` (plan e2f26d0e step 10.2), so an
        override written against the old signature is refused before any model call, as for the
        graph react."""
        llm = PromptGroundedLLM(
            facts={
                "tool_calls": (
                    [{"tool_name": "echo", "tool_input": {"q": "hi"}}],
                    "echo hi",
                ),
            }
        )
        agent = Agent(
            "parallel_react",
            _with_tool(_OldRegistry()),
            model="m",
            max_iterations=2,
            llm_interface=llm,
        )
        with pytest.raises(AgentError, match="gated"):
            agent.run("echo hi")
        assert not llm.requests, "the refusal comes before any model call"


class _Inner(BaseModel):
    title: str


def _typed_search(
    query: str,
    limit: Optional[int] = None,  # noqa: UP045 (the review case, verbatim)
    inner: _Inner | None = None,
) -> str:
    """Search the catalogue."""
    return query


class TestPromptSchemaSource:
    def _registry(self) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register_function(_typed_search, name="search")
        return registry

    def test_description_shows_optional_int_as_integer_or_null(self):
        text = self._registry().to_prompt_description()
        assert "limit [optional] (integer or null)" in text
        assert "query [REQUIRED] (string)" in text
        assert "inner [optional] (object or null)" in text

    def test_prompt_mode_agent_is_shown_integer_or_null(self):
        """The text a ReAct agent's model actually receives."""
        llm = PromptGroundedLLM()
        agent = Agent(
            "react", self._registry(), model="m", max_iterations=1, llm_interface=llm
        )
        try:
            agent.run("find shoes")
        except AgentError:
            pass
        prompts = [request.system_prompt for request in llm.calls("extract_field")]
        assert prompts
        assert any("limit [optional] (integer or null)" in p for p in prompts)
        assert not any("limit [optional] (string)" in p for p in prompts)


class _OldRegistry(ToolRegistry):
    def execute(self, tool_call: ToolCall) -> ToolResult:  # type: ignore[override]
        return super().execute(tool_call)


class _KwargsRegistry(ToolRegistry):
    def execute(self, tool_call: ToolCall, **kwargs: Any) -> ToolResult:
        return super().execute(tool_call, **kwargs)


def _with_tool(registry: ToolRegistry) -> ToolRegistry:
    registry.register_function(lambda q: q, name="echo", description="Echo q")
    return registry


class TestGatedKeywordRequired:
    """Refused where ``gated=`` can be passed (a graph run of the agent's own tools), before
    any model call."""
