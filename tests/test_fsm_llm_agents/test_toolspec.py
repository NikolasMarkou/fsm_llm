"""ToolSpec layer (ported from 675b3cf, plan 944e2692 step 14, D-008).

``ToolAnnotations``, ``ToolDefinition.timeout_seconds``/``args_model``, the exact
argument schema that ``get_json_schemas`` emits (TOOL-04), the annotation
kwargs of ``@tool``/``register_function``, MCP annotation mapping, the
``RetryingToolRegistry`` rule (retry only idempotent/read-only tools, never a
call executed with ``gated=True``, TOOL-07), the ``gated`` keyword on every
``execute`` and the ``timeout_seconds`` enforced by ``ToolRegistry.execute``.
"""

from __future__ import annotations

import asyncio
import enum
import inspect
import json
import threading
import time
from typing import Annotated, Any, Literal, Optional, Union
from unittest.mock import Mock

import pydantic
import pytest
from pydantic import BaseModel

from fsm_llm.agents import (
    AgentConfig,
    NativeFunctionCallingReactAgent,
    PlanExecuteAgent,
    ReactAgent,
    ReflexionAgent,
    REWOOAgent,
    ToolAnnotations,
    tool,
)
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.handlers import AgentHandlers
from fsm_llm.agents.parallel_react import ParallelReactAgent
from fsm_llm.agents.prompts import build_think_extraction_instructions
from fsm_llm.agents.tool_registries import CachingToolRegistry, RetryingToolRegistry
from fsm_llm.core.definitions import AgentError
from fsm_llm.testing import PromptGroundedLLM
from fsm_llm.tools import (
    ToolCall,
    ToolDefinition,
    ToolRegistry,
    ToolResult,
    schema_types,
)
from tests.test_fsm_llm_agents import test_native_fc_golden as golden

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

    def test_union_int_str_lists_both(self):
        prop = _params(typed)["properties"]["either"]
        assert prop["anyOf"] == [{"type": "integer"}, {"type": "string"}]

    def test_literal_is_an_enum(self):
        prop = _params(typed)["properties"]["choice"]
        assert prop["enum"] == ["x", "y"]

    def test_pipe_union_with_none_is_integer_or_null(self):
        prop = _params(typed)["properties"]["pipe"]
        assert prop["anyOf"] == [{"type": "integer"}, {"type": "null"}]
        assert prop["default"] is None

    def test_required_lists_only_parameters_without_defaults(self):
        assert _params(typed)["required"] == ["opt", "either", "choice"]

    def test_register_function_emits_the_same_schema(self):
        def fn(n: Optional[int], mode: Literal["a", "b"] = "a") -> str:  # noqa: UP045
            return "ok"

        params = _registered_params(fn)
        assert params["properties"]["n"]["anyOf"] == [
            {"type": "integer"},
            {"type": "null"},
        ]
        assert params["properties"]["mode"]["enum"] == ["a", "b"]
        assert params["required"] == ["n"]

    def test_parameter_schema_stays_coarse_for_the_binder(self):
        # The dict-style binder reads the coarse schema; the provider schema
        # and the prompt description read the args_model schema (D-033).
        schema = typed._tool_definition.parameter_schema
        assert schema["properties"]["opt"] == {"type": "string"}

    def test_no_pydantic_titles_leak(self):
        params = _params(typed)
        assert "title" not in params
        assert all("title" not in p for p in params["properties"].values())

    def test_a_parameter_named_title_is_kept(self):
        @tool
        def post(title: str, body: str = "") -> str:
            """Post."""
            return title

        params = _params(post)
        assert params["properties"]["title"] == {"type": "string"}
        assert params["required"] == ["title"]

    def test_annotated_description_reaches_the_schema(self):
        @tool
        def search(query: Annotated[str, "what to look for"]) -> str:
            """Search."""
            return query

        assert _params(search)["properties"]["query"] == {
            "type": "string",
            "description": "what to look for",
        }

    def test_list_param_keeps_items(self):
        @tool
        def tag(names: list[str]) -> str:
            """Tag."""
            return ",".join(names)

        assert _params(tag)["properties"]["names"] == {
            "type": "array",
            "items": {"type": "string"},
        }

    def test_simple_tool_shape_matches_the_coarse_schema(self):
        # Tools whose params are all ``str``: the emitted schema is unchanged
        # for them.
        @tool
        def read_file(path: str) -> str:
            """Read."""
            return path

        assert _params(read_file) == {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }


# ---------------------------------------------------------------------------
# args_model: when it exists, what it validates, and that it is not dumped
# ---------------------------------------------------------------------------


class TestArgsModel:
    def test_typed_tool_has_a_model(self):
        model = typed._tool_definition.args_model
        assert model is not None
        assert issubclass(model, pydantic.BaseModel)

    def test_model_validates_and_coerces(self):
        model = typed._tool_definition.args_model
        args = model.model_validate({"opt": "5", "either": "a", "choice": "x"})
        assert args.opt == 5
        assert args.pipe is None
        with pytest.raises(pydantic.ValidationError):
            model.model_validate({"opt": 1, "either": 1, "choice": "z"})

    def test_excluded_from_dumps(self):
        dump = typed._tool_definition.model_dump()
        assert "args_model" not in dump
        assert "execute_fn" not in dump
        assert dump["annotations"] == {
            "read_only": None,
            "destructive": None,
            "idempotent": None,
            "open_world": None,
        }
        assert dump["timeout_seconds"] is None

    def test_dict_style_tool_has_no_model_and_keeps_working(self):
        seen: list[dict[str, Any]] = []

        def legacy(params: dict) -> str:
            seen.append(params)
            return "ok"

        registry = ToolRegistry()
        registry.register_function(legacy, name="d", description="d")
        definition = registry.get("d")
        assert definition.args_model is None
        assert definition.parameter_schema == {}
        result = registry.execute(ToolCall(tool_name="d", parameters={"a": 1}))
        assert result.success
        assert seen == [{"a": 1}]
        assert registry.get_json_schemas()[0]["function"]["parameters"] == {
            "type": "object",
            "properties": {},
        }

    def test_unannotated_param_has_no_model(self):
        def fn(a: int, b) -> str:  # type: ignore[no-untyped-def]
            return "ok"

        registry = ToolRegistry()
        registry.register_function(fn, name="u", description="d")
        assert registry.get("u").args_model is None
        # The coarse schema is emitted instead.
        params = registry.get_json_schemas()[0]["function"]["parameters"]
        assert params["properties"]["b"] == {"type": "string"}

    def test_var_keyword_tool_has_no_model(self):
        @tool
        def fn(a: int, **extra: Any) -> str:
            """Kw."""
            return "ok"

        assert fn._tool_definition.args_model is None

    def test_explicit_schema_has_no_model(self):
        schema = {"properties": {"q": {"type": "string"}}, "required": ["q"]}

        @tool(parameter_schema=schema)
        def fn(q: Optional[int]) -> str:  # noqa: UP045
            """Explicit."""
            return "ok"

        assert fn._tool_definition.args_model is None
        assert _params(fn)["properties"] == {"q": {"type": "string"}}

    def test_unschemable_type_falls_back(self):
        class Opaque:
            pass

        def fn(thing: Opaque) -> str:
            return "ok"

        registry = ToolRegistry()
        registry.register_function(fn, name="o", description="d")
        assert registry.get("o").args_model is None

    def test_partial_gets_a_model_from_the_wrapped_function(self):
        import functools

        def fn(a: int, b: Optional[int] = None) -> str:  # noqa: UP045
            return "ok"

        registry = ToolRegistry()
        registry.register_function(functools.partial(fn), name="p", description="d")
        params = registry.get_json_schemas()[0]["function"]["parameters"]
        assert params["properties"]["b"]["anyOf"][1] == {"type": "null"}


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

    @pytest.mark.parametrize(
        ("kwargs", "safe"),
        [
            ({"idempotent": True}, True),
            ({"read_only": True}, True),
            ({"idempotent": False, "read_only": False}, False),
            ({"destructive": True, "open_world": True}, False),
        ],
    )
    def test_retry_safe(self, kwargs, safe):
        assert ToolAnnotations(**kwargs).retry_safe is safe

    def test_unknown_field_rejected(self):
        with pytest.raises(pydantic.ValidationError):
            ToolAnnotations(read_only=True, side_effect=True)  # type: ignore[call-arg]

    def test_frozen(self):
        with pytest.raises(pydantic.ValidationError):
            ToolAnnotations().idempotent = True  # type: ignore[misc]

    def test_definitions_do_not_share_an_instance(self):
        a = ToolDefinition(name="a", description="d")
        b = ToolDefinition(name="b", description="d")
        assert a.annotations == b.annotations == ToolAnnotations()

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

    @pytest.mark.parametrize("bad", [0, -1.0])
    def test_timeout_must_be_positive(self, bad):
        with pytest.raises(pydantic.ValidationError):
            ToolDefinition(name="a", description="d", timeout_seconds=bad)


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
    def test_camel_case_hints_mapped(self):
        hints = Mock(spec=["readOnlyHint", "destructiveHint", "idempotentHint"])
        hints.readOnlyHint = True
        hints.destructiveHint = False
        hints.idempotentHint = True
        definition = _convert(_mcp_tool(hints))
        assert definition.annotations == ToolAnnotations(
            read_only=True, destructive=False, idempotent=True
        )

    def test_snake_case_dict_mapped(self):
        definition = _convert(
            _mcp_tool({"open_world_hint": True, "idempotent_hint": False})
        )
        assert definition.annotations == ToolAnnotations(
            open_world=True, idempotent=False
        )

    def test_missing_annotations_are_unknown(self):
        assert _convert(_mcp_tool(None)).annotations == ToolAnnotations()

    def test_non_bool_hints_ignored(self):
        # A bare Mock answers every attribute with a (truthy) Mock.
        assert _convert(_mcp_tool(Mock())).annotations == ToolAnnotations()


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
    def test_unannotated_tool_is_not_retried(self):
        runs: list[str] = []
        result = _failing_registry(runs).execute(_CALL)
        assert result.success is False
        assert runs == ["9"]

    @pytest.mark.parametrize(
        "annotations",
        [ToolAnnotations(idempotent=True), ToolAnnotations(read_only=True)],
        ids=["idempotent", "read_only"],
    )
    def test_retry_safe_tool_is_retried(self, annotations):
        runs: list[str] = []
        _failing_registry(runs, annotations=annotations).execute(_CALL)
        assert runs == ["9"] * 4

    def test_flagged_idempotent_tool_is_not_retried(self):
        runs: list[str] = []
        _failing_registry(
            runs, annotations=ToolAnnotations(idempotent=True), requires_approval=True
        ).execute(_CALL)
        assert runs == ["9"]

    def test_gated_call_is_not_retried(self):
        runs: list[str] = []
        registry = _failing_registry(runs, annotations=ToolAnnotations(idempotent=True))
        registry.execute(_CALL, gated=True)
        assert runs == ["9"]
        registry.execute(_CALL)  # an ungated call is retried again
        assert runs == ["9"] * 5

    def test_unknown_tool_is_not_retried(self):
        registry = RetryingToolRegistry(max_retries=3)
        result = registry.execute(ToolCall(tool_name="ghost"))
        assert result.success is False

    def test_success_is_not_rerun(self):
        runs: list[str] = []

        def pay(amount: str) -> str:
            runs.append(amount)
            return "ok"

        registry = RetryingToolRegistry(max_retries=3)
        registry.register_function(
            pay,
            name="pay",
            description="d",
            annotations=ToolAnnotations(idempotent=True),
        )
        assert registry.execute(_CALL).success
        assert runs == ["9"]


def _approved_context() -> dict[str, Any]:
    """The executor's context on ``act`` entry after an approval of ``pay``."""
    return {
        ContextKeys.TASK: "pay",
        ContextKeys.TOOL_NAME: "pay",
        ContextKeys.TOOL_INPUT: {"amount": "9"},
        ContextKeys.APPROVAL_GRANTED: True,
        ContextKeys.APPROVAL_REQUIRED: False,
        ContextKeys.DRIVER_APPROVAL: {
            "tool_name": "pay",
            "parameters": {"amount": "9"},
        },
        ContextKeys.OBSERVATIONS: [],
        ContextKeys.AGENT_TRACE: [],
    }


def _policy_gates_everything(call: ToolCall, context: dict[str, Any]) -> bool:
    return True


class TestPolicyGatedToolIsNotRetried:
    """RED on the parent: a tool only a HITL *policy* gates (no
    ``requires_approval`` flag) was retried after its one approval."""

    def test_approved_policy_gated_call_runs_once(self):
        runs: list[str] = []
        registry = _failing_registry(runs)
        handlers = AgentHandlers(registry, requires_approval=_policy_gates_everything)
        delta = handlers.execute_tool(_approved_context())
        assert runs == ["9"], "the approved call was re-run by the registry"
        assert delta[ContextKeys.TOOL_STATUS] == "failed"

    def test_approved_idempotent_call_runs_once(self):
        runs: list[str] = []
        registry = _failing_registry(runs, annotations=ToolAnnotations(idempotent=True))
        handlers = AgentHandlers(registry, requires_approval=_policy_gates_everything)
        handlers.execute_tool(_approved_context())
        assert runs == ["9"]

    def test_ungated_idempotent_call_is_retried(self):
        runs: list[str] = []
        registry = _failing_registry(runs, annotations=ToolAnnotations(idempotent=True))
        context = _approved_context()
        for key in (
            ContextKeys.DRIVER_APPROVAL,
            ContextKeys.APPROVAL_GRANTED,
            ContextKeys.APPROVAL_REQUIRED,
        ):
            context.pop(key)
        AgentHandlers(registry).execute_tool(context)
        assert runs == ["9"] * 4


# ---------------------------------------------------------------------------
# `gated` is an explicit keyword on every execute (no context variable)
# ---------------------------------------------------------------------------


def _execute_implementations() -> list[type[ToolRegistry]]:
    from fsm_llm.agents.reasoning_react import _ReasonToolRegistry

    return [
        ToolRegistry,
        CachingToolRegistry,
        RetryingToolRegistry,
        _ReasonToolRegistry,
    ]


class TestGatedKeyword:
    @pytest.mark.parametrize(
        "cls", _execute_implementations(), ids=lambda c: c.__name__
    )
    def test_keyword_only_default_false(self, cls):
        param = inspect.signature(cls.execute).parameters["gated"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is False

    def test_no_context_variable_side_channel(self):
        import fsm_llm.agents.tool_registries as registries

        assert not hasattr(registries, "gated_execution")
        assert not hasattr(registries, "in_gated_execution")

    def test_caching_registry_passes_gated_on(self):
        class CachingRetrying(CachingToolRegistry, RetryingToolRegistry):
            pass

        runs: list[str] = []

        def pay(amount: str) -> str:
            runs.append(amount)
            raise RuntimeError("gateway down")

        registry = CachingRetrying()
        registry.register_function(
            pay,
            name="pay",
            description="d",
            annotations=ToolAnnotations(idempotent=True),
        )
        registry.execute(_CALL, gated=True)
        assert runs == ["9"]
        registry.execute(_CALL)
        assert runs == ["9"] * 4  # max_retries=2 by default: 3 more runs

    def test_reason_registry_passes_gated_to_the_callers_registry(self):
        from fsm_llm.agents.reasoning_react import _ReasonToolRegistry

        runs: list[str] = []
        base = _failing_registry(runs, annotations=ToolAnnotations(idempotent=True))
        view = _ReasonToolRegistry(base)
        view.execute(_CALL, gated=True)
        assert runs == ["9"]
        view.execute(_CALL)
        assert runs == ["9"] * 5

    def test_executor_passes_gated_only_for_a_granted_call(self):
        seen: list[bool] = []

        class Spy(ToolRegistry):
            def execute(self, tool_call: ToolCall, *, gated: bool = False):
                seen.append(gated)
                return super().execute(tool_call, gated=gated)

        def pay(amount: str) -> str:
            return "paid"

        registry = Spy()
        registry.register_function(pay, name="pay", description="d")
        AgentHandlers(
            registry, requires_approval=_policy_gates_everything
        ).execute_tool(_approved_context())
        context = _approved_context()
        for key in (
            ContextKeys.DRIVER_APPROVAL,
            ContextKeys.APPROVAL_GRANTED,
            ContextKeys.APPROVAL_REQUIRED,
        ):
            context.pop(key)
        AgentHandlers(registry).execute_tool(context)
        assert seen == [True, False]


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

    def test_fast_tool_returns_its_value(self):
        def fast(q: str) -> str:
            return q.upper()

        registry = ToolRegistry()
        registry.register_function(
            fast, name="fast", description="d", timeout_seconds=5.0
        )
        result = registry.execute(ToolCall(tool_name="fast", parameters={"q": "a"}))
        assert result.success is True
        assert result.result == "A"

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

    def test_async_tool_is_timed_out(self, timing_factor):
        async def slow_async() -> str:
            await asyncio.sleep(2.0 * timing_factor)
            return "done"

        registry = ToolRegistry()
        registry.register_function(
            slow_async, name="slow_async", description="d", timeout_seconds=0.2
        )
        start = time.monotonic()
        result = registry.execute(ToolCall(tool_name="slow_async"))
        assert time.monotonic() - start < 1.0 * timing_factor
        assert result.success is False
        assert "timed out" in (result.error or "")

    def test_late_result_is_discarded_with_a_warning(self):
        release = threading.Event()
        ran: list[str] = []

        def late() -> str:
            release.wait(5.0)
            ran.append("side effect")
            return "late value"

        registry = ToolRegistry()
        registry.register_function(
            late, name="late", description="d", timeout_seconds=0.1
        )
        logger, captured, sink_id = _capture_warnings()
        try:
            result = registry.execute(ToolCall(tool_name="late"))
            worker = _tool_thread("late")
            release.set()
            worker.join(5.0)
            assert not worker.is_alive()
        finally:
            logger.remove(sink_id)
            logger.disable("fsm_llm")
        assert result.success is False
        # The tool kept running: its side effect happened after the timeout.
        assert ran == ["side effect"]
        late_lines = [m for m in captured if "after its 0.1 s timeout" in m]
        assert len(late_lines) == 1
        assert "'late'" in late_lines[0]
        assert "late value" not in "".join(captured)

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

    def test_untimed_tool_runs_in_the_calling_thread(self):
        threads: list[threading.Thread] = []

        def where() -> str:
            threads.append(threading.current_thread())
            return "ok"

        registry = ToolRegistry()
        registry.register_function(where, name="where", description="d")
        assert registry.execute(ToolCall(tool_name="where")).success
        assert threads == [threading.current_thread()]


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
    def test_description_shows_str_enum_as_string_and_int_enum_as_integer(self):
        text = _enum_registry().to_prompt_description()
        assert "color [REQUIRED] (string)" in text
        assert "size [optional] (integer)" in text
        assert "(object)" not in text

    def test_think_example_uses_the_referenced_type(self):
        text = build_think_extraction_instructions(_enum_registry())
        example = next(
            json.loads(line) for line in text.splitlines() if '"paint"' in line
        )
        assert example["tool_input"]["color"] == "<color>"
        assert example["tool_input"]["size"] == 0

    def test_prompt_mode_agent_is_shown_the_enum_types(self):
        """The text a ReAct agent's model actually receives."""
        llm = PromptGroundedLLM()
        agent = ReactAgent(
            _enum_registry(),
            config=AgentConfig(model="m", max_iterations=1),
            llm_interface=llm,
        )
        try:
            agent.run("paint the fence red")
        except AgentError:
            pass
        prompts = [request.system_prompt for request in llm.calls("extract_field")]
        assert prompts
        assert any("color [REQUIRED] (string)" in p for p in prompts)
        assert not any("color [REQUIRED] (object)" in p for p in prompts)

    def test_a_model_reference_is_still_an_object(self):
        root = {
            "properties": {"p": {"$ref": "#/$defs/M"}},
            "$defs": {"M": {"type": "object", "properties": {}}},
        }
        assert schema_types(root["properties"]["p"], root=root) == ["object"]

    @pytest.mark.parametrize(
        ("prop", "root"),
        [
            ({"$ref": "#/$defs/Missing"}, {"$defs": {}}),
            ({"$ref": "#/$defs/Color"}, None),
            ({"$ref": "https://example.com/schema.json"}, {"$defs": {}}),
        ],
        ids=["dangling", "no_root", "non_local"],
    )
    def test_an_unresolved_reference_reads_as_any_not_object(self, prop, root):
        assert schema_types(prop, root=root) == []

    def test_a_reference_cycle_terminates(self):
        root = {"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}}
        assert schema_types({"$ref": "#/$defs/A"}, root=root) == []

    def test_optional_enum_is_string_or_null(self):
        root = {
            "$defs": {"Color": {"enum": ["red"], "type": "string"}},
        }
        prop = {"anyOf": [{"$ref": "#/$defs/Color"}, {"type": "null"}]}
        assert schema_types(prop, root=root) == ["string", "null"]


class TestAgentsThatNeverPassGatedRunOldRegistries:
    """D-033 says REWOO, ParallelReact and native_fc call ``execute(call)``
    and so accept an override written against the old signature. On the
    parent ParallelReact refused it at ``run()`` start (it built an
    ``AgentHandlers`` only for the iteration limiter)."""

    def test_parallel_react_runs_the_old_registry_tool(self):
        ran: list[str] = []

        class _Recording(_OldRegistry):
            def execute(self, tool_call: ToolCall) -> ToolResult:  # type: ignore[override]
                ran.append(tool_call.tool_name)
                return super().execute(tool_call)

        llm = PromptGroundedLLM(
            facts={
                "tool_calls": (
                    [{"tool_name": "echo", "tool_input": {"q": "hi"}}],
                    "echo hi",
                ),
            }
        )
        agent = ParallelReactAgent(
            _with_tool(_Recording()),
            config=AgentConfig(model="m", max_iterations=2),
            llm_interface=llm,
        )
        agent.run("echo hi")
        assert llm.requests, "the run made no model call"
        assert "echo" in ran

    @pytest.mark.parametrize(
        "build",
        [
            lambda r: REWOOAgent(r, config=AgentConfig(model="m")),
            lambda r: NativeFunctionCallingReactAgent(r, config=AgentConfig(model="m")),
            lambda r: ParallelReactAgent(r, config=AgentConfig(model="m")),
        ],
        ids=["rewoo", "native_fc", "parallel_react"],
    )
    def test_construction_accepts_it(self, build):
        build(_with_tool(_OldRegistry()))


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

    def test_description_and_native_schema_share_one_source(self):
        registry = self._registry()
        native = registry.get_json_schemas()[0]["function"]["parameters"]
        assert native["properties"]["limit"]["anyOf"] == [
            {"type": "integer"},
            {"type": "null"},
        ]
        assert "(integer or null)" in registry.to_prompt_description()

    def test_think_example_uses_the_typed_schema(self):
        text = build_think_extraction_instructions(self._registry())
        example = next(
            json.loads(line) for line in text.splitlines() if '"search"' in line
        )
        assert example["tool_input"]["limit"] == 0

    def test_prompt_mode_agent_is_shown_integer_or_null(self):
        """The text a ReAct agent's model actually receives."""
        llm = PromptGroundedLLM()
        agent = ReactAgent(
            self._registry(),
            config=AgentConfig(model="m", max_iterations=1),
            llm_interface=llm,
        )
        try:
            agent.run("find shoes")
        except AgentError:
            pass
        prompts = [request.system_prompt for request in llm.calls("extract_field")]
        assert prompts
        assert any("limit [optional] (integer or null)" in p for p in prompts)
        assert not any("limit [optional] (string)" in p for p in prompts)

    def test_explicit_schema_tools_are_unchanged(self):
        text = golden._registry().to_prompt_description()
        assert "city [REQUIRED] (string): City" in text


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
    """Refused where ``gated=`` is passed (``AgentHandlers``, built at the
    start of every run of the agents it executes for), before any model
    call. On the parent each tool call raised a bare ``TypeError`` inside
    the handler, which the run turned into a failed tool."""

    @pytest.mark.parametrize(
        "build",
        [
            lambda r, llm: ReactAgent(
                r, config=AgentConfig(model="m"), llm_interface=llm
            ),
            lambda r, llm: ReflexionAgent(
                r, config=AgentConfig(model="m"), llm_interface=llm
            ),
            lambda r, llm: PlanExecuteAgent(
                r, config=AgentConfig(model="m"), llm_interface=llm
            ),
        ],
        ids=["react", "reflexion", "plan_execute"],
    )
    def test_old_signature_is_refused_before_any_model_call(self, build):
        llm = PromptGroundedLLM()
        agent = build(_with_tool(_OldRegistry()), llm)
        with pytest.raises(AgentError, match=r"_OldRegistry\.execute .*'gated'"):
            agent.run("echo hi")
        assert llm.requests == []

    def test_executor_construction_refuses_it(self):
        with pytest.raises(AgentError, match="gated"):
            AgentHandlers(_with_tool(_OldRegistry()))

    def test_reasoning_react_checks_the_callers_registry(self):
        pytest.importorskip("fsm_llm.reasoning")
        from fsm_llm.agents import ReasoningReactAgent

        with pytest.raises(AgentError, match="_OldRegistry"):
            ReasoningReactAgent(
                _with_tool(_OldRegistry()), config=AgentConfig(model="m")
            )

    @pytest.mark.parametrize(
        "build",
        [
            lambda r: REWOOAgent(r, config=AgentConfig(model="m")),
            lambda r: NativeFunctionCallingReactAgent(r, config=AgentConfig(model="m")),
        ],
        ids=["rewoo", "native_fc"],
    )
    def test_agents_that_never_pass_gated_accept_it(self, build):
        """They call ``execute(call)``: an older override still runs there."""
        build(_with_tool(_OldRegistry()))

    def test_kwargs_and_the_shipped_registries_are_accepted(self):
        for registry in (
            _KwargsRegistry(),
            ToolRegistry(),
            CachingToolRegistry(),
            RetryingToolRegistry(),
        ):
            AgentHandlers(_with_tool(registry))
