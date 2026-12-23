"""Tool registry: registration, lookup, prompt generation and execution."""

from __future__ import annotations

import contextvars
import functools
import inspect
import time
from collections.abc import Callable, Iterable
from typing import Any

from pydantic import BaseModel

from fsm_llm.core.codes import Status, ToolErrorCode
from fsm_llm.core.names import NameRegistry
from fsm_llm.core.results import as_run_result
from fsm_llm.core.tool_observer import ToolHandle, begin_tool, end_tool
from fsm_llm.logging import logger

from .arguments import _bind_by_name, _fallback_arguments, _unwrap_nested_tool_input
from .constants import ContextKeys, Defaults, ErrorMessages, ToolRunStatus
from .errors import ToolArgumentError, ToolExecutionError, ToolNotFoundError
from .hints import (
    _accepts_extra_keywords,
    _introspection_target,
    _is_dict_annotation,
    callable_name,
)
from .models import ToolAnnotations, ToolCall, ToolDefinition, ToolResult
from .schema import (
    _args_model_from_hints,
    infer_schema_from_hints,
    schema_types,
    tool_parameters_schema,
)
from .timeouts import ToolTimedOut, call_with_timeout


def _error_code(error: Exception) -> ToolErrorCode:
    """The code of a failed call, from the class of the error (never its text)."""
    if isinstance(error, ToolTimedOut):
        return ToolErrorCode.TIMEOUT
    if isinstance(error, ToolArgumentError):
        return ToolErrorCode.INVALID_ARGS
    return ToolErrorCode.EXECUTION_FAILED


def _logged_status(outcome: ToolResult) -> str:
    """The ``status`` of a ``tool/result`` event: ``ok``, ``failed`` or ``unknown``."""
    if outcome.success:
        return Status.OK.value
    return ToolRunStatus.UNKNOWN if outcome.timed_out else Status.FAILED.value


class ToolRegistry:
    """The tools a model may call: registration, lookup, prompt and schema
    views, and execution.

    ``requires_approval`` is stored, never enforced here: the caller gates.
    """

    def __init__(self) -> None:
        # One non-reentrant leaf lock (the NameRegistry's) guards every read, write and iteration; never switch to RLock or hold it across a tool call or callback.
        self._registry: NameRegistry[ToolDefinition] = NameRegistry("tools")

    def register(self, tool: ToolDefinition, *, replace: bool = False) -> ToolRegistry:
        """Register a tool definition. Returns self for chaining.

        A taken name raises ``NameCollisionError`` and leaves the first tool in
        place, so an ungated tool never silently replaces one that
        ``requires_approval``; ``replace=True`` replaces it (the tool keeps its
        position). Raises ``ValueError`` for a tool with no ``execute_fn`` or
        the reserved name ``none``.
        """
        if tool.execute_fn is None:
            raise ValueError(f"Tool '{tool.name}' must have an execute_fn")
        if tool.name == ContextKeys.NO_TOOL:
            raise ValueError(
                f"Tool name '{tool.name}' is reserved (ContextKeys.NO_TOOL)"
            )
        replaced = replace and tool.name in self._registry
        self._registry.register(tool.name, tool, override=replace)
        if replaced:
            logger.debug(f"Replaced tool: {tool.name}")
        else:
            logger.debug(f"Registered tool: {tool.name}")
        return self

    def register_function(
        self,
        fn: Callable[..., Any],
        name: str | None = None,
        description: str | None = None,
        parameter_schema: dict[str, Any] | None = None,
        requires_approval: bool = False,
        *,
        annotations: ToolAnnotations | None = None,
        timeout_seconds: float | None = None,
        replace: bool = False,
    ) -> ToolRegistry:
        """Register a function as a tool. Returns self for chaining.

        ``name`` defaults to the function's name and ``description`` to its
        docstring. With no ``parameter_schema`` the schema is inferred from the
        type hints and also gets an ``args_model``; an explicit one does not.
        ``annotations`` and ``timeout_seconds`` go to the ``ToolDefinition``;
        ``replace`` is that of ``register``.
        """
        tool_name = name or callable_name(fn)
        tool_desc = description or fn.__doc__ or f"Tool: {tool_name}"

        args_model: type[BaseModel] | None = None
        if parameter_schema is None:
            # Infer like ``@tool``: both go through the one rule in
            # ``infer_schema_from_hints``, so they cannot disagree.
            parameter_schema = infer_schema_from_hints(fn)
            if parameter_schema:
                args_model = _args_model_from_hints(fn, tool_name)

        tool = ToolDefinition(
            name=tool_name,
            description=tool_desc.strip(),
            parameter_schema=parameter_schema,
            requires_approval=requires_approval,
            annotations=annotations or ToolAnnotations(),
            timeout_seconds=timeout_seconds,
            execute_fn=fn,
            args_model=args_model,
        )
        return self.register(tool, replace=replace)

    def get(self, name: str) -> ToolDefinition:
        """The tool called *name*; ``ToolNotFoundError`` for an unknown one."""
        tool = self._registry.get(name)
        if tool is None:
            raise ToolNotFoundError(name)
        return tool

    def list_tools(self) -> list[ToolDefinition]:
        """A snapshot list of the registered tools, in registration order.

        Iterate this list, never the live registry: a concurrent ``register()``
        cannot disturb it, and the registry's lock is not held on return.
        """
        return [tool for _, tool in self._registry.items()]

    @property
    def tool_names(self) -> list[str]:
        """Get all registered tool names, in registration order."""
        return [name for name, _ in self._registry.items()]

    def __len__(self) -> int:
        return len(self._registry.items())

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def _empty_like(self) -> ToolRegistry:
        """A new registry of this class with no tools and this one's non-tool settings.

        The hook of ``subset``. The default is ``type(self)()``; a subclass whose
        constructor takes arguments or that carries state overrides it, else
        ``subset`` raises that constructor's ``TypeError``.
        """
        return type(self)()

    def _resolve_names(self, names: Iterable[str]) -> list[str]:
        """The names of ``subset``, de-duplicated in the order given and all known.

        ``TypeError`` for one string (it would be read as its letters), ``ToolNotFoundError``
        naming the first unknown name. Reads one snapshot of the registry.
        """
        if isinstance(names, str):
            raise TypeError(
                "names must be an iterable of tool names, not one string: pass [name]"
            )
        wanted = list(dict.fromkeys(names))
        known = {tool.name for tool in self.list_tools()}
        for name in wanted:
            if name not in known:
                raise ToolNotFoundError(name)
        return wanted

    def subset(self, names: Iterable[str]) -> ToolRegistry:
        """A NEW registry holding only the tools called *names*.

        A snapshot of the same class as ``self`` (built through
        ``_empty_like()``); ``self`` is not changed. The tools are the very same
        ``ToolDefinition`` objects, so ``requires_approval``, annotations and
        the timeout carry over. The order is the registration order of ``self``,
        never that of *names*. An unknown name raises ``ToolNotFoundError`` and
        nothing is built; a single string raises ``TypeError``.
        """
        wanted = set(self._resolve_names(names))
        tools = self.list_tools()
        narrowed = self._empty_like()
        for tool in tools:
            if tool.name in wanted:
                narrowed.register(tool)
        return narrowed

    @staticmethod
    def _validate_tool_params(
        tool: ToolDefinition,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        """Warn about missing required and unknown parameters; never raises.

        Returns the schema ``properties`` dict (may be empty).
        """
        schema = tool.parameter_schema or {}
        required_keys = schema.get("required", [])
        if required_keys and isinstance(parameters, dict):
            missing = [k for k in required_keys if k not in parameters]
            if missing:
                logger.warning(
                    f"Tool '{tool.name}' missing required parameters: "
                    f"{missing}. Call may fail."
                )

        schema_props: dict[str, Any] = schema.get("properties", {})
        if schema_props and isinstance(parameters, dict):
            unknown = [k for k in parameters if k not in schema_props]
            if unknown and tool.execute_fn is not None:
                try:
                    takes_extras = _accepts_extra_keywords(
                        inspect.signature(tool.execute_fn)
                    )
                except (TypeError, ValueError):
                    takes_extras = False
                if takes_extras:
                    unknown = []  # they reach the function's ``**kw``
            if unknown:
                logger.warning(
                    f"Tool '{tool.name}' received unknown parameters: "
                    f"{unknown}. They will be ignored."
                )
        return schema_props

    @staticmethod
    def _invoke_tool_fn(
        fn: Callable[..., Any],
        parameters: dict[str, Any],
        schema_props: dict[str, Any],
    ) -> Any:
        """Call a tool function once, by the calling convention its signature asks.

        A dict-style function gets the parameter dict; any other gets the
        parameters bound by name, with the fallback remap when the model sent
        misnamed keys (``ToolArgumentError`` when nothing binds). An async
        function (an MCP tool) is run to completion synchronously.
        """
        # `original_fn` is assigned unconditionally so `inspect.signature` sees the real function; the coroutine is created in the worker so it belongs to that thread's loop.
        original_fn = fn
        # A partial of a coroutine function, or an instance with an async
        # __call__, is async too.
        is_async = inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
            _introspection_target(fn)
        )
        if is_async:
            import asyncio

            def fn(*args: Any, **kwargs: Any) -> Any:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                if loop is not None:
                    import concurrent.futures

                    # The caller's context variables go with the call, as on the
                    # timeout path (call_with_timeout): copy before the pool.
                    ctx = contextvars.copy_context()
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        # Create the coroutine inside the worker thread so it
                        # belongs to the new event loop, not the calling thread.
                        return pool.submit(
                            ctx.run,
                            lambda: asyncio.run(original_fn(*args, **kwargs)),
                        ).result()
                return asyncio.run(original_fn(*args, **kwargs))

        sig = inspect.signature(original_fn)
        param_count = len(sig.parameters)
        if param_count == 0:
            return fn()
        first_param = next(iter(sig.parameters.values()))  # param_count >= 1 here
        # A lone `**kwargs` is not the dict-style parameter: never pass it the dict positionally (every zero-argument tool failed that way).
        # The dict goes in by position, so a keyword-only `payload: dict` is called by keyword; never widen the bare-dict rule beyond the single-parameter case.
        by_position = first_param.kind not in (
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.VAR_KEYWORD,
        )
        if param_count == 1 and not schema_props and by_position:
            # Dict-style tool: single param with no schema -> pass dict
            return fn(parameters)
        ann = first_param.annotation
        # A `dict[...]` generic or a string annotation is dict-style only when the schema does not name the parameter; a schema-named dict parameter is called by keyword.
        if (
            param_count == 1
            and by_position
            and (
                ann is dict
                or (_is_dict_annotation(ann) and first_param.name not in schema_props)
            )
        ):
            return fn(parameters)
        sent = _unwrap_nested_tool_input(parameters, schema_props)
        params = sent
        if schema_props and not _accepts_extra_keywords(sig):
            params = {k: v for k, v in sent.items() if k in schema_props}
        # Bind before calling, so the tool runs exactly once; never go back to `try: fn(**params) except TypeError: retry` (it re-ran a tool after a side effect).
        try:
            bound = _bind_by_name(sig, params)
        except TypeError as bind_error:
            try:
                bound = _bind_by_name(
                    sig, _fallback_arguments(sig, sent, schema_props, bind_error)
                )
            except TypeError as unbound:
                # the tool never ran: the one cause that is `invalid_args`
                raise ToolArgumentError(
                    str(unbound), tool_name=callable_name(original_fn)
                ) from unbound
        return fn(*bound.args, **bound.kwargs)

    def execute(self, tool_call: ToolCall, *, gated: bool = False) -> ToolResult:
        """Execute a tool call and return the result. Never raises.

        A failure is a ``ToolResult`` with ``success=False`` and an
        ``error_code`` (unknown tool, arguments that do not bind, a body that
        raised, a timeout). ``gated=True`` marks a call an approver granted: it
        runs like any call here, and a subclass that re-runs calls must never
        re-run a gated one. A tool with ``timeout_seconds`` runs in a worker
        thread: past the limit the result has ``timed_out=True`` (outcome
        unknown). The thread cannot be stopped, so its side effects may still
        happen; its late result is dropped with a WARNING.
        """
        # One locked lookup, never `in` then `[]`: a concurrent replace could
        # land between the check and the read.
        tool = self._registry.get(tool_call.tool_name)
        if tool is None:
            # nothing ran, so nothing is logged; the code says why
            return ToolResult(
                tool_name=tool_call.tool_name,
                success=False,
                error=ErrorMessages.TOOL_NOT_FOUND.format(name=tool_call.tool_name),
                error_code=ToolErrorCode.UNKNOWN_TOOL,
            )

        start_time = time.monotonic()
        handle: ToolHandle | None = None
        error: Exception | None = None

        try:
            fn = tool.execute_fn
            if fn is None:
                raise ToolExecutionError(
                    "Tool has no execute function", tool_name=tool.name
                )

            schema_props = self._validate_tool_params(tool, tool_call.parameters)
            # `tool/call` is written here, after validation and before the body; a failed write means the body never runs. Never move the hook after the body.
            try:
                handle = begin_tool(
                    tool.name,
                    tool_call.parameters,
                    side_effecting=tool.annotations.read_only is not True,
                    gated=gated,
                )
            except (
                Exception
            ) as log_error:  # the model sees a fixed text, never the log's
                logger.warning(
                    f"tool call of {tool.name!r} not logged "
                    f"({type(log_error).__name__}); the tool was not run"
                )
                raise ToolExecutionError(
                    ErrorMessages.TOOL_NOT_LOGGED.format(name=tool.name),
                    tool_name=tool.name,
                ) from log_error
            if tool.timeout_seconds is None:
                result = self._invoke_tool_fn(fn, tool_call.parameters, schema_props)
            else:
                result = call_with_timeout(
                    functools.partial(
                        self._invoke_tool_fn, fn, tool_call.parameters, schema_props
                    ),
                    tool.name,
                    tool.timeout_seconds,
                )
            elapsed_ms = (time.monotonic() - start_time) * 1000

            outcome = ToolResult(
                tool_name=tool_call.tool_name,
                success=True,
                result=result,
                execution_time_ms=elapsed_ms,
            )

        except Exception as e:
            error = e
            elapsed_ms = (time.monotonic() - start_time) * 1000
            logger.error(
                ErrorMessages.TOOL_EXECUTION_FAILED.format(
                    name=tool_call.tool_name, error=str(e)
                )
            )
            outcome = ToolResult(
                tool_name=tool_call.tool_name,
                success=False,
                error=str(e),
                execution_time_ms=elapsed_ms,
                timed_out=isinstance(e, ToolTimedOut),
                error_code=_error_code(e),
            )
        self._log_outcome(handle, outcome, error)
        return outcome

    @staticmethod
    def _log_outcome(
        handle: ToolHandle | None, outcome: ToolResult, error: Exception | None
    ) -> None:
        """Write the ``tool/result`` of a call that has a ``tool/call``; never raises."""
        if handle is None:
            return
        try:
            end_tool(
                handle,
                status=_logged_status(outcome),
                error_type=None if error is None else type(error).__name__,
                error_code=None
                if outcome.error_code is None
                else outcome.error_code.value,
                truncated=outcome.truncated,
                elapsed_ms=round(outcome.execution_time_ms, 3),
            )
        except Exception as e:  # `truncated` reads a result's text: never let it escape
            logger.warning(f"tool result not logged ({type(e).__name__})")

    def to_prompt_description(self) -> str:
        """Generate a prompt-friendly description of all available tools."""
        tools = self.list_tools()
        if not tools:
            return "No tools available."

        lines = ["Available tools:"]
        for tool in tools:
            lines.append(f"- {tool.name}: {tool.description}")
            schema = tool_parameters_schema(tool)
            params = schema.get("properties", {})
            if params:
                required_keys = set(schema.get("required", []))
                param_parts = []
                for pname, pschema in params.items():
                    ptype = " or ".join(schema_types(pschema, root=schema)) or "any"
                    pdesc = pschema.get("description", "")
                    marker = "[REQUIRED]" if pname in required_keys else "[optional]"
                    param_parts.append(f"{pname} {marker} ({ptype}): {pdesc}")
                lines.append(f"  Parameters: {', '.join(param_parts)}")

        return "\n".join(lines)

    def register_agent(
        self,
        agent: Any,
        name: str,
        description: str,
        *,
        replace: bool = False,
    ) -> ToolRegistry:
        """Register an agent as a tool, enabling supervisor/orchestrator patterns.

        The agent must have a ``run(task: str)`` method returning a core
        ``RunResult`` or a result with ``run_result()``, else ``ValueError``.
        The tool takes one string parameter ``task`` and returns the ``answer``
        (``""`` when there is none). A result that is not ``ok``, or of another
        type, fails the tool call. Returns self for chaining.
        """
        if not hasattr(agent, "run") or not callable(agent.run):
            raise ValueError(f"Agent must have a callable run() method: {agent}")

        def _agent_tool(task: str) -> str:
            returned = agent.run(task)
            # a runner's own result type (`MetaBuilderResult`) is read through its `run_result()`
            result = as_run_result(returned)
            if result is None:
                raise ToolExecutionError(
                    f"Agent '{name}' returned {type(returned).__name__}, not a RunResult",
                    tool_name=name,
                )
            answer = result.answer or ""
            if not result.success:
                raise ToolExecutionError(
                    f"Agent '{name}' did not succeed: {answer}", tool_name=name
                )
            return answer

        return self.register_function(
            _agent_tool,
            name=name,
            description=description,
            parameter_schema={
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "The task or query to send to the agent",
                    }
                },
                "required": ["task"],
            },
            replace=replace,
        )

    def get_json_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function-calling tool schemas.

        Each entry is ``{"type": "function", "function": {"name",
        "description", "parameters"}}``, where ``parameters`` is an object
        schema from ``tool_parameters_schema``. A tool with no schema gets an
        empty-properties object.
        """
        schemas: list[dict[str, Any]] = []
        for tool in self.list_tools():
            schema = tool_parameters_schema(tool)
            parameters: dict[str, Any] = {
                "type": "object",
                "properties": schema.get("properties", {}),
            }
            required = schema.get("required")
            if required:
                parameters["required"] = required
            if "$defs" in schema:
                parameters["$defs"] = schema["$defs"]
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": parameters,
                    },
                }
            )
        return schemas

    def to_classification_schema(self) -> dict[str, Any]:
        """A classification-schema dict for tool selection: one intent per tool
        plus the fallback intent ``none`` (no tool is needed)."""
        intents = [
            {"name": tool.name, "description": tool.description}
            for tool in self.list_tools()
        ]
        if not any(t["name"] == ContextKeys.NO_TOOL for t in intents):
            intents.append(
                {
                    "name": ContextKeys.NO_TOOL,
                    "description": "No tool is needed; answer directly or terminate",
                }
            )

        return {
            "intents": intents,
            "fallback_intent": ContextKeys.NO_TOOL,
            "confidence_threshold": Defaults.TOOL_CONFIDENCE_THRESHOLD,
        }

    def register_python_tool(self, tool: Any, *, replace: bool = False) -> ToolRegistry:
        """Register ``tool.to_tool_definition()`` (a ``PythonToolDefinition``).

        ``replace`` is that of ``register``. Returns self for chaining.
        """
        return self.register(tool.to_tool_definition(), replace=replace)


def registry_from(tools: Iterable[Any]) -> ToolRegistry:
    """A new ``ToolRegistry`` holding *tools*, however each one is given.

    Each item is a ``ToolDefinition``, a ``@tool`` function (its
    ``_tool_definition``) or a plain function (``register_function``). Raises
    what ``register`` and ``register_function`` raise (a duplicate name is a
    ``NameCollisionError``).
    """
    registry = ToolRegistry()
    for item in tools:
        if isinstance(item, ToolDefinition):
            registry.register(item)
        elif hasattr(item, "_tool_definition"):
            registry.register(item._tool_definition)
        else:
            registry.register_function(item)
    return registry
