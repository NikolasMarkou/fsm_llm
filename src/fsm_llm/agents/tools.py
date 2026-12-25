"""Tool helpers of the agents package.

Reading a tool call out of a run's context, the flagged tools of a registry, the
``gated=`` contract of a registry and registering an agent as a tool. The registry,
the tool models and the decorator live in ``fsm_llm.tools``.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from fsm_llm.agents.constants import ContextKeys, ErrorMessages
from fsm_llm.core.definitions import AgentError
from fsm_llm.logging import logger
from fsm_llm.tools.models import ToolCall
from fsm_llm.tools.schema import defaulted_parameters, required_names

if TYPE_CHECKING:
    from fsm_llm.tools.registry import ToolRegistry


def has_tools(tools: ToolRegistry | None) -> bool:
    """True when a run has at least one tool. The one rule of "this run is toolless"."""
    return tools is not None and len(tools) > 0


def normalize_tool_input(raw: Any) -> dict[str, Any]:
    """Normalize tool input to a dict.

    A string that decodes to a JSON object is that dict; any other non-dict value is
    wrapped as ``{"input": value}``.
    """
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        # A JSON-object tool input can only arrive as a JSON-encoded string, so decode it here: never add ``object`` to core's ``any`` union or wrap the decoded text as ``{"input": raw}``.
        if raw.lstrip().startswith("{"):
            try:
                parsed = json.loads(raw)
            except (ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, dict):
                return parsed
        return {"input": raw}
    # A list tool_input is wrapped as the list itself: never let it fall to the ``str(raw)`` catch-all (the tool got a repr) and never widen core's union for it.
    if isinstance(raw, list):
        return {"input": raw}
    return {"input": str(raw)}


# One recovery, applied BEFORE anything judges the call, so policy, human, grant and tool bind to the SAME call: never judge the raw input or recover again after the ask.
def recover_tool_input(
    registry: Any,
    tool_name: Any,
    tool_input: dict[str, Any],
    task: Any,
) -> dict[str, Any]:
    """The tool input a call runs on: *tool_input*, or the task when it is empty.

    The task stands in only for a tool with exactly one required (or only) parameter of
    a string or array type. Never raises.
    """
    if registry is None or not task or not tool_name or tool_input:
        return tool_input
    try:
        if str(tool_name) not in registry:
            return tool_input
        definition = registry.get(str(tool_name))
        props = (definition.parameter_schema or {}).get("properties", {})
        if not isinstance(props, dict):
            props = {}
        required: Sequence[str] = required_names(definition)
        lone = defaulted_parameters(definition)
        if len(lone) == 1:  # a tool's only parameter takes the task even with a default
            required = tuple(lone)
        if len(required) != 1:
            return tool_input
        param_name = required[0]
        spec = props.get(param_name)
        # A bool/str property schema carries no type: recover as base did.
        ptype = spec.get("type") if isinstance(spec, dict) else None
        # Prose in a non-string param is a TypeError; the miss names the param.
        string_ok = ptype is None or ptype == "string"
        string_ok = string_ok or (isinstance(ptype, list) and "string" in ptype)
        # An array param gets [task]: never drop it.
        array_ok = ptype == "array"
        array_ok = array_ok or (isinstance(ptype, list) and "array" in ptype)
        if string_ok:
            return {param_name: task}
        if array_ok:
            return {param_name: [task]}
    except Exception:  # a registry that cannot answer recovers nothing
        return tool_input
    return tool_input


def _as_declared(value: Any, spec: Any) -> Any:
    """*value* in the one plain JSON type *spec* declares, when it says the same there."""
    kind = spec.get("type") if isinstance(spec, dict) else None
    if kind == "string" and isinstance(value, (int, float)):
        return json.dumps(value)
    if not isinstance(value, str) or kind not in ("integer", "number", "boolean"):
        return value
    try:
        found = json.loads(value.strip().lower() if kind == "boolean" else value)
    except (ValueError, RecursionError):
        return value
    fits = {"integer": (int,), "number": (int, float), "boolean": (bool,)}[kind]
    return found if type(found) in fits else value


# A tool applied by a state gets only what its schema declares, in the declared types: the engine refuses the call otherwise. Fit the input BEFORE the call state, never by loosening the engine's check.
def fitted_input(
    registry: Any, tool_name: str, raw: Any, task: Any = None
) -> dict[str, Any]:
    """The argument object a model meant by *raw*, as the tool *tool_name* declares it.

    A lone text goes to the tool's only parameter, *task* stands in for no input at all
    (``recover_tool_input``), a number written as text becomes one and an argument the
    tool does not declare is dropped. Never raises; an unknown tool keeps the input.
    """
    values = recover_tool_input(registry, tool_name, normalize_tool_input(raw), task)
    if registry is None or tool_name not in registry:
        return values
    schema = registry.get(tool_name).parameter_schema or {}
    declared = schema.get("properties")
    if not isinstance(declared, dict) or not declared:
        return values
    if set(values) == {"input"} and "input" not in declared:
        names = required_names(registry.get(tool_name)) or list(declared)
        if len(names) == 1:
            values = {names[0]: values["input"]}
    if extra := sorted(set(values) - set(declared)):
        logger.warning(f"Tool {tool_name!r} declares no parameter {extra}: dropped")
    return {k: _as_declared(v, declared[k]) for k, v in values.items() if k in declared}


def tool_call_from_context(
    context: Mapping[str, Any], registry: Any = None
) -> ToolCall:
    """The tool call a context holds: ``tool_name``, ``tool_input`` and ``reasoning``.

    With *registry* the input is recovered, so the call that is logged is the one the
    tool runs.
    """
    tool_name = str(context.get(ContextKeys.TOOL_NAME) or "")
    return ToolCall(
        tool_name=tool_name,
        parameters=recover_tool_input(
            registry,
            tool_name,
            normalize_tool_input(context.get(ContextKeys.TOOL_INPUT)),
            context.get(ContextKeys.TASK, ""),
        ),
        reasoning=context.get(ContextKeys.REASONING, ""),
    )


def flagged_tool_names(tools: Any) -> list[str]:
    """Names of the tools in *tools* registered with ``requires_approval=True``.

    In registration order; ``[]`` when *tools* is ``None``, has no ``list_tools`` or
    holds no flagged tool. Never raises.
    """
    list_tools = getattr(tools, "list_tools", None)
    if list_tools is None:
        return []
    return [t.name for t in list_tools() if getattr(t, "requires_approval", False)]


def refuse_flagged_tools(tools: Any, runner: str) -> None:
    """Raise ``AgentError`` when *tools* holds a flagged tool: *runner* cannot ask."""
    if flagged := flagged_tool_names(tools):
        raise AgentError(
            f"{runner} has no human-in-the-loop approval, but tools {flagged} have requires_approval=True"
        )


def refuse_execute_without_gated(tools: Any) -> None:
    """Raise ``AgentError`` when the ``execute`` of *tools* cannot take ``gated=``.

    An ``execute`` whose signature cannot be read is not refused.
    """
    # Refuse an `execute` without `gated` when the component is built, before any model call: never pass `gated` only when True, and never move this check into agent constructors.
    execute = getattr(tools, "execute", None)
    if execute is None:
        return
    try:
        params = inspect.signature(execute).parameters
    except (TypeError, ValueError):
        return
    gated = params.get("gated")
    keyword_kinds = (
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    if gated is not None and gated.kind in keyword_kinds:
        return
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return
    raise AgentError(
        ErrorMessages.EXECUTE_WITHOUT_GATED.format(registry=type(tools).__name__)
    )
