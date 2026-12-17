"""
Tool helpers that belong to the agents package: reading a tool call out of a run's
context, the flagged tools of a registry, the ``gated=`` contract of a registry and
registering an agent as a tool.

The registry, the tool models and the decorator live in ``fsm_llm.tools``.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from fsm_llm.agents.constants import ContextKeys, ErrorMessages
from fsm_llm.core.definitions import AgentError
from fsm_llm.tools.models import ToolCall
from fsm_llm.tools.schema import defaulted_parameters, required_names

if TYPE_CHECKING:
    from fsm_llm.tools.registry import ToolRegistry


def has_tools(tools: ToolRegistry | None) -> bool:
    """True when a run has at least one tool (``None`` and an empty registry have none).

    The one rule of "this run is toolless": the ``without_tools`` variant of ``pattern_fsm`` and the
    graph's private runners all decide by it.
    """
    return tools is not None and len(tools) > 0


def normalize_tool_input(raw: Any) -> dict[str, Any]:
    """Normalize tool input to a dict.

    Handles string, dict, None, and other types by wrapping non-dict values
    in ``{"input": value}``. A string whose stripped text starts with ``{`` and
    decodes to a JSON object is returned as that dict. A list is wrapped as the
    list itself; other scalars are wrapped as their ``str()``.
    """
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        # DECISION plan-2026-09-19T175721-21cd7f8e/D-017: the core ``any`` union
        # (string/number/boolean/array/null, no ``object``, D-001) is what the
        # auto-minted ``tool_input`` field is held to on Ollama, so a JSON-object
        # tool input can only arrive as a JSON-encoded string. Decode it here, at
        # the single consumer seam. Do NOT add ``object`` back to the ``any``
        # union in core (reopens LV-01 for every auto-minted key) and do NOT wrap
        # the decoded text as ``{"input": raw}`` (kwargs tools then fail with
        # ``unexpected keyword argument 'input'``). Non-object JSON and invalid
        # JSON keep the ``{"input": raw}`` fallback. See decisions.md D-017.
        # (A JSON-array *string* stays a string here; a real list value, which
        # the ``array`` member of the union yields, is kept below: D-011 of
        # plan-2026-09-24T091842-c1d5bfbc.)
        if raw.lstrip().startswith("{"):
            try:
                parsed = json.loads(raw)
            except (ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, dict):
                return parsed
        return {"input": raw}
    # DECISION plan-2026-09-24T091842-c1d5bfbc/D-011: the core ``any`` union
    # includes ``array``, so a model can emit a list tool_input. Wrap the list
    # itself. Do NOT let it fall to the ``str(raw)`` catch-all (a list-typed
    # tool parameter then got the repr "['a', 'b']") and do NOT widen the
    # union in core to reach this (D-017 above still holds).
    if isinstance(raw, list):
        return {"input": raw}
    return {"input": str(raw)}


# DECISION plan-2026-12-01T144430-bae35b90/D-005
# One recovery, applied BEFORE anything judges the call, so the policy, the human, the grant and the
# tool all bind to the SAME call. A graph has it as the input expressions of its `call` state
# (`pattern_tools.tool_options`), which the engine resolves before the ask; the step executor of
# Plan-and-Execute takes it from `tool_call_from_context`. Do NOT judge, ask or grant on the raw
# pre-recovery input (a policy that reads `parameters` then saw `{}` and the tool ran on the task),
# and do NOT recover again after the ask (a later fill is a different call). See decisions.md D-005.
def recover_tool_input(
    registry: Any,
    tool_name: Any,
    tool_input: dict[str, Any],
    task: Any,
) -> dict[str, Any]:
    """The tool input a call runs on: *tool_input*, or the task when it is empty.

    Interface contract (caller: :func:`tool_call_from_context`; ``pattern_tools`` writes the
    same rule into the input expressions of a graph's ``call`` states):

    Args:
        registry: the run's ``ToolRegistry`` (or ``None``: nothing is recovered).
        tool_name: the selected tool name.
        tool_input: the input already normalized by :func:`normalize_tool_input`.
        task: the run's task text.

    Returns:
        *tool_input* itself (the same object) unless it is empty, the tool is known to
        *registry*, the task is non-empty and the tool has exactly one required parameter
        (``fsm_llm.tools.schema.required_names``; a lone parameter counts even when its
        function gives it a default) whose type is a string
        (or untyped): then ``{param: task}``; an array parameter gets ``{param: [task]}``;
        any other type is not recovered. Never raises: a registry that cannot answer returns
        *tool_input* unchanged.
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
        # DECISION plan-2026-09-24T091842-c1d5bfbc/D-030: an array param
        # gets [task]; do NOT drop it (list tools ran here pre-D-011).
        array_ok = ptype == "array"
        array_ok = array_ok or (isinstance(ptype, list) and "array" in ptype)
        if string_ok:
            return {param_name: task}
        if array_ok:
            return {param_name: [task]}
    except Exception:  # a registry that cannot answer recovers nothing
        return tool_input
    return tool_input


def tool_call_from_context(
    context: Mapping[str, Any], registry: Any = None
) -> ToolCall:
    """The tool call a context holds: ``tool_name``, ``tool_input`` (normalized by
    :func:`normalize_tool_input`, then recovered by :func:`recover_tool_input` when
    *registry* is given) and ``reasoning``.

    Read by the step executor of Plan-and-Execute, so the call it logs and records is
    the one the tool runs. Pass the run's registry; ``None`` keeps the raw
    input. A missing name is ``""``. Never raises for a missing key.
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

    Interface contract (callers: ``Agent._hitl_active``, the construction
    warning, ``Agent._refuse_flagged_tools``, the plan executor of ``rewoo`` and the
    turns of ``native_fc``, which run tools with no approval path):

    Args:
        tools: a ``ToolRegistry``, or ``None``/any object without
            ``list_tools`` (an agent with no registry).

    Returns:
        The flagged names in registration order (a snapshot; ``[]`` when there
        is no registry or nothing is flagged). Never raises.
    """
    list_tools = getattr(tools, "list_tools", None)
    if list_tools is None:
        return []
    return [t.name for t in list_tools() if getattr(t, "requires_approval", False)]


def refuse_flagged_tools(tools: Any, runner: str) -> None:
    """Raise ``AgentError`` when *tools* holds a flagged tool: *runner* has no approval path."""
    if flagged := flagged_tool_names(tools):
        raise AgentError(
            f"{runner} has no human-in-the-loop approval, but tools {flagged} have requires_approval=True"
        )


def refuse_execute_without_gated(tools: Any) -> None:
    """Raise ``AgentError`` when *tools*' ``execute`` cannot take ``gated=``.

    Interface contract (callers: what passes ``gated=``: ``pattern_graph.graph_fsm``
    for a graph whose tools the engine runs, before any model call, and
    ``tool_registries.OverlayToolRegistry.__init__`` for the caller's
    registry it delegates to: ReasoningReact and ParallelReact). Runs that call ``execute(call)``
    without ``gated`` (the private primitives) never check: an older
    override still works there.

    Args:
        tools: a ``ToolRegistry`` (or any object with ``execute``), or
            ``None``/an object without ``execute`` (no check).

    Raises:
        AgentError: ``execute`` has neither a ``gated`` parameter that can be
            passed by keyword nor ``**kwargs`` (``EXECUTE_WITHOUT_GATED``,
            naming the registry class). An ``execute`` whose signature
            cannot be read is not refused.
    """
    # DECISION plan-2026-10-01T093600-944e2692/D-033: refuse where `gated`
    # is passed, when that component is built (before any model call). An
    # override written against the old `execute(self, tool_call)` failed only
    # at the first tool call, deep in a handler, with a bare TypeError that
    # the run turned into a failed tool. Do NOT pass `gated` only when True to
    # dodge the break: it would hide it until the first approved call. Do NOT
    # move this into agent constructors or check agents that never pass
    # `gated` (REWOO, native_fc): an agent built outside any
    # dispatch error handling, or a registry spy on `execute` with the old
    # signature, would break (STOP IF 2 of plan 944e2692).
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


def register_agent(
    registry: ToolRegistry,
    agent: Any,
    name: str,
    description: str,
    *,
    replace: bool = False,
) -> ToolRegistry:
    """Convenience function to register an agent as a tool.

    Equivalent to ``registry.register_agent(agent, name, description, replace=replace)``.
    """
    return registry.register_agent(agent, name, description, replace=replace)
