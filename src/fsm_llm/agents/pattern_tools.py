"""The ``tools`` option of a graph pattern: one entry per tool of a run.

A graph pattern that runs tools has ONE ``call`` state whose ``choose`` list, key
names and argument object are read from the option ``tools``. This module is the one
reading of a ``ToolRegistry`` as that option. Its error messages name the tool, never
a value.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from fsm_llm.constants import MAX_EXPAND_ITEMS, is_forbidden_context_entry
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.core.definitions.kinds import checked_public_names
from fsm_llm.core.definitions.limits import ARRIVAL_MAX_KEYS
from fsm_llm.logging import logger
from fsm_llm.tools import ToolCall, ToolDefinition, ToolRegistry, ToolResult
from fsm_llm.tools.schema import defaulted_parameters, required_names

__all__ = [
    "UNSHOWABLE_RESULT",
    "ShownResults",
    "records_results",
    "tool_options",
    "tool_targets",
]

#: What is recorded for a successful call whose value cannot be written as text.
UNSHOWABLE_RESULT = "The tool ran, but its result could not be shown as text."

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
# A tool is a `call` target, and a target id starts with a letter or a digit (`core.definitions` target pattern)
_TOOL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_SCALARS = (str, int, float, bool)
# The Python types a function default may have to be passed for a parameter of a schema type.
_DEFAULT_TYPES: Mapping[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
}


def _types(spec: Any) -> list[str]:
    declared = spec.get("type") if isinstance(spec, Mapping) else None
    if isinstance(declared, str):
        return [declared]
    if isinstance(declared, list):
        return [t for t in declared if isinstance(t, str)]
    return []


def _usable_default(name: str, spec: Any) -> bool:
    """True for a default the template may write into the definition text.

    A plain JSON scalar and, for a secret-looking parameter name, only an empty one.
    """
    if not isinstance(spec, Mapping) or "default" not in spec:
        return False
    value = spec["default"]
    if not isinstance(value, _SCALARS):
        return False
    if value and is_forbidden_context_entry(name, ""):
        return False
    return not (isinstance(value, str) and "{{" in value)


def _with_default(spec: Any, types: list[str], default: Any) -> Any:
    """*spec* with the function's *default*, when it has the one declared type."""
    fitting = _DEFAULT_TYPES.get(types[0], ()) if len(types) == 1 else ()
    if type(default) not in fitting or "default" in spec:
        return spec
    return {**spec, "default": default}


def _parameters(tool: str, definition: ToolDefinition) -> list[dict[str, Any]]:
    schema = definition.parameter_schema
    properties = schema.get("properties") if isinstance(schema, Mapping) else None
    if not isinstance(properties, Mapping):
        properties = {}
    required = set(required_names(definition))
    defaults = defaulted_parameters(definition)
    # the parameters the task text may stand in for, when there is exactly one
    only = [n for n in properties if n in required] or list(defaults)
    out: list[dict[str, Any]] = []
    for name, spec in properties.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise AgentError(
                f"tool {tool!r} has a parameter name that is not [A-Za-z_][A-Za-z0-9_]* "
                "(it becomes a path in the graph): rename the parameter"
            )
        types = _types(spec)
        if name in defaults:
            spec = _with_default(spec, types, defaults[name])
        kind = types[0] if len(types) == 1 else ""
        entry: dict[str, Any] = {
            "name": name,
            "required": name in required,
            "type": kind,
        }
        recoverable = only == [name]
        if recoverable and (not types or "string" in types):
            entry["source"] = "task"
        elif recoverable and "array" in types:
            entry["source"] = "task_list"
        elif name in required:
            entry["source"] = "input"
        elif _usable_default(name, spec):
            entry["source"] = "default"
            entry["default"] = spec["default"]
        else:
            entry["source"] = "skip"
        if entry["source"] != "skip":
            try:
                checked_public_names([name], argument="a parameter", secret_ok=True)
            except ValueError:
                raise AgentError(
                    f"tool {tool!r} has a parameter {name!r} that a graph cannot pass "
                    "(a call parameter is a public name: not internal-prefixed or "
                    "reserved): rename the parameter"
                ) from None
        out.append(entry)
    return out


# One call state serves every tool, so this expression builds the selected tool's arguments OVER `tool_input`: no context key of its own and no call state per tool.
def _arguments(parameters: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The JsonLogic that builds the argument object of one tool, ``None`` for no input.

    It gives the text ``"missing"`` when a passed parameter has no value, which ends the
    call ``inputs_missing``.
    """
    pairs: list[Any] = []
    absent: list[dict[str, Any]] = []
    for source in ("input", "task", "task_list", "default"):
        for parameter in (p for p in parameters if p["source"] == source):
            read: dict[str, Any] = {"var": f"tool_input.{parameter['name']}"}
            value = read
            if source == "default":
                value = {"if": [{"!=": [read, None]}, read, parameter["default"]]}
            elif source != "input":
                fallback: dict[str, Any] = {"var": "task"}
                if source == "task_list":
                    fallback = {"merge": [fallback]}
                value = {"if": [{"!!": [{"var": "tool_input"}]}, read, fallback]}
            if source != "default":
                absent.append({"==": [value, None]})
            pairs += [parameter["name"], value]
    if not pairs:
        return None
    built = {"obj": pairs}
    return {"if": [{"or": absent}, "missing", built]} if absent else built


def _definitions(registry: ToolRegistry) -> list[ToolDefinition]:
    definitions = registry.list_tools()
    if len(definitions) > MAX_EXPAND_ITEMS:
        raise AgentError(
            f"a graph pattern takes at most {MAX_EXPAND_ITEMS} tools "
            f"({len(definitions)} given)"
        )
    return definitions


def _target_name(name: Any) -> str:
    if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
        raise AgentError(
            f"tool {str(name)[:60]!r} is not [A-Za-z0-9][A-Za-z0-9_-]* (its name is a "
            "call target of the graph): rename the tool"
        )
    return name


def tool_targets(registry: ToolRegistry | None) -> list[str]:
    """The ``tool_targets`` option of *registry*: the tool names, in registry order."""
    if registry is None or len(registry) == 0:
        raise AgentError("a graph pattern needs at least one tool")
    return [_target_name(d.name) for d in _definitions(registry)]


def tool_options(
    registry: ToolRegistry | None, *, allow_empty: bool = False
) -> list[dict[str, Any]]:
    """The ``tools`` option of *registry*, one entry per tool in registry order.

    An entry is ``{"name", "keys", "parameters", "args"}``. A parameter's ``source`` is
    ``"input"`` (the model's ``tool_input.<name>``), ``"task"`` or ``"task_list"`` (the
    same, or the task text when the model gave no input at all), ``"default"`` (an
    optional parameter with a plain JSON scalar default) or ``"skip"`` (never passed, so
    the tool's own default applies).

    Raises ``AgentError`` for no or an empty registry (``[]`` with *allow_empty*), too
    many tools, and a tool or parameter name the template cannot hold. A secret-looking
    parameter name is passed, but its non-empty default is never taken.
    """
    if registry is None or len(registry) == 0:
        if allow_empty:
            return []
        raise AgentError("a graph pattern needs at least one tool")
    out: list[dict[str, Any]] = []
    for definition in _definitions(registry):
        name = _target_name(definition.name)
        parameters = _parameters(name, definition)
        # A graph records these NAMES only, so the recorded texts must SAY the call used the model's earlier tool_input: never shorten them to the bare key list or add the values back.
        keys = [p["name"] for p in parameters if p["source"] != "skip"]
        if len(keys) > ARRIVAL_MAX_KEYS:
            raise AgentError(
                f"tool {name!r} needs {len(keys)} parameters, a call passes at most "
                f"{ARRIVAL_MAX_KEYS}"
            )
        out.append(
            {
                "name": name,
                "keys": keys,
                "parameters": parameters,
                "args": _arguments(parameters),
            }
        )
    return out


def records_results(envelope: ExecutableEnvelope) -> bool:
    """True for a file whose tool calls come from the ``tools`` option.

    The value of a call is then only recorded as text (an observation, a trace entry).
    """
    return "tools" in envelope.body.options_schema.properties


# The graph gets this view, never the caller's registry or the raw values (they overflow the record and the prompt): never wrap the tool functions or turn a failed result into a success.
class ShownResults:
    """A view of a registry as a tool source that records a value as its ``summary``.

    Every lookup reads the registry live. ``execute`` runs the call on the registry
    itself and, for a successful call only, replaces the value with its summary. A value
    with no text reads ``UNSHOWABLE_RESULT``: the call stays successful and is not run
    again.
    """

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    def get(self, name: str) -> ToolDefinition:
        return self._registry.get(name)

    def list_tools(self) -> list[ToolDefinition]:
        return self._registry.list_tools()

    def subset(self, names: Iterable[str]) -> ShownResults:
        return ShownResults(self._registry.subset(names))

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def execute(self, tool_call: ToolCall, *, gated: bool = False) -> ToolResult:
        outcome = self._registry.execute(tool_call, gated=gated)
        value = outcome.result
        # a machine-size int already reads as its summary: leave it as data
        if not outcome.success or (type(value) is int and value.bit_length() < 64):
            return outcome
        try:
            text = outcome.summary
        except Exception as error:  # the tool ran: never fail or repeat the call
            logger.warning(
                f"result of tool {tool_call.tool_name!r} has no text "
                f"({type(error).__name__})"
            )
            text = UNSHOWABLE_RESULT
        return outcome.model_copy(update={"result": text})
