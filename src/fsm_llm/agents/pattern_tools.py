"""The ``tools`` option of a graph pattern: one entry per tool of a run.

A graph pattern that runs tools is a TEMPLATE with ONE ``call`` state whose ``choose`` list, key
names and argument object are read from the option ``tools`` (``$each``). This module is the one
reading of a ``ToolRegistry`` as that option, so the agent, the tests and the document all see the
same shape.

Interface contract:

- ``tool_options(registry) -> list[dict]``: the value of the ``tools`` option, in registry order.
  Each entry is ``{"name": str, "keys": [str, ...], "parameters": [<parameter>, ...], "args":
  <JsonLogic or None>}``. ``keys`` are the parameter names the ``call`` state passes (every
  ``source`` but ``"skip"``, in schema order; empty for a tool called with no input). ``args``
  builds the argument object from the context when the call state is entered (``None`` for no
  input): the passed parameters by ``source``, or the text ``"missing"`` when one of them has no
  value, which ends the call ``inputs_missing``.
  Each parameter is ``{"name", "required", "type", "source"}`` plus ``"default"`` when ``source`` is
  ``"default"``. ``type`` is the JSON Schema type (``""`` when the schema has none or several).
  ``required`` is ``fsm_llm.tools.schema.required_names``: a name listed in ``required``; with no
  ``required`` key none for a schema inferred from a function (every parameter has a default) and
  every property for one written by hand (``describe_tool`` reads that case as all optional; a graph
  must pass the parameter). A parameter with a function default of its schema type takes that
  default as its schema default. ``source``: ``"input"`` the model's ``tool_input.<name>``; ``"task"`` or
  ``"task_list"`` the same, or the task text or a one-element list of it when the model gave no
  input at all (the one required parameter, or the one parameter of the tool, of a string or array type); ``"default"`` an optional
  parameter whose schema default is a plain JSON scalar (the model's value when it gave one, else
  the default); ``"skip"`` an optional parameter with no usable default, never passed so the tool's
  own default applies.
- Raises ``AgentError`` (never a raw ``KeyError`` or ``TypeError``) for no or an empty registry, for
  more tools than the expander takes (``MAX_EXPAND_ITEMS``), for a tool name that is not a ``call``
  target (``[A-Za-z0-9][A-Za-z0-9_-]*``), for a parameter name that is not
  ``[A-Za-z_][A-Za-z0-9_]*`` (it becomes a ``var`` path), for more than ``ARRIVAL_MAX_KEYS`` passed
  parameters and for a passed parameter whose name is internal-prefixed or reserved. A
  secret-looking name (``key``, ``password``) is passed, since it names a tool parameter and not a
  context key, and a non-empty schema default of it is never taken (``"skip"``). Messages name the
  tool, never a value.
- Pure: reads the registry, writes nothing, returns fresh dicts.

What a run of such a template is given as its tools:

- ``tool_targets(registry) -> list[str]``: the names alone, for a file that runs its tools in a ``parallel``
  state (``parallel_react``) and reads them as the option ``tool_targets``. Same refusals as ``tool_options``.
- ``records_results(envelope) -> bool``: the file reads its tool calls from the ``tools`` option, so
  the value of a call is only recorded as text (an observation, a trace entry). Pure, never raises.
- ``ShownResults(registry)``: a view of *registry* as an engine tool source. Every lookup reads
  *registry* live and *registry* is never changed. ``execute`` runs the call on *registry* itself
  (validation, calling convention, timeout, cache, retry and event log apply, ``gated`` passed on)
  and, for a successful call only, replaces the value with ``ToolResult.summary`` (``None`` reads
  ``"None"``); a whole number of up to 64 bits stays a number. A failed or timed-out result is
  returned unchanged. A value with no text (its ``__str__`` raises) reads ``UNSHOWABLE_RESULT``; the
  call stays successful and is not run again. ``subset`` narrows *registry* and wraps the result.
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
    """A default the template may write: a plain JSON scalar that is no template syntax and, for
    a parameter whose name looks like a secret, an empty one (the default is written into the
    definition text, which must hold no secret; the tool's own default applies instead)."""
    if not isinstance(spec, Mapping) or "default" not in spec:
        return False
    value = spec["default"]
    if not isinstance(value, _SCALARS):
        return False
    if value and is_forbidden_context_entry(name, ""):
        return False
    return not (isinstance(value, str) and "{{" in value)


def _with_default(spec: Any, types: list[str], default: Any) -> Any:
    """*spec* with the function's *default*, when that is a value of the one type it declares."""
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


# DECISION plan-2026-12-08T081741-86494fb1/D-012
# One call state serves every tool, so this expression builds the argument object of the selected one
# and the graph writes it OVER `tool_input`. Do NOT give it a context key of its own (a second copy of
# the values, in context, logs and the event log) and do NOT go back to one call state per tool.
def _arguments(parameters: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The JsonLogic that builds the argument object of one tool (``args``, module docstring)."""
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
    """The ``tool_targets`` option of *registry*: the tool names, in registry order, each a ``call``
    target. ``AgentError`` for no or an empty registry, for more tools than the expander takes and
    for a name that is no target. Pure."""
    if registry is None or len(registry) == 0:
        raise AgentError("a graph pattern needs at least one tool")
    return [_target_name(d.name) for d in _definitions(registry)]


def tool_options(
    registry: ToolRegistry | None, *, allow_empty: bool = False
) -> list[dict[str, Any]]:
    """The ``tools`` option of *registry* (see the module docstring).

    *allow_empty* is for a template that declares the ``without_tools`` variant (``pattern_inputs``): a
    ``None`` or empty registry then gives ``[]`` (no ``$each`` entry), where any other document raises
    ``AgentError("a graph pattern needs at least one tool")``.
    """
    if registry is None or len(registry) == 0:
        if allow_empty:
            return []
        raise AgentError("a graph pattern needs at least one tool")
    out: list[dict[str, Any]] = []
    for definition in _definitions(registry):
        name = _target_name(definition.name)
        parameters = _parameters(name, definition)
        # DECISION plan-2026-12-07T050529-791517ca/D-017
        # A graph records these NAMES only, so the recorded texts of react.json and reflexion.json must
        # SAY the call was made with the model's earlier tool_input, and the denial that the same call is
        # closed. Do NOT shorten them to the bare key list (the model then repeats the call until its
        # reply is cut) and do NOT add the values back. Recheck any new wording on a live model.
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
    """True for a file whose tool calls come from the ``tools`` option (see the module docstring)."""
    return "tools" in envelope.body.options_schema.properties


# DECISION plan-2026-12-08T040530-29e5f9c5/D-002
# The graph gets this view, never the caller's registry. Do NOT hand it the raw values: the call
# record holds a size marker for a container over its limit while the run ends ok, and long texts
# overflow the prompt. Do NOT wrap the tool functions instead (calling convention, timeout, cache, retry and the
# event log would change) and do NOT turn a failed result into a successful one to carry its text.
class ShownResults:
    """A tool source that records each successful value as its ``summary`` (see the module docstring)."""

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
