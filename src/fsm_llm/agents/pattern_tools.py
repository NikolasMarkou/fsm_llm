"""The ``tools`` option of a graph pattern: one entry per tool of a run (plan b6b24aef, step 2, D-005).

A graph pattern (``react``, ``reflexion``) is a TEMPLATE: its ``body.fsm`` carries a ``template``
header and generates one ``call`` state per tool with ``$each`` over the option ``tools``. This
module is the one reading of a ``ToolRegistry`` as that option, so the agent, the tests and the
document all see the same shape.

Interface contract:

- ``tool_options(registry) -> list[dict]``: the value of the ``tools`` option for *registry*, in
  registry order. Each entry is ``{"name": str, "keys": [str, ...], "parameters": [<parameter>,
  ...]}``: ``keys`` are the parameter names the generated ``call`` state passes (every ``source``
  but ``"skip"``, in schema order; empty for a tool the graph calls with no input) and each
  parameter ``{"name": str, "required": bool, "type": str, "source": str}`` plus ``"default"`` for
  a parameter whose ``source`` is ``"default"``. ``type`` is the JSON Schema type (``""`` when
  the schema has none or several). ``required`` follows the agents' convention
  (``recover_tool_input``): a name listed in ``required``, or every property when the schema has
  no ``required`` key (``describe_tool`` reads that case as all optional; a graph must pass the
  parameter, so it does not). ``source`` is what the generated ``call`` state passes (D-005):
  ``"input"`` the model's ``tool_input.<name>``; ``"task"`` / ``"task_list"`` the same, or the task
  text / a one-element list of it when the model gave no input at all (the one required parameter
  of a string / array type, as ``recover_tool_input``); ``"default"`` an optional parameter whose
  schema default is a plain JSON scalar (the model's value when it gave one, else the default);
  ``"skip"`` an optional parameter with no usable default: it is never passed and the tool's own
  default applies, whatever the model extracted.
- Raises ``AgentError`` (never a raw ``KeyError``/``TypeError``) for no registry or an empty one,
  for more tools than the expander takes (``MAX_EXPAND_ITEMS``), for a tool or a parameter name
  that is not ``[A-Za-z_][A-Za-z0-9_]*`` (a name becomes a state id and a ``var`` path), and for
  more than one parameter named alike, and for a parameter the graph would pass whose name is
  internal-prefixed or reserved. A secret-looking name (``key``, ``password``) is passed: it names a
  tool parameter, not a context key, and a non-empty schema default of it is never taken (``"skip"``).
  Messages name the tool, never a value.
- Pure: reads the registry, writes nothing, returns fresh dicts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from fsm_llm.constants import MAX_EXPAND_ITEMS, is_forbidden_context_entry
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.kinds import checked_public_names
from fsm_llm.tools import ToolRegistry

__all__ = ["tool_options"]

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
# A tool is a `call` target, and a target id starts with a letter or a digit (`core.definitions` target pattern)
_TOOL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_]{0,63}")
_SCALARS = (str, int, float, bool)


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


def _parameters(tool: str, schema: Any) -> list[dict[str, Any]]:
    properties = schema.get("properties") if isinstance(schema, Mapping) else None
    if not isinstance(properties, Mapping):
        properties = {}
    listed = schema.get("required") if isinstance(schema, Mapping) else None
    required = (
        {n for n in listed if isinstance(n, str)}
        if isinstance(listed, list | tuple)
        else set(properties)
    )
    only = [n for n in properties if n in required]
    out: list[dict[str, Any]] = []
    for name, spec in properties.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise AgentError(
                f"tool {tool!r} has a parameter name that is not [A-Za-z_][A-Za-z0-9_]* "
                "(it becomes a path in the graph): rename the parameter"
            )
        types = _types(spec)
        kind = types[0] if len(types) == 1 else ""
        entry: dict[str, Any] = {
            "name": name,
            "required": name in required,
            "type": kind,
        }
        if name in required:
            recoverable = len(only) == 1
            if recoverable and (not types or "string" in types):
                entry["source"] = "task"
            elif recoverable and "array" in types:
                entry["source"] = "task_list"
            else:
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
    definitions = registry.list_tools()
    if len(definitions) > MAX_EXPAND_ITEMS:
        raise AgentError(
            f"a graph pattern takes at most {MAX_EXPAND_ITEMS} tools "
            f"({len(definitions)} given)"
        )
    out: list[dict[str, Any]] = []
    for definition in definitions:
        name = definition.name
        if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
            raise AgentError(
                f"tool {str(name)[:60]!r} is not [A-Za-z0-9][A-Za-z0-9_]* (its name becomes a "
                "state id and a call target of the graph): rename the tool"
            )
        parameters = _parameters(name, definition.parameter_schema)
        # DECISION plan-2026-12-07T050529-791517ca/D-017
        # A graph records these NAMES only, so the recorded texts of react.json and reflexion.json must
        # SAY the call was made with the model's earlier tool_input, and the denial that the same call is
        # closed. Do NOT shorten them to the bare key list (the model then repeats the call until its
        # reply is cut) and do NOT add the values back. Recheck any new wording on a live model.
        keys = [p["name"] for p in parameters if p["source"] != "skip"]
        out.append({"name": name, "keys": keys, "parameters": parameters})
    return out
