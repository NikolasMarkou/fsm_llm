"""Private primitives: a handler-shaped function applied by one ``call`` state of a graph pattern.

A graph document holds no code. What a pattern did in a handler (read context keys, compute, write
context keys) it does as a TOOL that one ``call`` state applies after the turn committed
(``engine/api/primitive_run.py``). Such a tool is private: it lives in a registry of the run's own
``API`` and nowhere a model picks tools from.

Interface contract:

- ``handler_tool(name, body, *, reads, writes, description, timeout_seconds=None) -> ToolDefinition``:
  *body* is ``f(context) -> updates``. The tool has one parameter per name of *reads*, each the object
  ``{"v": value}`` (so an absent key is a value like any other and never ``inputs_missing``); *body*
  gets a dict of the reads that have a value. The tool returns one entry per name of *writes*: what
  *body* returned, else the value it read. The document writes both sides:
  ``inputs: {key: {"obj": ["v", {"var": key}]}}`` and ``returns: {key: "value.<key>"}``. A write with
  neither (``None``) fails the whole call and nothing is merged. A *body* that raises fails the call.
- ``applied_primitives(envelope) -> tuple[str, ...]``: the private primitives a ``call`` state of the
  file names as its literal ``target`` (``()`` for every other file). Pure, never raises. Each of them
  runs the user's tools with NO approval path, so ``PatternAgent`` refuses a flagged tool and a
  ``HumanInTheLoop`` for such a file.
- ``primitive_writes(envelope) -> frozenset[str]``: the context keys those primitives write. They are
  run outputs a caller may not seed (the loader refuses them in ``handler_only_keys``, being ``returns``).
- ``primitive_registry(agent, *, timeout_seconds=None) -> ToolRegistry``: a NEW registry of exactly
  those tools, bound to the agent of one run. ``AgentError`` when a primitive needs the run's tools
  and the agent has none.
- ``drop_record_value(api, conversation_id, names)``: removes ``value`` from the ``call_result`` record
  of a finished call of one of *names*. What the primitive returned is already in the context keys of
  ``returns``; the record would hold a second copy in the result's final context. Writes nothing else
  and nothing for another record.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.rewoo_plan import execute_plans
from fsm_llm.core.definitions import DEFAULT_CALL_RESULT_KEY, AgentError
from fsm_llm.core.definitions.executable import PatternEnvelope
from fsm_llm.tools import ToolDefinition, ToolRegistry

if TYPE_CHECKING:
    from .pattern_agent import PatternAgent

__all__ = [
    "PLAN_TOOL",
    "applied_primitives",
    "drop_record_value",
    "handler_tool",
    "primitive_registry",
    "primitive_writes",
]

#: The primitive ``patterns/rewoo.json`` applies: it runs the whole plan.
PLAN_TOOL = "rewoo_execute"

#: The one key of the wrapper object a read value travels in.
_VALUE = "v"

_Body = Callable[[dict[str, Any]], dict[str, Any]]


def handler_tool(
    name: str,
    body: _Body,
    *,
    reads: Sequence[str],
    writes: Sequence[str],
    description: str,
    timeout_seconds: float | None = None,
) -> ToolDefinition:
    """The tool form of the handler-shaped *body* (see the module text)."""

    def apply(**inputs: Any) -> dict[str, Any]:
        context = {
            key: inputs[key][_VALUE] for key in reads if inputs[key][_VALUE] is not None
        }
        updates = body(dict(context))
        return {key: updates.get(key, context.get(key)) for key in writes}

    return ToolDefinition(
        name=name,
        description=description,
        parameter_schema={
            "type": "object",
            "properties": {key: {"type": "object"} for key in reads},
            "required": list(reads),
        },
        execute_fn=apply,
        timeout_seconds=timeout_seconds,
    )


class _Primitive(NamedTuple):
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    bind: Callable[[PatternAgent], _Body]
    description: str


def _bind_plan(agent: PatternAgent) -> _Body:
    if agent.tools is None:
        raise AgentError(f"{PLAN_TOOL} needs the run's tools and the agent has none")
    return partial(execute_plans, tools=agent.tools)


_PRIMITIVES: Mapping[str, _Primitive] = {
    PLAN_TOOL: _Primitive(
        reads=(ContextKeys.PLAN_BLUEPRINT,),
        writes=(
            ContextKeys.EVIDENCE,
            ContextKeys.EVIDENCE_STATUS,
            ContextKeys.REWOO_TRACE,
        ),
        bind=_bind_plan,
        description="Run every step of the plan.",
    ),
}


def applied_primitives(envelope: PatternEnvelope) -> tuple[str, ...]:
    """The private primitives the file applies (see the module text)."""
    body: Any = envelope.body.fsm
    states = body.get("states") if isinstance(body, Mapping) else None
    if not isinstance(states, Mapping):
        return ()
    targets = {
        target
        for state in states.values()
        if isinstance(state, Mapping)
        and isinstance(call := state.get("call"), Mapping)
        and isinstance(target := call.get("target"), str)
    }
    return tuple(name for name in _PRIMITIVES if name in targets)


def primitive_writes(envelope: PatternEnvelope) -> frozenset[str]:
    """The context keys the private primitives of the file write."""
    return frozenset(
        key for name in applied_primitives(envelope) for key in _PRIMITIVES[name].writes
    )


# DECISION plan-2026-12-08T081741-86494fb1/D-005
# A private primitive goes into a NEW registry of one run's `API`. Do NOT register it on the agent's
# `tools` (a plan step or a model could then name it), do NOT wrap it in `ShownResults` (it cuts the
# results the pattern keeps whole), and do NOT give a flagged tool an approval path here: the body
# calls `execute(call)` with no grant, so the agent and the body both refuse it. Keyed on the call
# target, not on the pattern id: a preset or a host's copy of the graph needs the tool too.
# See decisions.md D-005.
def primitive_registry(
    agent: PatternAgent, *, timeout_seconds: float | None = None
) -> ToolRegistry:
    """A new registry of the private primitives of *agent*'s file (see the module text)."""
    registry = ToolRegistry()
    for name in applied_primitives(agent.envelope):
        primitive = _PRIMITIVES[name]
        registry.register(
            handler_tool(
                name,
                primitive.bind(agent),
                reads=primitive.reads,
                writes=primitive.writes,
                description=primitive.description,
                timeout_seconds=timeout_seconds,
            )
        )
    return registry


def drop_record_value(api: Any, conversation_id: str, names: Sequence[str]) -> None:
    """Remove the returned value from the record of a private call (see the module text)."""
    raw = api.fsm_manager.copy_raw_context_data(
        api.get_sub_conversation_id(conversation_id)
    )
    record = raw.get(DEFAULT_CALL_RESULT_KEY) if raw else None
    if isinstance(record, dict) and record.get("target") in names and "value" in record:
        api.update_context(
            conversation_id,
            {
                DEFAULT_CALL_RESULT_KEY: {
                    k: v for k, v in record.items() if k != "value"
                }
            },
        )
