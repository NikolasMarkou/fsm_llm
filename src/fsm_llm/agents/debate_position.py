"""``debate_position``, the one tool of the ``debate`` file: a primitive with no host callable.

Interface contract (caller: ``pattern_graph``):

- ``applies_position_tool(envelope) -> bool``: the file runs no tool of its own (``requires.tools``
  ``none``) and a ``call`` state of it targets ``debate_position``. Pure, never raises for a loaded
  file.
- ``with_position_tool(envelope, registry) -> ToolRegistry | None``: for such a file a NEW registry
  of *registry*'s tools (none for ``None``) plus ``debate_position``, *registry* itself never
  changed; else *registry* as it is. The tool is pure and read-only:
  ``(proposition={"v": text}, rounds=debate_rounds)`` gives ``0``, or, when the text is empty after
  ``strip()``, the ``round_num`` of the last recorded round whose proposition is not. It returns a
  number and not the text, because the value in a primitive's record is cut at
  ``MAX_RETURN_VALUE_CHARS``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm.agents.recording import artifact_text
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.tools import READ_ONLY_ANNOTATIONS, ToolDefinition, ToolRegistry

__all__ = ["POSITION_TOOL", "applies_position_tool", "with_position_tool"]

#: The built-in primitive ``patterns/debate.json`` applies.
POSITION_TOOL = "debate_position"
#: The one key of the wrapper object the proposition travels in.
_VALUE = "v"


def _position(proposition: Mapping[str, Any], rounds: list[Any]) -> int:
    """The body of ``debate_position`` (see ``with_position_tool`` in the module text)."""
    if artifact_text(proposition[_VALUE]).strip():
        return 0
    for entry in reversed(rounds):
        if artifact_text(entry.get("proposition")).strip():
            return int(entry["round_num"])
    return 0


def position_tool() -> ToolDefinition:
    """A new definition of ``debate_position``."""
    return ToolDefinition(
        name=POSITION_TOOL,
        description="The recorded round that holds the position of a debate.",
        parameter_schema={
            "type": "object",
            "properties": {
                "proposition": {"type": "object"},
                "rounds": {"type": "array"},
            },
            "required": ["proposition", "rounds"],
        },
        execute_fn=_position,
        annotations=READ_ONLY_ANNOTATIONS,
    )


def applies_position_tool(envelope: ExecutableEnvelope) -> bool:
    """Whether a run of this file gets ``debate_position`` (see the module text)."""
    body: Any = envelope.body.fsm
    return envelope.requires.tools == "none" and any(
        isinstance(state, Mapping)
        and isinstance(call := state.get("call"), Mapping)
        and call.get("target") == POSITION_TOOL
        for state in body.get("states", {}).values()
    )


# DECISION plan-2026-12-08T020008-45124f77/D-002
# `debate_position` goes into a registry of the run's own `API` only. Do NOT register it on a
# registry a caller gave or a model picks tools from (hence `requires.tools` must be "none"), do NOT
# return the proposition text from it (a call record cuts a value at 8,000 characters), and do NOT route its
# `on_failure` back into the debate: a lost restore must end the run failed, never ok. See
# decisions.md D-002.
# DECISION plan-2026-12-08T020008-45124f77/D-003
# Keyed on the call target, not on the id or the class: a host's own copy of the graph with its texts
# written in, run by an `Agent`, needs the tool too (the shipped file runs through `Agent("debate")`,
# which fills its variables). The given registry is copied: do NOT register into it.
# See decisions.md D-003.
def with_position_tool(
    envelope: ExecutableEnvelope, registry: ToolRegistry | None
) -> ToolRegistry | None:
    """A new registry of *registry*'s tools plus ``debate_position`` when the file applies it, else
    *registry* itself (see the module text)."""
    if not applies_position_tool(envelope):
        return registry
    out = ToolRegistry()
    for tool in [] if registry is None else registry.list_tools():
        out.register(tool)
    return out.register(position_tool())
