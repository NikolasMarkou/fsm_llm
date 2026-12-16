"""What a run of the ``swarm`` pattern adds to its graph (``patterns/swarm.json``).

The whole loop is data: ``pick`` routes to the state of one member of the closed list, the member
state is a ``call`` of that member's target (with the member's role), and what the member returns
under ``handoff`` decides who works next. Three things are not expressible in a graph and live
here: the registry that resolves the members, the record of the run in the host's memory, and the
filter of the model-written ``handoff.context``.

A MEMBER is a graph executable of the registry. It takes the inputs ``task``,
``handoff_message``, ``previous_agent``, ``previous_answer`` and ``handoff_context`` and ends with
two outputs: ``answer``, and ``handoff``, an object. ``{"next_agent": <member name>}`` hands the
task over, optionally with ``message`` (default: the member's answer) and ``context``; an object
with no ``next_agent`` ends the run with the member's answer.

Interface contract (callers: ``agents.agent.Agent`` and ``agents.agent_verdict``):

- ``is_swarm(envelope) -> bool``: the file, or the base of the preset, is the swarm template.
- ``pop_swarm_keywords(envelope, keywords) -> (targets, memory)``: takes ``targets=`` and
  ``memory=`` out of the keywords of an ``Agent`` of a swarm; ``(None, None)`` and nothing taken
  for any other file.
- ``swarm_run_objects(envelope, options, targets, memory, context) -> (targets, memory)``: what
  the runs of the agent use: the keyword, else that of the ``RunContext``. ``AgentError`` for no
  registry, and for members that cannot be routed to (no list, a name that is no identifier or
  is taken twice, a member with no target, an ``entry`` that is no member). ``(None, None)`` for
  any other file.
- ``swarm_upkeep(api, hook, memory) -> hook``: *hook* plus the upkeep of a swarm, before each
  step: ``handoff.context`` loses every internal-prefixed name and every run output before the
  next member is called, and ``current_agent`` and ``handoff_count`` are written to the hidden
  ``metadata`` buffer of *memory* (nothing for ``None``). They are context keys of no frame, so
  they reach no prompt.
- ``swarm_end(envelope, api, final_state, context) -> (Status, Reason | None) | None``: the status
  of a swarm that ended in a state declaring a failure (an unknown member, a handoff too many, a
  member that did not end ``ok``), ``None`` for any other end and any other file.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from fsm_llm.agents.outcome import run_owned_keys
from fsm_llm.agents.pattern_inputs import PATTERN_RUN_OUTPUTS
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.core.definitions.limits import ASCII_IDENTIFIER_PATTERN
from fsm_llm.core.definitions.results import last_failure_reason
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.memory import BUFFER_METADATA

__all__ = [
    "is_swarm",
    "pop_swarm_keywords",
    "swarm_end",
    "swarm_run_objects",
    "swarm_upkeep",
]

_TEMPLATE_ID = "swarm_graph"


def is_swarm(envelope: ExecutableEnvelope) -> bool:
    """Whether *envelope* runs the swarm template (the shipped file or a preset over it)."""
    fsm = envelope.body.fsm
    header = fsm.get("template") if isinstance(fsm, Mapping) else None
    return isinstance(header, Mapping) and header.get("id") == _TEMPLATE_ID


def pop_swarm_keywords(
    envelope: ExecutableEnvelope, keywords: dict[str, Any]
) -> tuple[Any, Any]:
    """``(targets, memory)`` taken out of *keywords* for a swarm (see the module text)."""
    if not is_swarm(envelope):
        return None, None
    return keywords.pop("targets", None), keywords.pop("memory", None)


def swarm_run_objects(
    envelope: ExecutableEnvelope,
    options: Mapping[str, Any],
    targets: Any,
    memory: Any,
    context: Any,
) -> tuple[Any, Any]:
    """The registry and the memory of the runs of a swarm, checked (see the module text)."""
    if not is_swarm(envelope):
        return None, None
    if context is not None:
        targets = context.registry if targets is None else targets
        memory = context.memory if memory is None else memory
    if targets is None:
        raise AgentError(
            "a swarm needs the registry that resolves its members: give targets= an "
            "ExecutableRegistry, or context= a RunContext with a registry"
        )
    members = options.get("members") or []
    if not members:
        raise AgentError("a swarm needs at least one member in members=")
    names: set[str] = set()
    for position, member in enumerate(members, 1):
        fields = member if isinstance(member, Mapping) else {}
        name, target = fields.get("name"), fields.get("target")
        if (
            not isinstance(name, str)
            or not re.fullmatch(ASCII_IDENTIFIER_PATTERN, name)
            or not isinstance(target, str)
            or not target
            or set(fields) - {"name", "target", "role"}
        ):
            raise AgentError(
                f"member no. {position} must be an object with a name (an identifier), a "
                "target (an executable id) and optionally a role"
            )
        if name in names:
            raise AgentError(f"two members are named {name!r}")
        names.add(name)
    entry = options.get("entry")
    if entry and entry not in names:
        raise AgentError(f"entry {entry!r} is no member: {sorted(names)}")
    return targets, memory


def swarm_upkeep(
    api: Any, hook: Callable[[str, int], None], memory: Any
) -> Callable[[str, int], None]:
    """*hook* with the upkeep of one swarm run behind it (see the module text)."""

    def upkeep(conversation_id: str, step: int) -> None:
        hook(conversation_id, step)
        raw = api.fsm_manager.copy_raw_context_data(conversation_id) or {}
        handed = raw.get("swarm_context")
        if isinstance(handed, dict) and api.get_stack_depth(conversation_id) == 1:
            kept = filter_caller_inputs(
                handed,
                side=InputSide.REMOTE,
                source="swarm handoff_context",
                owned=run_owned_keys(
                    PATTERN_RUN_OUTPUTS["swarm"], frozenset({"answer"})
                ),
            )
            if kept != handed:
                api.update_context(conversation_id, {"swarm_context": kept})
        if memory is None:
            return
        agent, done = raw.get("swarm_agent"), raw.get("swarm_done_hops")
        if isinstance(agent, str) and agent:
            memory.set(BUFFER_METADATA, "current_agent", agent)
        if isinstance(done, int):
            memory.set(BUFFER_METADATA, "handoff_count", done)

    return upkeep


# DECISION plan-2026-12-16T004830-b437dce8/D-038
# A member is its own `call` state (a role sits on a state), and only THIS template lets a failing
# terminal be the status of the agent run. Do NOT fold the members into one `choose` state (they
# could not wear different roles), do NOT make a terminal `result` outrank the stop reason for
# every pattern (`react` and `debate` runs would change status) and do NOT move the two run facts
# or the context filter into a private tool (it would replace the tools of the run's role
# catalog). See decisions.md D-038.
def swarm_end(
    envelope: ExecutableEnvelope,
    api: Any,
    final_state: str,
    context: Mapping[str, Any],
) -> tuple[Status, Reason | None] | None:
    """The status a swarm's terminal state declares when it is a failure, else ``None``."""
    if not is_swarm(envelope):
        return None
    state = api.fsm_definition.states.get(final_state)
    declared = None if state is None else state.result
    if declared is None or declared.status is Status.OK:
        return None
    if declared.reason is not None:
        return declared.status, declared.reason
    record = context.get("swarm_call")
    if isinstance(record, Mapping) and record.get("status") == Status.ABORTED.value:
        return Status.ABORTED, last_failure_reason(context)
    return declared.status, last_failure_reason(context)
