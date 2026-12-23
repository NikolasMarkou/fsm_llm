"""What a run of the ``swarm`` pattern adds to its graph (``patterns/swarm.json``).

The whole loop is data. Three things are not expressible in a graph and live here:
the registry that resolves the members, the record of the run in the host's memory,
and the filter of the model-written ``handoff.context``.

A MEMBER is a graph executable of the registry with the outputs ``answer`` and
``handoff``. ``{"next_agent": <member name>}`` hands the task over; an object with no
``next_agent`` ends the run with the member's answer.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from fsm_llm.agents.outcome import run_owned_keys
from fsm_llm.agents.pattern_specs import SPECS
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
    """True when *envelope* runs the swarm template (the file or a preset over it)."""
    fsm = envelope.body.fsm
    header = fsm.get("template") if isinstance(fsm, Mapping) else None
    return isinstance(header, Mapping) and header.get("id") == _TEMPLATE_ID


def pop_swarm_keywords(
    envelope: ExecutableEnvelope, keywords: dict[str, Any]
) -> tuple[Any, Any]:
    """Take ``targets=`` and ``memory=`` out of the *keywords* of a swarm ``Agent``.

    ``(None, None)`` and nothing taken for any other file.
    """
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
    """The registry and the memory the runs of a swarm use, checked.

    ``AgentError`` for no registry and for members that cannot be routed to.
    """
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
    """*hook* plus the upkeep of a swarm, before each step.

    ``handoff.context`` loses every internal-prefixed name and every run output before
    the next member is called.
    """

    def upkeep(conversation_id: str, step: int) -> None:
        hook(conversation_id, step)
        raw = api.fsm_manager.copy_raw_context_data(conversation_id) or {}
        handed = raw.get("swarm_context")
        if isinstance(handed, dict) and api.get_stack_depth(conversation_id) == 1:
            kept = filter_caller_inputs(
                handed,
                side=InputSide.REMOTE,
                source="swarm handoff_context",
                owned=run_owned_keys(SPECS["swarm"].run_outputs, frozenset({"answer"})),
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


# A member is its own `call` state so each can wear a role: never fold the members into one `choose` state or let a terminal `result` outrank the stop reason for every pattern.
def swarm_end(
    envelope: ExecutableEnvelope,
    api: Any,
    final_state: str,
    context: Mapping[str, Any],
) -> tuple[Status, Reason | None] | None:
    """The status a swarm's terminal state declares for a failure, else ``None``."""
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
