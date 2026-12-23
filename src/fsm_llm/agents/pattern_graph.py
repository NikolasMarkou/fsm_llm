"""Graph mode of ``Agent``: a pattern run on the one engine body.

A pattern whose ``body.fsm`` is a template, or that applies a private primitive, is a
graph pattern. This module holds what such a run adds: the tools and the approver of
its ``API``, its definition, its step ceiling and the before-step upkeep.

The engine asks the approver once per flagged call and mints the grant itself: no
code here asks, reads or writes one.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Collection, Mapping
from typing import TYPE_CHECKING, Any, cast

from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.debate_position import applies_position_tool, with_position_tool
from fsm_llm.agents.host_tools import (
    check_host_tools,
    host_tool_registry,
    host_tools_of,
    tool_timeout,
)
from fsm_llm.agents.outcome import caller_prompt_keys
from fsm_llm.agents.pattern_chain import is_chain, keep_gate_turn, raw_context
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.agents.pattern_primitive_records import (
    drop_record_value,
    failed_critical_call,
)
from fsm_llm.agents.pattern_primitives import (
    applied_primitives,
    primitive_callables,
    primitive_registry,
    primitive_writes,
    step_primitives,
    step_result_keys,
    verify_primitives,
    with_private_steps_unasked,
)
from fsm_llm.agents.pattern_tools import ShownResults, records_results
from fsm_llm.agents.summarization import make_observation_summarizer
from fsm_llm.agents.verify_steps import VERIFY_RESULT_KEY
from fsm_llm.core.definitions import (
    CONTEXT_KEY_CUT_OFF,
    DEFAULT_CALL_RESULT_KEY,
    AgentError,
)
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.core.definitions.expand import is_template
from fsm_llm.core.definitions.limits import DEFAULT_PARALLEL_RESULT_KEY
from fsm_llm.tools import ToolRegistry, smart_truncate

if TYPE_CHECKING:
    from .agent import Agent
    from .run_guards import RunScope

__all__ = [
    "CARRIED_CUT_OFF",
    "GRAPH_STEPS_PER_ITERATION",
    "GRAPH_STEP_MARGIN",
    "answer_marked_cut",
    "carry_cut_off",
    "carried_cut_off",
    "cut_observations",
    "graph_api_kwargs",
    "graph_definition",
    "graph_options",
    "graph_run_output_keys",
    "graph_step_ceiling",
    "graph_upkeep",
    "is_graph_pattern",
    "refusal_keeper",
    "refuse_unsupported",
]

#: The internal context key a graph run keeps the cut-off record of its last SPEAKING step under (below).
CARRIED_CUT_OFF = "_answer_cut_off"

#: Engine steps one iteration of the dearest shipped graph costs (a reflexion turn; react costs 6).
GRAPH_STEPS_PER_ITERATION = 8
#: Steps the run costs beyond its iterations: the seed, the conclusion, a stall, a denied call.
GRAPH_STEP_MARGIN = 16

# the record of a graph's tool call, the states that have just copied it into an observation, and
# the most characters of its value left in the record after that
# the shipped graphs record in `recorded`; a user copy of an earlier file has the other two
_RECORDED_STATES = ("recorded", "recorded_ok", "recorded_failed")
_SHOWN_VALUE_MAX = 200


def is_graph_pattern(envelope: ExecutableEnvelope) -> bool:
    """True when ``body.fsm`` is a template or applies a private primitive."""
    body = envelope.body
    return isinstance(body.fsm, Mapping) and (
        is_template(body.fsm) or bool(applied_primitives(envelope))
    )


def graph_step_ceiling(
    max_iterations: int, steps_per_iteration: int | None = None
) -> tuple[int, str]:
    """The core step ceiling of a graph run and the formula text that explains it.

    *steps_per_iteration* is the document's ``agent.step_budget`` (the engine steps of
    its dearest loop turn); ``None`` is ``GRAPH_STEPS_PER_ITERATION``. The ceiling is a
    net under a graph that does not stop, never the stop of a healthy one.
    """
    if steps_per_iteration is None:
        per, name = GRAPH_STEPS_PER_ITERATION, "GRAPH_STEPS_PER_ITERATION"
    else:
        per, name = steps_per_iteration, "step_budget"
    return (
        per * max_iterations + GRAPH_STEP_MARGIN,
        f"max_iterations {max_iterations} x {name} {per} + GRAPH_STEP_MARGIN {GRAPH_STEP_MARGIN}",
    )


def _serve_catalog(
    out: dict[str, Any], roles: Any, tools: Any, instead_of: Any = None
) -> None:
    """Put a copy of the catalog *roles* that serves *tools* under ``out["roles"]``.

    The engine takes one tool source; the host's catalog is not changed.
    """
    held = getattr(roles, "tools", None)
    if held is None or (instead_of is not None and held is not instead_of):
        return
    out["roles"] = catalog = copy.copy(roles)
    catalog.tools = tools


def graph_api_kwargs(agent: Agent) -> dict[str, Any]:
    """The ``tools`` and ``approver`` a graph run hands to its ``API``.

    ``tools`` is a NEW registry of the private primitives alone, a NEW registry of the
    named host tools alone, or the agent's registry (seen through ``ShownResults`` when
    the file records tool results).
    """
    out: dict[str, Any] = {}
    if applied_primitives(agent.envelope):
        # the primitives' own registry; the agent's tools are what they run, never what is named
        out["tools"] = private = primitive_registry(
            agent,
            timeout_seconds=tool_timeout(agent._host.handler_timeout),
        )
        _serve_catalog(out, agent._host.roles, private)
    elif found := check_host_tools(agent.envelope, agent._options, agent.tools):
        # the named tools' own registry, never the agent's: nothing else can name the tools
        out["tools"] = host_tool_registry(
            found,
            cast(ToolRegistry, agent.tools),
            tool_timeout(agent._host.handler_timeout),
        )
    elif agent.tools is not None and not is_chain(agent.envelope):
        # a chain with no gate applies no tool: the run's API gets none of the registry
        out["tools"] = agent.tools
        if records_results(agent.envelope):
            out["tools"] = shown = ShownResults(agent.tools)
            _serve_catalog(out, agent._host.roles, shown, instead_of=agent.tools)
        if step_primitives(agent.envelope):
            # the steps of a variant (memory, verify) beside the tools the run already shows, in one registry of the API
            before = out["tools"]
            out["tools"] = overlay = primitive_registry(
                agent,
                timeout_seconds=tool_timeout(agent._host.handler_timeout),
                base=before,
            )
            roles = out.get("roles", agent._host.roles)
            _serve_catalog(out, roles, overlay, instead_of=before)
    if (tools := with_position_tool(agent.envelope, out.get("tools"))) is not None:
        out["tools"] = tools
    if agent.hitl is not None:
        out["approver"] = with_private_steps_unasked(agent.envelope, agent.hitl)
    return out


def _refuse_beside_position_tool(agent: Agent) -> None:
    """``AgentError`` for catalog tools on a graph that brings its own tool."""
    # Said here, before the engine's two-registries `ValueError`: that one names `tools=`, which such
    # an agent refuses.
    if (
        applies_position_tool(agent.envelope)
        and getattr(agent._host.roles, "tools", None) is not None
    ):
        raise AgentError(
            f"{type(agent).__name__}: a debate runs no host tool and has no role: "
            "give roles= a RoleCatalog without tools"
        )


def refuse_unsupported(agent: Agent) -> None:
    """Raise ``AgentError`` for what a graph run has no form for."""
    # What a graph holds no form for is a host object nobody declared: the store of a memory file is
    # the exception (`primitive_callables`).
    found = check_host_tools(agent.envelope, agent._options, agent.tools)
    _refuse_beside_position_tool(agent)
    primitives = applied_primitives(agent.envelope)
    if primitives and records_results(agent.envelope):
        raise AgentError(
            f"pattern {agent.envelope.id!r} applies {list(primitives)} and also "
            "calls the run's tools: a run has one or the other"
        )
    if primitives or found:
        tool_timeout(agent._host.handler_timeout)
    if extra := sorted(
        str(n) for n in agent._callables if n not in primitive_callables(agent.envelope)
    ):
        raise AgentError(
            f"pattern {agent.envelope.id!r} runs as a graph and takes no host callables "
            f"(got {extra}) beyond the objects its private steps read: a graph holds no "
            "callable. Unset callables="
        )


# A `refused_actions` entry must not outlive a run of that call (same tool, same argument values): never keep the calls in context, compare key names alone or touch a grant here.
def refusal_keeper(api: Any, conversation_id: str) -> Callable[[], None]:
    """The before-step upkeep of ``refused_actions`` for one conversation.

    An entry is dropped when the call it records (same tool, same argument values) runs.
    """
    # (the entry prefix, a digest of the arguments) of each call; held here, never in context
    performed: set[tuple[str, str]] = set()
    refused: set[tuple[str, str]] = set()

    def keep() -> None:
        state = api.get_current_state(conversation_id)
        raw = raw_context(api, conversation_id)
        record = raw.get(DEFAULT_CALL_RESULT_KEY)
        if state in ("tool_ran", "call_failed") and isinstance(record, dict):
            arguments = json.dumps(
                raw.get(ContextKeys.TOOL_INPUT), sort_keys=True, default=str
            )
            call = (
                f"{raw.get(ContextKeys.TOOL_NAME)}({raw.get('tool_keys') or []}):",
                hashlib.sha256(arguments.encode()).hexdigest(),
            )
            if state == "tool_ran" and record.get("reason") != "inputs_missing":
                performed.add(call)
                refused.discard(call)
            elif record.get("reason") == "approval_denied" and call not in performed:
                refused.add(call)
        # an entry names the keys only: it stays while some call it names was refused and never ran
        gone = tuple({name for name, _ in performed} - {name for name, _ in refused})
        entries = raw.get(ContextKeys.REFUSED_ACTIONS) if raw else None
        if not isinstance(entries, list):
            return
        kept = [entry for entry in entries if not str(entry).startswith(gone)]
        if kept != entries:
            api.update_context(conversation_id, {ContextKeys.REFUSED_ACTIONS: kept})

    return keep


def graph_run_output_keys(envelope: ExecutableEnvelope) -> frozenset[str]:
    """The keys a graph writes for itself, which ``initial_context`` may not seed."""
    fsm = envelope.body.fsm
    keys = fsm.get("handler_only_keys") if isinstance(fsm, Mapping) else None
    named = {k for k in keys if isinstance(k, str)} if isinstance(keys, list) else set()
    return frozenset(
        {
            *named,
            DEFAULT_CALL_RESULT_KEY,
            DEFAULT_PARALLEL_RESULT_KEY,
            CARRIED_CUT_OFF,
            *primitive_writes(envelope),
            *step_result_keys(envelope),
        }
    )


def carry_cut_off(api: Any, conversation_id: str, step: int) -> None:
    """Keep the cut-off record of a speaking previous step under ``CARRIED_CUT_OFF``.

    A graph answers in a speaking state and then takes silent steps, and the engine
    clears the record at every turn, so the last turn never carries the cut of the
    reply.
    """
    raw = raw_context(api, conversation_id)
    held = raw.get(CARRIED_CUT_OFF)
    if step <= 1:
        if held:  # a forged or stale value of a previous run never reaches the verdict
            api.update_context(conversation_id, {CARRIED_CUT_OFF: {}})
        return
    state = api.fsm_definition.states.get(api.get_current_state(conversation_id))
    form = None if state is None else state.conversation
    if form is None or not (form.response_instructions or form.say):
        return  # the previous step was silent: its (empty) record says nothing about the answer
    record = raw.get(CONTEXT_KEY_CUT_OFF)
    record = dict(record) if isinstance(record, dict) else {}
    if record != (held or {}):
        api.update_context(conversation_id, {CARRIED_CUT_OFF: record})


def carried_cut_off(api: Any, conversation_id: str) -> dict[str, Any]:
    """The record ``carry_cut_off`` kept, ``{}`` when there is none."""
    if conversation_id not in api.list_active_conversations():
        return {}
    record = raw_context(api, conversation_id).get(CARRIED_CUT_OFF)
    return dict(record) if isinstance(record, dict) else {}


def answer_marked_cut(api: Any, conversation_id: str) -> bool:
    """True when ``ContextKeys.ANSWER_TRUNCATED`` is true in the run's context.

    False for a conversation that is gone.
    """
    if conversation_id not in api.list_active_conversations():
        return False
    return raw_context(api, conversation_id).get(ContextKeys.ANSWER_TRUNCATED) is True


def cut_observations(api: Any, conversation_id: str) -> None:
    """Keep the recorded tool results within the observation limits.

    A graph builds an observation by an expression, which cannot cut. In a recording
    state a long ``call_result.value`` is dropped from the record: it is already in the
    observation.
    """
    raw = raw_context(api, conversation_id)
    update: dict[str, Any] = {}
    entries = raw.get(ContextKeys.OBSERVATIONS)
    if isinstance(entries, list):
        cut = [
            smart_truncate(entry, Defaults.MAX_OBSERVATION_LENGTH)
            if isinstance(entry, str)
            else entry
            for entry in entries[-Defaults.MAX_OBSERVATIONS :]
        ]
        if cut != entries:
            update[ContextKeys.OBSERVATIONS] = cut
    record = raw.get(DEFAULT_CALL_RESULT_KEY)
    if isinstance(record, dict):
        value = record.get("value")
        # only in a recording state: before it the graph has not read the value yet
        if (
            isinstance(value, str)
            and len(value) > _SHOWN_VALUE_MAX
            and api.get_current_state(conversation_id) in _RECORDED_STATES
        ):
            update[DEFAULT_CALL_RESULT_KEY] = {
                k: v for k, v in record.items() if k != "value"
            }
    if update:
        api.update_context(conversation_id, update)


def graph_upkeep(
    api: Any,
    envelope: ExecutableEnvelope,
    *,
    hitl: Any = None,
    scope: RunScope | None = None,
    summarize_after: int | None = None,
) -> Callable[[str, int], None]:
    """The before-step hook of one graph run: ``hook(conversation_id, step)``.

    With *summarize_after* the observations past that count are condensed into one
    entry. The error of a failed critical primitive is raised after the rest of the
    upkeep.
    """
    records = records_results(envelope)
    primitives = (*applied_primitives(envelope), *step_primitives(envelope))
    verifies = verify_primitives(envelope)
    gates = is_chain(envelope)
    keepers: dict[str, Callable[[], None]] = {}
    condense = make_observation_summarizer(summarize_after) if summarize_after else None

    def upkeep(conversation_id: str, step: int) -> None:
        if records:
            cut_observations(api, conversation_id)
        if condense is not None:
            condensed = condense(raw_context(api, conversation_id))
            if condensed:
                api.update_context(conversation_id, condensed)
        if records and hitl is not None:
            if conversation_id not in keepers:
                keepers[conversation_id] = refusal_keeper(api, conversation_id)
            keepers[conversation_id]()
        failed = None
        if primitives:
            drop_record_value(api, conversation_id, primitives)
            if verifies:
                # the verdict is in `verification`; the record would show the task a second time
                drop_record_value(api, conversation_id, verifies, key=VERIFY_RESULT_KEY)
            failed = failed_critical_call(api, conversation_id, primitives, scope)
        if gates:
            keep_gate_turn(api, conversation_id)
        else:
            carry_cut_off(api, conversation_id, step)
        if failed:
            raise failed

    return upkeep


def graph_options(
    envelope: ExecutableEnvelope, options: Mapping[str, Any], max_iterations: int
) -> dict[str, Any]:
    """The resolved *options* plus the run's ``max_iterations`` and ``max_reflections``.

    Returns a new dict. Raises ``AgentError`` for a bad extra-keys option.
    """
    declared = envelope.body.options_schema.properties
    out = dict(options)
    # duplicate extra keys given by id are dropped here, as the classes drop them: the template
    # would refuse to expand them
    if (
        found := host_tools_of(envelope, out)
    ) is not None and found.extra_option in out:
        out[found.extra_option] = list(found.extra)
    if "max_iterations" in declared:
        out["max_iterations"] = max_iterations
    if "max_reflections" in declared:
        out.setdefault("max_reflections", Defaults.MAX_REFLECTIONS)
    return out


def graph_definition(
    envelope: ExecutableEnvelope,
    *,
    tools: ToolRegistry | None,
    approval: bool,
    options: Mapping[str, Any],
    output_schema: type | None,
    task: str,
    initial_context: Mapping[str, Any] | None,
    hidden: Collection[str],
    text_variables: Mapping[str, str] | None = None,
    reflect_every_n: int | None = None,
) -> dict[str, Any]:
    """The instantiated FSM of one graph run: ``pattern_fsm`` over the derived options.

    *approval* selects the ``approval`` variant; *hidden* are the keys left out of the
    field prompt keys; *text_variables* are merged after the derived ones.
    """
    variables: dict[str, str] = {}
    if "tool_names" in envelope.variables and tools is not None:
        variables["tool_names"] = ", ".join(t.name for t in tools.list_tools())
    variables.update(text_variables or {})
    return pattern_fsm(
        envelope,
        tools=tools,
        task_description=task[: Defaults.MAX_TASK_PREVIEW_LENGTH],
        approval=approval,
        options=options,
        output_schema=output_schema,
        context_keys=caller_prompt_keys(initial_context, hidden),
        variables=variables,
        reflect_every_n=reflect_every_n,
    )
