"""Graph mode of ``PatternAgent``: a handler-free pattern run on the standard run (plan b6b24aef, step 3).

A ``pattern`` document whose ``body.fsm`` is a TEMPLATE (a ``template`` header,
``core.definitions.expand``) or applies a private primitive is a GRAPH pattern (``react`` and
``reflexion`` as graphs): the whole loop is states, edges, ``set`` and ``call`` states of the one graph.
``PatternAgent`` runs it on ``BaseAgent._standard_run`` (stream, hooks, cancel token,
``initial_context``, the full final context and the ``AgentResult`` assembly all stay) and this module
holds what such a run adds:

- Detection: ``is_graph_pattern(envelope)``. Any other pattern body is a plain FSM run as it stands:
  no tools or approver reach its ``API``.
- The API of a run gets ``tools=<the agent's registry>`` and ``approver=<the agent's HumanInTheLoop>``
  through ``BaseAgent._create_api`` (``graph_api_kwargs``, the one construction seam). The engine asks the
  approver ONCE per flagged call, after the turn committed, and mints the digest-bound grant itself
  (``engine/api/primitive_approval.py``); no agent code asks, so the human is never asked twice.
- The instantiated FSM (``graph_fsm``) is ``pattern_fsm`` over the options the agent derives: ``tools``
  (``pattern_tools.tool_options``), ``max_iterations`` (the config's), ``max_reflections`` and
  ``context_keys`` (the lead keys of the file, then the caller's); the ``approval`` variant is chosen under
  the agent's one predicate (``BaseAgent._hitl_active``), never from an option.
- The step ceiling of the run (``graph_step_ceiling``): the base ``max_iterations * 3`` is below
  what a healthy graph costs, so graph mode has its own rule, below.

Interface contract:

- ``is_graph_pattern(envelope) -> bool``: pure, never raises.
- ``graph_step_ceiling(max_iterations, steps_per_iteration=None) -> (ceiling, formula)``: ``ceiling =
  steps_per_iteration * max_iterations + GRAPH_STEP_MARGIN``, where ``steps_per_iteration`` is the document's
  ``run.step_budget`` (plan 791517ca, D-001 D6: for a graph pattern the field is the STEPS PER ITERATION, the
  loop turn of that document at its dearest, never a total) and defaults to ``GRAPH_STEPS_PER_ITERATION`` (8),
  the value of the shipped react and reflexion. ``GRAPH_STEPS_PER_ITERATION`` (8) is the engine steps of the dearest
  think turn of the two shipped graphs (a reflexion turn that runs a tool, evaluates, reflects and
  remembers; a react tool turn costs 6), ``GRAPH_STEP_MARGIN`` (16) covers the start, the conclusion, the
  stall branch and a denied call. The tool count is NOT an input: one call state serves every tool. The ceiling is a net under a graph that does not
  stop, never the stop of a healthy one (a forced stop is the graph's own ``max_iterations`` rule, long
  before it); ``test_graph_mode_agent.py`` measures the worst row of both documents against it. ``ceiling >= 1``.
- ``graph_api_kwargs(agent) -> dict``: ``{"tools": registry, "approver": hitl}`` for the entries the agent
  has; for a file that records tool results (``pattern_tools.records_results``) ``tools`` is a
  ``ShownResults`` view of the agent's registry (a ``roles=`` catalog holding that same registry is
  copied with the view in its place: the engine takes one tool source); for a pattern that wraps a host
  callable (``pattern_callables``) or applies a private primitive (``pattern_primitives``) ``tools`` is a NEW
  registry of those alone, built per ``API``,
  bounded by the host's ``handler_timeout``
  (``pattern_callables.tool_timeout``); for a file that applies the built-in ``debate_position`` it holds
  that primitive (``pattern_callables.with_position_tool``). A ``roles=`` catalog with tools is copied with the
  private registry in their place (the engine takes one tool source). ``AgentError`` when the caller put ``tools`` or ``approver`` into the API keywords (the agent's own
  value would silently beat, or be beaten by, the caller's: a swapped approver is a security hole).
- ``graph_fsm(agent, task, initial_context) -> dict``: the FSM of one run.
- ``cut_observations(api, conversation_id)``: each recorded observation longer than
  ``Defaults.MAX_OBSERVATION_LENGTH`` is cut with ``smart_truncate``, as ``record_tool_step`` cuts a
  whole entry (a graph builds the entry by an expression, which cannot cut), and only the last
  ``Defaults.MAX_OBSERVATIONS`` entries are kept. In the ``recorded`` state a
  ``call_result.value`` text over ``_SHOWN_VALUE_MAX`` characters is then dropped from the record, whose
  text is already in the observation: the record shows in the prompt. Called before each step of a run
  that records tool results; writes nothing when nothing is over a limit.
- ``refusal_keeper(api, conversation_id) -> Callable[[], None]``: called before each step of a run with
  an approver. A ``refused_actions`` entry is dropped when the call it records (same tool, same argument
  values) runs, and a refused repeat of a call that already ran keeps none. An entry names key names only,
  so it stays while another call of the same names was refused and never ran. It reads the states
  ``tool_ran`` and ``call_failed`` of the shipped graphs; a run of the pattern without ``PatternAgent``
  keeps every entry. No grant and no ask is read or written.
- ``graph_run_output_keys(envelope) -> frozenset[str]``: the keys the graph writes for itself: the
  document's ``handler_only_keys``, the ``call_result`` record and what a private primitive writes. A caller's ``initial_context`` may
  not seed them (dropped with a WARNING by ``strip_caller_context``, as ``BaseAgent`` drops
  ``_run_output_keys``): a forged ``call_result`` would stand for a tool result nobody ran, a forged
  ``forced_stop_reason`` or ``refused_actions`` would write into the verdict and the closing prompt.
- ``carry_cut_off(api, conversation_id, step)`` and ``carried_cut_off(api, conversation_id) -> dict``: a graph
  answers in ``conclude`` and then takes one or two SILENT steps to its terminal state, and the engine clears
  the cut-off record at the start of every turn, so the last turn of a graph run never carries the cut of the
  reply. The before-step hook calls ``carry_cut_off`` first: when the state the previous step ended in is a
  speaking one, its record (possibly empty) is copied under ``CARRIED_CUT_OFF``; step 1 resets it. The run
  loop reads it back with ``carried_cut_off`` when its last turn has no record, so a cut reply is judged
  as any agent run judges it (any cut of the last speaking turn), never an earlier turn's.
- ``refuse_unsupported(agent)``: ``AgentError`` for an ``approver`` keyword or a ``RoleCatalog`` with
  tools on a graph that applies ``debate_position``, and for what a graph run has no form for: a host callable
  (``callables=``) that is neither wrapped as a tool (``pattern_callables``: ``evaluation_fn`` of a pattern
  that names it in ``requires.callables``), read by an applied private primitive (``worker_factory``), nor declared by a bound run hook (``run_hooks.hooks.HOOK_CALLABLES``: ``memory`` for the two
  memory hooks; ``ReflexionAgent(evaluation_fn=)`` is refused
  (D-002 of plan b6b24aef: a graph holds no callable, the evaluate state is the model's own).
  The run hooks of the document (``body.run.hooks``) are NOT refused any more (plan 791517ca step 2, D1):
  ``PatternAgent.run`` is their one seam, so ``before_run``, ``after_run`` and ``on_iteration`` run
  around the standard run, with the write guard of
  ``PatternAgent._hook_write`` and V7 (a model-origin document binds none) unchanged. The agent's own text
  variables (``PatternAgent._text_variables``) fill the instantiation, merged after ``tool_names``.
  A template that declares the ``without_tools`` variant is built with no tool (``pattern_tools.tool_options``);
  one that does not keeps refusing an empty registry.
  Structured output is NOT refused: ``config.output_schema`` reaches the run as the response format of the
  context (``BaseAgent._init_context``) and its field names as the derived option
  ``schema_field_names`` that a template reads into ``conclude`` (``graph_fsm`` passes the schema).
  A react-style template twins ``use_classification`` as the ``classification`` option (a variant);
  a run with no tools is refused at construction (``_require_tools``) unless the template declares the
  ``without_tools`` variant (D-001 of plan 791517ca); react and reflexion declare none (D-013 of plan b6b24aef).
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, cast

from fsm_llm.agents.base import caller_prompt_keys, pattern_run_output_keys
from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.pattern_callables import (
    applies_position_tool,
    callable_registry,
    check_wrapped,
    tool_timeout,
    with_position_tool,
    wrapped_callables,
)
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.agents.pattern_primitives import (
    applied_primitives,
    primitive_callables,
    primitive_registry,
    primitive_writes,
)
from fsm_llm.agents.pattern_tools import ShownResults, records_results
from fsm_llm.agents.run_hooks.hooks import hook_callables
from fsm_llm.agents.tools import has_tools, refuse_execute_without_gated
from fsm_llm.core.definitions import (
    CONTEXT_KEY_CUT_OFF,
    DEFAULT_CALL_RESULT_KEY,
    AgentError,
)
from fsm_llm.core.definitions.executable import PatternEnvelope
from fsm_llm.core.definitions.expand import is_template
from fsm_llm.tools import smart_truncate

if TYPE_CHECKING:
    from .pattern_agent import PatternAgent

__all__ = [
    "CARRIED_CUT_OFF",
    "GRAPH_STEPS_PER_ITERATION",
    "GRAPH_STEP_MARGIN",
    "carry_cut_off",
    "carried_cut_off",
    "cut_observations",
    "graph_api_kwargs",
    "graph_fsm",
    "graph_run_output_keys",
    "graph_step_ceiling",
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
_CALL_RECORD = "call_result"
# the shipped graphs record in `recorded`; a user copy of an earlier file has the other two
_RECORDED_STATES = ("recorded", "recorded_ok", "recorded_failed")
_SHOWN_VALUE_MAX = 200


def is_graph_pattern(envelope: PatternEnvelope) -> bool:
    """True for a pattern whose ``body.fsm`` is a template or applies a private primitive (graph
    mode)."""
    body = envelope.body
    return (
        isinstance(body.fsm, Mapping)
        # native_fc is no template: its tool schemas are option values, and the expander refuses
        # a ``$ref`` or ``{{`` inside one
        and (is_template(body.fsm) or bool(applied_primitives(envelope)))
    )


def graph_step_ceiling(
    max_iterations: int, steps_per_iteration: int | None = None
) -> tuple[int, str]:
    """The core step ceiling of a graph run with *max_iterations*, and its formula (see the module text).

    *steps_per_iteration* is the document's ``run.step_budget`` (``None``: ``GRAPH_STEPS_PER_ITERATION``).
    """
    if steps_per_iteration is None:
        per, name = GRAPH_STEPS_PER_ITERATION, "GRAPH_STEPS_PER_ITERATION"
    else:
        per, name = steps_per_iteration, "step_budget"
    return (
        per * max_iterations + GRAPH_STEP_MARGIN,
        f"max_iterations {max_iterations} x {name} {per} + GRAPH_STEP_MARGIN {GRAPH_STEP_MARGIN}",
    )


def graph_api_kwargs(agent: PatternAgent) -> dict[str, Any]:
    """The ``tools`` and ``approver`` a graph run hands to its ``API`` (see the module text)."""
    if clash := sorted({"tools", "approver"} & set(agent._api_kwargs)):
        raise AgentError(
            f"{type(agent).__name__} sets {clash} itself in a graph run: they cannot be "
            "given as keywords (pass tools= and hitl= to the agent)"
        )
    out: dict[str, Any] = {}
    if applied_primitives(agent.envelope):
        # the primitives' own registry; the agent's tools are what they run, never what is named
        out["tools"] = private = primitive_registry(
            agent,
            timeout_seconds=tool_timeout(agent._api_kwargs.get("handler_timeout")),
        )
        roles = agent._api_kwargs.get("roles")
        if getattr(roles, "tools", None) is not None:
            out["roles"] = catalog = copy.copy(roles)
            cast(Any, catalog).tools = private
    elif wrapped_callables(agent.envelope):
        # the wrappers' own registry, never the agent's: nothing else can name the tools
        wrappers = callable_registry(
            agent.envelope,
            agent._options,
            agent._callables,
            timeout_seconds=agent._api_kwargs.get("handler_timeout"),
        )
        if has_tools(wrappers):  # a chain with no gate wraps nothing
            out["tools"] = wrappers
    elif agent.tools is not None:
        out["tools"] = agent.tools
        if records_results(agent.envelope):
            out["tools"] = shown = ShownResults(agent.tools)
            roles = agent._api_kwargs.get("roles")
            if getattr(roles, "tools", None) is agent.tools:
                out["roles"] = catalog = copy.copy(roles)
                cast(Any, catalog).tools = shown
    if (tools := with_position_tool(agent.envelope, out.get("tools"))) is not None:
        out["tools"] = tools
    if agent.hitl is not None:
        out["approver"] = agent.hitl
    return out


def _refuse_beside_position_tool(agent: PatternAgent) -> None:
    """``AgentError`` for a host approver or catalog tools on a graph that brings its own tool."""
    # Said here, before the generic keyword refusal of `graph_api_kwargs` and the engine's
    # two-registries `ValueError`: both name `tools=` and `hitl=`, which such an agent refuses.
    if not applies_position_tool(agent.envelope):
        return
    remedies = []
    if "approver" in agent._api_kwargs:
        remedies.append("drop approver=")
    if getattr(agent._api_kwargs.get("roles"), "tools", None) is not None:
        remedies.append("give roles= a RoleCatalog without tools")
    if remedies:
        raise AgentError(
            f"{type(agent).__name__}: a debate runs no host tool and has no role: "
            + " and ".join(remedies)
        )


def refuse_unsupported(agent: PatternAgent) -> None:
    """Raise ``AgentError`` for what a graph run has no form for (see the module text)."""
    # The run hooks are not refused (plan 791517ca step 2, D1): they run in `PatternAgent.run` around the
    # standard run. What a graph still holds no form for is a host
    # object nobody declared: the one a bound hook reads (`memory`) is the exception.
    check_wrapped(agent.envelope, agent._options)
    _refuse_beside_position_tool(agent)
    primitives = applied_primitives(agent.envelope)
    if primitives and records_results(agent.envelope):
        raise AgentError(
            f"pattern {agent.envelope.id!r} applies {list(primitives)} and also "
            "calls the run's tools: a run has one or the other"
        )
    if primitives or wrapped_callables(agent.envelope):
        tool_timeout(agent._api_kwargs.get("handler_timeout"))
    allowed = (
        hook_callables(agent.envelope.body.run.hooks)
        | wrapped_callables(agent.envelope)
        | primitive_callables(agent.envelope)
    )
    if extra := sorted(str(n) for n in agent._callables if n not in allowed):
        removed = (
            "evaluation_fn was removed from the graph reflexion (the evaluate state is "
            "the model's own); "
            if "evaluation_fn" in extra
            else ""
        )
        raise AgentError(
            f"pattern {agent.envelope.id!r} runs as a graph and takes no host callables "
            f"(got {extra}) beyond the objects its run hooks read and the callable it wraps as "
            "a tool: a graph holds no callable. "
            f"{removed}unset callables= (and evaluation_fn=)"
        )


# DECISION plan-2026-12-08T081741-86494fb1/D-013
# `refused_actions` says an action "was not performed", so an entry must not outlive a run of that
# call (same tool, same argument values). The graph cannot judge this: it records key names only. Do
# NOT keep the calls in context to compare there (a second copy of the values), do NOT compare key
# names alone (other values are another call) and do NOT let this touch a grant or an ask.
def refusal_keeper(api: Any, conversation_id: str) -> Callable[[], None]:
    """The before-step upkeep of ``refused_actions`` for one conversation (see the module text)."""
    # (the entry prefix, a digest of the arguments) of each call; held here, never in context
    performed: set[tuple[str, str]] = set()
    refused: set[tuple[str, str]] = set()

    def keep() -> None:
        state = api.get_current_state(conversation_id)
        raw = api.fsm_manager.copy_raw_context_data(
            api.get_sub_conversation_id(conversation_id)
        )
        record = raw.get(_CALL_RECORD) if raw else None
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


def graph_run_output_keys(envelope: PatternEnvelope) -> frozenset[str]:
    """The keys a graph pattern writes for itself, which a caller's ``initial_context`` may not seed."""
    fsm = envelope.body.fsm
    keys = fsm.get("handler_only_keys") if isinstance(fsm, Mapping) else None
    named = {k for k in keys if isinstance(k, str)} if isinstance(keys, list) else set()
    return frozenset(
        {*named, DEFAULT_CALL_RESULT_KEY, CARRIED_CUT_OFF, *primitive_writes(envelope)}
    )


def carry_cut_off(api: Any, conversation_id: str, step: int) -> None:
    """Copy the cut-off record of a speaking previous step under ``CARRIED_CUT_OFF`` (see the module text)."""
    manager = api.fsm_manager
    raw = manager.copy_raw_context_data(api.get_sub_conversation_id(conversation_id))
    held = raw.get(CARRIED_CUT_OFF) if raw else None
    if step <= 1:
        if held:  # a forged or stale value of a previous run never reaches the verdict
            api.update_context(conversation_id, {CARRIED_CUT_OFF: {}})
        return
    state = api.fsm_definition.states.get(api.get_current_state(conversation_id))
    if state is None or not (state.response_instructions or state.say):
        return  # the previous step was silent: its (empty) record says nothing about the answer
    record = raw.get(CONTEXT_KEY_CUT_OFF) if raw else None
    record = dict(record) if isinstance(record, dict) else {}
    if record != (held or {}):
        api.update_context(conversation_id, {CARRIED_CUT_OFF: record})


def carried_cut_off(api: Any, conversation_id: str) -> dict[str, Any]:
    """The record ``carry_cut_off`` kept, or ``{}`` (never raises for a conversation that is gone)."""
    if conversation_id not in api.list_active_conversations():
        return {}
    raw = api.fsm_manager.copy_raw_context_data(
        api.get_sub_conversation_id(conversation_id)
    )
    record = raw.get(CARRIED_CUT_OFF) if raw else None
    return dict(record) if isinstance(record, dict) else {}


def cut_observations(api: Any, conversation_id: str) -> None:
    """Keep the recorded tool results within the limits of ``record_tool_step`` (see the module text)."""
    raw = api.fsm_manager.copy_raw_context_data(
        api.get_sub_conversation_id(conversation_id)
    )
    update: dict[str, Any] = {}
    entries = raw.get(ContextKeys.OBSERVATIONS) if raw else None
    if isinstance(entries, list):
        cut = [
            smart_truncate(entry, Defaults.MAX_OBSERVATION_LENGTH)
            if isinstance(entry, str)
            else entry
            for entry in entries[-Defaults.MAX_OBSERVATIONS :]
        ]
        if cut != entries:
            update[ContextKeys.OBSERVATIONS] = cut
    record = raw.get(_CALL_RECORD) if raw else None
    if isinstance(record, dict):
        value = record.get("value")
        # only in a recording state: before it the graph has not read the value yet
        if (
            isinstance(value, str)
            and len(value) > _SHOWN_VALUE_MAX
            and api.get_current_state(conversation_id) in _RECORDED_STATES
        ):
            update[_CALL_RECORD] = {k: v for k, v in record.items() if k != "value"}
    if update:
        api.update_context(conversation_id, update)


def _graph_options(agent: PatternAgent) -> dict[str, Any]:
    """The caller's resolved options plus the agent's own ``max_iterations`` and ``max_reflections``."""
    declared = agent.envelope.body.options_schema.properties
    options = dict(agent._options)
    # duplicate extra keys given by id are dropped here, as the classes drop them: the template
    # would refuse to expand them
    options.update(check_wrapped(agent.envelope, options))
    if "max_iterations" in declared:
        options["max_iterations"] = agent.config.max_iterations
    if "max_reflections" in declared:
        options.setdefault("max_reflections", Defaults.MAX_REFLECTIONS)
    return options


def graph_fsm(
    agent: PatternAgent, task: str, initial_context: dict[str, Any] | None
) -> dict[str, Any]:
    """The instantiated FSM of one graph run: ``pattern_fsm`` over the options the agent derives."""
    refuse_unsupported(agent)
    # The engine passes ``gated=True`` to the registry for a call the approver granted: a registry whose
    # ``execute`` cannot take it is refused here, before any model call (an old override failed deep in
    # the first approved call otherwise).
    # a private primitive calls `execute(call)` with no grant: nothing passes `gated=` to the registry
    if not applied_primitives(agent.envelope):
        refuse_execute_without_gated(agent.tools)
    envelope = agent.envelope
    variables: dict[str, str] = {}
    if "tool_names" in envelope.variables and agent.tools is not None:
        variables["tool_names"] = ", ".join(t.name for t in agent.tools.list_tools())
    # the agent's own texts (a pattern's system message, D-027 of plan a555dcfe), merged after
    variables.update(agent._text_variables() or {})
    hidden = graph_run_output_keys(envelope)
    if applied_primitives(envelope):
        # the pattern's own outputs stay out of the field prompt keys
        hidden |= pattern_run_output_keys(agent)
    return pattern_fsm(
        envelope,
        tools=agent.tools,
        task_description=task[: Defaults.MAX_TASK_PREVIEW_LENGTH],
        approval=agent._hitl_active,
        options=_graph_options(agent),
        output_schema=agent.config.output_schema,
        context_keys=caller_prompt_keys(initial_context, hidden),
        variables=variables,
    )
