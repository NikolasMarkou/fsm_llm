"""Private primitives: a handler-shaped function applied by one ``call`` state of a graph pattern.

A graph document holds no code. The private primitives are ``rewoo_execute`` (``rewoo_plan``),
``plan_execute_describe`` and ``plan_execute_check`` (``plan_execute_steps``), ``memory_recall`` and ``memory_remember``
(``auto_memory_steps``), ``orchestrator_delegate``
(``orchestrator_workers``), ``adapt_subtasks`` (``adapt_subtasks``), ``self_consistency_sample`` and
``self_consistency_vote`` (``self_consistency_steps``), ``parallel_react_record`` (``parallel_react_steps``) and ``native_fc_turn``, ``native_fc_forced`` and
``native_fc_repair`` (``native_fc_turns``). What a pattern did in a handler (read context keys, compute, write
context keys) it does as a TOOL that one ``call`` or ``parallel`` state applies after the turn committed
(``engine/api/primitive_run.py``, ``engine/api/parallel_run.py``). Such a tool is private: it lives in a registry of the run's own
``API`` and nowhere a model picks tools from. ``fsm_llm.tools.models.handler_tool`` builds each one.

Interface contract:

- ``applied_primitives(envelope) -> tuple[str, ...]``: the private primitives a ``call`` or ``parallel``
  state of the file names as a literal ``target`` (``()`` for every other file). Pure, never raises. None of them
  asks an approval, so ``Agent`` refuses a ``HumanInTheLoop`` for such a file, and none can name a
  tool of the agent's registry (the run's ``API`` gets the private one alone).
- ``with_private_steps_unasked(envelope, approver) -> approver``: the host's approver wrapped so that it is never asked
  about the private steps of a variant of *envelope* (``approver`` itself for another file or ``None``).
- ``runs_tools(names) -> bool``: whether one of those primitives runs the agent's tools, with NO approval
  path (``Agent`` then refuses a flagged tool). The delegation does not: it runs the host's callable.
- ``primitive_callables(envelope) -> frozenset[str]``: the ``callables=`` names their bodies read.
- ``plan_step_ceiling(max_iterations, max_replans) -> (ceiling, formula)``: the core step ceiling of a
  file that applies ``CHECK_TOOL``.
- ``primitive_writes(envelope) -> frozenset[str]``: the context keys those primitives write. They are
  run outputs a caller may not seed (the loader refuses them in ``handler_only_keys``, being ``returns``).
- ``memory_primitives(envelope)``, ``verify_primitives(envelope)``, ``step_primitives(envelope)`` -> ``tuple[str, ...]``:
  the two steps of the ``memory`` variant of a file that takes a store (``auto_memory_steps``), the step of the ``verify``
  variant of a file that takes a verifier (``verify_steps``) and both together; ``()`` for any other file. Not in
  ``applied_primitives``: they ask no approval and run no tool.
- ``step_result_keys(envelope) -> frozenset[str]``: the keys those steps write for themselves (the record of
  ``remember``, the record and the verdict of ``verify``); ``frozenset()`` for any other file.
- ``primitive_registry(agent, *, timeout_seconds=None, base=None) -> ToolRegistry``: a NEW registry of exactly
  those tools (the steps of a variant included), bound to the agent of one run, over a live view of the agent's own registry when a
  primitive is ``beside_tools`` (the file applies them in a ``parallel`` state: ``parallel_react``). ``AgentError``
  when a primitive needs the run's tools and the agent has none; ``NameCollisionError`` for an agent tool
  named like a private one.
- ``failed_critical_call(api, conversation_id, names, scope) -> Exception | None``: for a finished call of a
  CRITICAL primitive of *names* that did not end ``ok``, the error the run ends with: the one its body
  raised (kept in the attempt's scope) or an ``AgentError`` naming the target and the reason.
- ``drop_record_value(api, conversation_id, names, key="call_result")``: removes ``value`` from the record under *key*
  of a finished call of one of *names*. What the primitive returned is already in the context keys of
  ``returns``; the record would hold a second copy in the result's final context. For ``RECORD_TOOL``
  it also removes ``value`` from the ``parallel_result`` record of the batch the tool recorded: the
  observations hold those results cut to their cap, and a conclude reply would otherwise carry every
  result twice. Writes nothing else and nothing for another record.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

from fsm_llm.agents.adapt_subtasks import adapt_subtasks, sub_run
from fsm_llm.agents.auto_memory_steps import (
    MEMORY_CALLABLE,
    RECALL_TOOL,
    REMEMBER_RESULT_KEY,
    REMEMBER_TOOL,
    bind_recall,
    bind_remember,
    is_memory_file,
)
from fsm_llm.agents.constants import ContextKeys, Defaults, NativeFCContextKeys
from fsm_llm.agents.native_fc_turns import check_repair, run_forced, run_turn
from fsm_llm.agents.orchestrator_workers import delegate_to_workers
from fsm_llm.agents.outcome import pattern_run_output_keys, run_owned_keys
from fsm_llm.agents.parallel_react_steps import BATCH_STEPS, record_batch
from fsm_llm.agents.pattern_chain import raw_context
from fsm_llm.agents.plan_execute_steps import (
    PLAN_RUN,
    REPLANS,
    TRACE_LENGTH,
    StepTools,
    check_step,
    describe_step,
    make_result_checker,
)
from fsm_llm.agents.rewoo_plan import execute_plans
from fsm_llm.agents.run_guards import RUN_DEADLINE, RUN_SEED, run_holder
from fsm_llm.agents.self_consistency_steps import take_sample, tally
from fsm_llm.agents.tool_registries import OverlayToolRegistry
from fsm_llm.agents.tools import has_tools
from fsm_llm.agents.verify_steps import (
    VERIFICATION_KEY,
    VERIFY_RESULT_KEY,
    VERIFY_TOOL,
    bind_verify,
    is_verify_file,
)
from fsm_llm.core.definitions import (
    CONTEXT_KEY_CUT_OFF,
    DEFAULT_CALL_RESULT_KEY,
    AgentError,
)
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.core.definitions.limits import DEFAULT_PARALLEL_RESULT_KEY
from fsm_llm.core.names import NameCollisionError
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.tools import ToolRegistry, require_int_limit
from fsm_llm.tools.models import handler_tool

if TYPE_CHECKING:
    from .agent import Agent

__all__ = [
    "ADAPT_TOOL",
    "CHECK_TOOL",
    "DELEGATE_TOOL",
    "DESCRIBE_TOOL",
    "NATIVE_FORCED_TOOL",
    "NATIVE_REPAIR_TOOL",
    "NATIVE_TURN_TOOL",
    "PLAN_TOOL",
    "RECORD_TOOL",
    "SAMPLE_TOOL",
    "VOTE_TOOL",
    "applied_primitives",
    "drop_record_value",
    "failed_critical_call",
    "last_reply",
    "memory_primitives",
    "plan_step_ceiling",
    "primitive_callables",
    "primitive_registry",
    "primitive_writes",
    "runs_tools",
    "step_primitives",
    "step_result_keys",
    "verify_primitives",
    "with_private_steps_unasked",
]

#: The primitive ``patterns/rewoo.json`` applies: it runs the whole plan.
PLAN_TOOL = "rewoo_execute"
#: The primitives of ``patterns/plan_execute.json``: describe the step, run and check it.
DESCRIBE_TOOL = "plan_execute_describe"
CHECK_TOOL = "plan_execute_check"
#: The primitive of ``patterns/orchestrator.json``: every subtask of a round, through the host's workers.
DELEGATE_TOOL = "orchestrator_delegate"
#: The primitive of ``patterns/adapt.json``: every subtask of a decomposition, each a recursive run.
ADAPT_TOOL = "adapt_subtasks"
#: The primitives of ``patterns/self_consistency.json``: one sample (a branch of its fan-out) and the vote.
SAMPLE_TOOL = "self_consistency_sample"
VOTE_TOOL = "self_consistency_vote"
#: The primitive of ``patterns/parallel_react.json``: write down what a batch of tools returned.
RECORD_TOOL = "parallel_react_record"
#: The primitives of ``patterns/native_fc.json``: apply the reply of each of its three model turns.
NATIVE_TURN_TOOL = "native_fc_turn"
NATIVE_FORCED_TOOL = "native_fc_forced"
NATIVE_REPAIR_TOOL = "native_fc_repair"

#: Where the error a critical primitive's body raised is kept, in the attempt's scope.
_RAISED = "primitive_error"

_Body = Callable[[dict[str, Any]], dict[str, Any]]


class _Primitive(NamedTuple):
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    bind: Callable[[Any], _Body]
    description: str
    #: it runs the agent's tools
    runs_tools: bool = True
    #: the host objects (``callables=``) its body reads
    callables: tuple[str, ...] = ()
    #: a call of it that does not end ``ok`` ends the run with its error
    critical: bool = False
    #: the file applies the agent's own tools too (a ``parallel`` state): they join its registry
    beside_tools: bool = False


def _tools_of(agent: Agent, name: str) -> ToolRegistry:
    if agent.tools is None:
        raise AgentError(f"{name} needs the run's tools and the agent has none")
    return agent.tools


def _bind_plan(agent: Agent) -> _Body:
    return partial(execute_plans, tools=_tools_of(agent, PLAN_TOOL))


def _bind_check(agent: Agent) -> _Body:
    # 0 is a real setting (no replans); a negative cap is refused
    cap = require_int_limit(
        "max_replans",
        agent._options.get("max_replans", Defaults.MAX_REPLANS),
        minimum=0,
    )
    tools = agent.tools if has_tools(agent.tools) else None
    return partial(
        check_step,
        runner=StepTools(tools) if tools is not None else None,
        checker=make_result_checker(cap, toolless=tools is None),
    )


def _bind_delegate(agent: Agent) -> _Body:
    return partial(
        delegate_to_workers,
        worker_factory=agent._callables.get("worker_factory"),
        max_workers=require_int_limit(
            "max_workers",
            agent._options.get("max_workers", Defaults.MAX_WORKERS),
            minimum=1,
        ),
        holder=run_holder({} if agent._scope is None else agent._scope),
    )


def _bind_adapt(agent: Agent) -> _Body:
    return partial(
        adapt_subtasks,
        run_subtask=partial(sub_run, agent),
        max_depth=agent._options["max_depth"],
        holder=run_holder({} if agent._scope is None else agent._scope),
    )


def _bind_sample(agent: Agent) -> _Body:
    scope = {} if agent._scope is None else agent._scope
    return partial(
        take_sample,
        # the one API seam, without the graph's own tools and approver: a sample is a plain FSM run
        create_api=agent._create_api,
        seed=filter_caller_inputs(
            scope.get(RUN_SEED),
            side=InputSide.IN_PROCESS,
            source="self_consistency initial_context",
            owned=run_owned_keys(pattern_run_output_keys(agent)),
        ),
        deadline=scope.get(RUN_DEADLINE, math.inf),
        timeout_seconds=agent.config.timeout_seconds,
        holder=run_holder(scope),
    )


def _bind_vote(agent: Agent) -> _Body:
    return partial(tally, aggregate=agent._callables.get("aggregation_fn"))


def last_reply(api: Any) -> str:
    """The last reply of the run on *api*, read from its one conversation (``""`` when there is none)."""
    ids = api.list_active_conversations()
    if len(ids) != 1:
        return ""
    for exchange in reversed(api.get_conversation_history(ids[0])):
        if exchange.get("system"):
            return str(exchange["system"])
    return ""


def _parser(agent: Agent) -> Callable[[str], Any] | None:
    """The output schema parser of a run, ``None`` with no schema (no repair is then flagged)."""
    if agent.config.output_schema is None:
        return None
    return agent._callables.get("parse_structured")


def _bind_native_turn(agent: Agent) -> _Body:
    return partial(
        run_turn,
        tools=_tools_of(agent, NATIVE_TURN_TOOL),
        max_tool_turns=agent.config.max_iterations,
        force_final_tool=agent.config.force_final_tool,
        parse_structured=_parser(agent),
    )


_NATIVE = NativeFCContextKeys

_PRIMITIVES: Mapping[str, _Primitive] = {
    # The two steps of the memory variant of `react` (`auto_memory_steps`): they are NOT in `applied_primitives`
    # (the template of `react` holds no call to them, the variant does) but in `memory_primitives`, and
    # they ask no approval and run no tool, so a flagged tool of the same run keeps the approval path of
    # `react`. A failing store is a warning inside the body, never a failed call.
    RECALL_TOOL: _Primitive(
        reads=(ContextKeys.TASK,),
        writes=(ContextKeys.TASK,),
        bind=bind_recall,
        description="Put the memories relevant to the task before it.",
        runs_tools=False,
        callables=(MEMORY_CALLABLE,),
        beside_tools=True,
    ),
    REMEMBER_TOOL: _Primitive(
        reads=(
            ContextKeys.TASK,
            ContextKeys.FORCED_STOP_REASON,
            ContextKeys.MAX_ITERATIONS_REACHED,
        ),
        writes=(),
        bind=bind_remember,
        description="Store the task and the answer of the run in memory.",
        runs_tools=False,
        callables=(MEMORY_CALLABLE,),
        beside_tools=True,
    ),
    # The step of the verify variant of `react` (`verify_steps`): like the memory steps it is in `step_primitives`, not in
    # `applied_primitives`, asks no approval and runs no tool. The host's verifier runs inside it, bounded by the
    # tool timeout; the call target is a literal of the `verify` state and no tool a model selects can be named like it.
    VERIFY_TOOL: _Primitive(
        reads=(
            ContextKeys.TASK,
            ContextKeys.FORCED_STOP_REASON,
            ContextKeys.MAX_ITERATIONS_REACHED,
            "attempt",
        ),
        writes=(ContextKeys.TASK, "verdict"),
        bind=bind_verify,
        description="Check the answer of the run with the verifier of the host.",
        runs_tools=False,
        beside_tools=True,
    ),
    # DECISION plan-2026-12-08T223831-e2f26d0e/D-042
    # The tools of a batch are run by the engine (a `parallel` state), never by this body: it only writes
    # down the entries the state recorded. The agent's tools sit beside it in a LIVE VIEW of the agent's
    # registry (`beside_tools`, `OverlayToolRegistry`), never a copy (a copy drops the cache and retry
    # wrappers of D-043 (13)), so a model can name only the closed list of the option `tool_targets`; do
    # NOT run the tools here (a second dispatch path with its own pool), do NOT let the body read the model's
    # unfiltered `tool_calls` (a call to a name the run lacks is dropped by the graph) and do NOT mark it
    # `runs_tools=False` (a flagged tool has no approval path in a `parallel` state). The rules the handler
    # loop held live in `patterns/parallel_react.json` as data and are pinned by tests: the unconditional
    # `think -> select` fallback (D-002 of plan 3e4eb3e5), the conclude edge that needs evidence or a forced
    # stop (D-008 of plan c1d5bfbc), the unknown name that is a no-tool call (D-006 of plan bae35b90).
    # See decisions.md D-042.
    RECORD_TOOL: _Primitive(
        reads=(
            "batch",
            "batch_results",
            ContextKeys.OBSERVATIONS,
            "trace",
        ),
        writes=(
            ContextKeys.OBSERVATIONS,
            BATCH_STEPS,
            ContextKeys.OBSERVATION_COUNT,
            ContextKeys.TOOL_STATUS,
        ),
        bind=lambda agent: record_batch,
        description="Write down what a batch of tools returned.",
        beside_tools=True,
    ),
    NATIVE_TURN_TOOL: _Primitive(
        reads=(
            _NATIVE.MODEL_REPLY,
            _NATIVE.TRANSCRIPT,
            _NATIVE.TRACE,
            "turns",
            CONTEXT_KEY_CUT_OFF,
        ),
        writes=(
            _NATIVE.TRANSCRIPT,
            _NATIVE.FORCE_MESSAGES,
            _NATIVE.REPAIR_MESSAGES,
            _NATIVE.TRACE,
            _NATIVE.ANSWER,
            _NATIVE.LOOP_END,
            _NATIVE.FORCE_PENDING,
            _NATIVE.REPAIR_PENDING,
            _NATIVE.STOP,
            _NATIVE.CUT,
        ),
        bind=_bind_native_turn,
        description="Run the calls of the model's reply.",
        callables=("parse_structured",),
        critical=True,
    ),
    NATIVE_FORCED_TOOL: _Primitive(
        reads=(_NATIVE.FORCED_REPLY, _NATIVE.TRACE, CONTEXT_KEY_CUT_OFF),
        writes=(_NATIVE.TRACE, _NATIVE.FORCE_PENDING, _NATIVE.CUT),
        bind=lambda agent: partial(
            run_forced, tools=_tools_of(agent, NATIVE_FORCED_TOOL)
        ),
        description="Run the calls of the forced turn.",
        critical=True,
    ),
    NATIVE_REPAIR_TOOL: _Primitive(
        reads=(
            _NATIVE.REPAIR_REPLY,
            _NATIVE.ANSWER,
            _NATIVE.LOOP_END,
            CONTEXT_KEY_CUT_OFF,
        ),
        writes=(_NATIVE.ANSWER, _NATIVE.REPAIR_PENDING, _NATIVE.STOP, _NATIVE.CUT),
        bind=lambda agent: partial(check_repair, parse_structured=_parser(agent)),
        description="Check the repaired answer.",
        runs_tools=False,
        callables=("parse_structured",),
        critical=True,
    ),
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
    DESCRIBE_TOOL: _Primitive(
        reads=(
            ContextKeys.PLAN_STEPS,
            ContextKeys.CURRENT_STEP_INDEX,
            ContextKeys.ITERATION_COUNT,
        ),
        writes=(PLAN_RUN,),
        bind=lambda agent: describe_step,
        description="Describe the current step of the plan.",
    ),
    CHECK_TOOL: _Primitive(
        reads=(
            ContextKeys.TASK,
            ContextKeys.TOOL_NAME,
            ContextKeys.TOOL_INPUT,
            ContextKeys.SHOULD_TERMINATE,
            ContextKeys.MAX_ITERATIONS_REACHED,
            ContextKeys.FORCED_STOP_REASON,
            ContextKeys.PLAN_STEPS,
            ContextKeys.CURRENT_STEP_INDEX,
            ContextKeys.STEP_RESULTS,
            ContextKeys.STEP_RESULT,
            ContextKeys.OBSERVATIONS,
            ContextKeys.ITERATION_COUNT,
            TRACE_LENGTH,
            REPLANS,
        ),
        writes=(PLAN_RUN,),
        bind=_bind_check,
        description="Run and check the current step of the plan.",
    ),
    # DECISION plan-2026-12-08T081741-86494fb1/D-007
    # The whole delegation of a round is ONE tool call: the loop over the subtasks stays in Python, so one
    # `handler_timeout` bounds it and a run-ending error of a worker stops the next one. Do NOT split it
    # into a state per worker (step arithmetic over `max_workers`, and the error has no way out), do NOT
    # mark it as running the agent's tools (a flagged tool passed as `tools=` for the workers would be
    # refused) and do NOT keep the error holder on the agent (D-042 of plan 06a5ec0a). See decisions.md D-007.
    DELEGATE_TOOL: _Primitive(
        reads=(
            ContextKeys.SUBTASKS,
            ContextKeys.WORKER_RESULTS,
            ContextKeys.SKIPPED_SUBTASKS,
            ContextKeys.ITERATION_COUNT,
        ),
        writes=(
            ContextKeys.WORKER_RESULTS,
            ContextKeys.SKIPPED_SUBTASKS,
            ContextKeys.WORKER_DELEGATION,
        ),
        bind=_bind_delegate,
        description="Run the subtasks through the workers.",
        runs_tools=False,
        callables=("worker_factory",),
    ),
    # DECISION plan-2026-12-08T223831-e2f26d0e/D-020
    # The whole decomposition is ONE tool call, as the delegation above (D-007 of plan 86494fb1): the
    # recursion over the subtasks stays in Python, one `handler_timeout` bounds the round and a
    # run-ending error of a subtask stops the next one. Do NOT make it a graph recursion (a `pattern` is
    # never a frame, and JsonLogic cannot index a list by a context value), do NOT mark it as running the
    # agent's tools (ADaPT runs none) and do NOT read the sub-run's seed or clock from `self` (a shared
    # agent would race): both come from the attempt's scope (`RUN_SEED`, `RUN_DEADLINE`). See decisions.md D-020.
    ADAPT_TOOL: _Primitive(
        reads=(ContextKeys.SUBTASKS, ContextKeys.OPERATOR, ContextKeys.CURRENT_DEPTH),
        writes=(ContextKeys.SUBTASK_RESULTS,),
        bind=_bind_adapt,
        description="Run the subtasks of a decomposition, each one level down.",
        runs_tools=False,
    ),
    # DECISION plan-2026-12-08T223831-e2f26d0e/D-040
    # A sample is the greeting of ONE one-state FSM, run by a branch of the `parallel` state: it never runs
    # a turn (the outer conversation would be held for it), takes its seed and clock from the attempt's
    # scope as `adapt_subtasks` does (D-020), and the vote is a second, critical primitive so that "all
    # samples failed" and a failing `aggregation_fn` end the run as an `AgentError`. Do NOT make the sample
    # a graph (a branch of a parallel state is a tool) and do NOT give the sample's API the graph's tools.
    # See decisions.md D-040.
    SAMPLE_TOOL: _Primitive(
        reads=(ContextKeys.TASK, "temperature"),
        writes=("sample",),
        bind=_bind_sample,
        description="Take one sample of the task at a temperature.",
        runs_tools=False,
    ),
    VOTE_TOOL: _Primitive(
        reads=(ContextKeys.SAMPLE_ENTRIES,),
        writes=(
            ContextKeys.SAMPLES,
            ContextKeys.AGGREGATED_ANSWER,
            ContextKeys.CONFIDENCE,
            ContextKeys.ITERATION_COUNT,
            ContextKeys.ANSWER_TRUNCATED,
        ),
        bind=_bind_vote,
        description="Vote on the samples that came.",
        runs_tools=False,
        callables=("aggregation_fn",),
        critical=True,
    ),
}


# DECISION plan-2026-12-08T081741-86494fb1/D-006
# Do NOT replace this with a `agent.step_budget` of the file: a plan step is four graph steps and a replan
# four, and no `per * max_iterations + 16` both finishes every run the handler pattern finished and keeps
# `max_iterations` a bound on the tool calls of a small run. See decisions.md D-006.
def plan_step_ceiling(max_iterations: int, max_replans: int) -> tuple[int, str]:
    """The core step ceiling of a graph that applies ``CHECK_TOOL``, and its formula.

    ``max_iterations`` bounds the plan steps a run may take, about 1.5 per iteration: a plan step is
    four graph steps, a plan or replan four more. Never below what the handler pattern finished in
    ``3 * max_iterations`` steps, and at most one plan step above it for each replan allowed.
    """
    replans = max(0, min(max_replans, max_iterations - 1))
    return (
        6 * max_iterations + 2 + 2 * replans,
        f"6 x max_iterations {max_iterations} + 2 + 2 x {replans} replans",
    )


def _call_targets(state: Mapping[str, Any]) -> Iterator[str]:
    """The literal ``target`` of a ``call`` state and of the ``map`` and ``branches`` of a ``parallel`` state."""
    call = state.get("call")
    parallel = state.get("parallel")
    applications = [call] if isinstance(call, Mapping) else []
    if isinstance(parallel, Mapping):
        applications += [
            parallel["map"] if isinstance(parallel.get("map"), Mapping) else {},
            *(b for b in parallel.get("branches") or () if isinstance(b, Mapping)),
        ]
    for application in applications:
        if isinstance(target := application.get("target"), str):
            yield target


def applied_primitives(envelope: ExecutableEnvelope) -> tuple[str, ...]:
    """The private primitives the file applies (see the module text)."""
    body: Any = envelope.graph.fsm
    states = body.get("states") if isinstance(body, Mapping) else None
    if not isinstance(states, Mapping):
        return ()
    targets = {
        target
        for state in states.values()
        if isinstance(state, Mapping)
        for target in _call_targets(state)
    }
    return tuple(name for name in _PRIMITIVES if name in targets)


def memory_primitives(envelope: ExecutableEnvelope) -> tuple[str, ...]:
    """The two memory steps of a file that takes a store (``()`` for any other file): the ``recall`` and
    ``remember`` states of its ``memory`` variant apply them, so they are not in ``applied_primitives``
    (the template holds no call to them) and ask no approval."""
    return (RECALL_TOOL, REMEMBER_TOOL) if is_memory_file(envelope) else ()


def verify_primitives(envelope: ExecutableEnvelope) -> tuple[str, ...]:
    """The verify step of a file that takes a verifier (``()`` for any other file): the ``verify`` state of its ``verify``
    variant applies it, so it is not in ``applied_primitives`` and asks no approval."""
    return (VERIFY_TOOL,) if is_verify_file(envelope) else ()


def step_primitives(envelope: ExecutableEnvelope) -> tuple[str, ...]:
    """The private steps a variant of *envelope* adds (the memory steps and the verify step), none of them in
    ``applied_primitives``."""
    return (*memory_primitives(envelope), *verify_primitives(envelope))


class _AsksNothingOfThePrivateSteps:
    """The host's approver, never asked about a private step of the run (see ``with_private_steps_unasked``)."""

    def __init__(self, approver: Any, names: frozenset[str]) -> None:
        self._approver = approver
        self._names = names

    @property
    def has_approval_policy(self) -> bool:
        return bool(self._approver.has_approval_policy)

    @property
    def has_approval_callback(self) -> bool:
        return bool(self._approver.has_approval_callback)

    def requires_approval(self, call: Any, context: Any) -> bool:
        if call.tool_name in self._names:
            return False
        return bool(self._approver.requires_approval(call, context))

    def request_approval(self, call: Any, context: Any) -> Any:
        return self._approver.request_approval(call, context)


def with_private_steps_unasked(envelope: ExecutableEnvelope, approver: Any) -> Any:
    """*approver*, never asked about the private steps of *envelope* (``approver`` itself for any other file).

    An approver with a policy decides EVERY call a ``call`` state applies, flagged or not, so the policy would
    be shown ``memory_recall``, ``memory_remember`` and ``verify_answer`` and a human would be asked to approve a
    recall or a verification. The wrapper answers ``False`` to ``requires_approval`` for those names only and passes
    every other call on (a step of a variant that runs the agent's tools would be asked like any call). They can never stand for a tool a model names: ``primitive_registry`` refuses a host tool of
    the same name, and the tool a model selects is one of the closed list of the agent's own tools.
    """
    # DECISION plan-2026-12-12T001207-8c77cf9e/D-072
    # The approver is the approval boundary of the run: only a private step that runs none of the host's tools
    # is exempt. Do NOT exempt a step with `runs_tools`, and do NOT widen the set to an applied primitive or
    # to a name a model selects. See decisions.md D-072.
    names = frozenset(
        n for n in step_primitives(envelope) if not _PRIMITIVES[n].runs_tools
    )
    if approver is None or not names:
        return approver
    return _AsksNothingOfThePrivateSteps(approver, names)


def step_result_keys(envelope: ExecutableEnvelope) -> frozenset[str]:
    """The keys the private steps of a variant write for themselves (the record of ``remember``, and the record and
    the verdict of ``verify``): run outputs a caller may not seed, ``frozenset()`` for a file with no such step."""
    return frozenset(
        ({REMEMBER_RESULT_KEY} if memory_primitives(envelope) else set())
        | (
            {VERIFY_RESULT_KEY, VERIFICATION_KEY}
            if verify_primitives(envelope)
            else set()
        )
    )


def runs_tools(names: Sequence[str]) -> bool:
    """Whether one of the private primitives *names* runs the agent's tools."""
    return any(_PRIMITIVES[name].runs_tools for name in names)


def primitive_callables(envelope: ExecutableEnvelope) -> frozenset[str]:
    """The ``callables=`` names the private primitives of the file read (the steps of a variant included)."""
    return frozenset(
        key
        for name in (*applied_primitives(envelope), *step_primitives(envelope))
        for key in _PRIMITIVES[name].callables
    )


def primitive_writes(envelope: ExecutableEnvelope) -> frozenset[str]:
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
    agent: Agent,
    *,
    timeout_seconds: float | None = None,
    base: ToolRegistry | None = None,
) -> ToolRegistry:
    """A new registry of the private primitives of *agent*'s file (see the module text).

    *base* is the registry a file that applies its primitives beside the agent's tools hands to its ``API``
    (default: the agent's own ``tools``); a run with the steps of a variant passes the one it already built
    (``ShownResults`` over the tools), so the tools keep what they showed.
    """
    names = (*applied_primitives(agent.envelope), *step_primitives(agent.envelope))
    tools = agent.tools if base is None else base
    # the agent's own tools stay on the agent's registry (a live view: a cache or a retry keeps its
    # behaviour, a tool's flag is read where it runs); the primitives are registered beside them
    registry: ToolRegistry = ToolRegistry()
    if tools is not None and any(_PRIMITIVES[n].beside_tools for n in names):
        # the view answers its own names (the private ones) first, so a tool of the host named like
        # a private one must be refused here: it would be hidden behind the private tool, never
        # reached (D-052)
        if taken := sorted(n for n in names if n in tools):
            raise NameCollisionError(
                f"the tool name {taken[0]!r} of the agent is taken by a private tool of the pattern"
            )
        registry = OverlayToolRegistry(tools)
    for name in names:
        primitive = _PRIMITIVES[name]
        body = primitive.bind(agent)
        if primitive.critical and agent._scope is not None:
            body = _keeping_error(body, agent._scope)
        registry.register(
            handler_tool(
                name,
                body,
                reads=primitive.reads,
                writes=primitive.writes,
                description=primitive.description,
                timeout_seconds=timeout_seconds,
            )
        )
    return registry


def _keeping_error(body: _Body, scope: dict[str, Any]) -> _Body:
    """*body*, with what it raises kept in the attempt's *scope* (a tool never raises)."""

    def run(context: dict[str, Any]) -> dict[str, Any]:
        try:
            return body(context)
        except Exception as error:
            scope[_RAISED] = error
            raise

    return run


def _record(
    api: Any,
    conversation_id: str,
    names: Sequence[str],
    key: str = DEFAULT_CALL_RESULT_KEY,
) -> dict[str, Any] | None:
    """The record under *key* (``call_result``) of a call of one of *names*, else ``None``."""
    record = raw_context(api, conversation_id).get(key)
    return (
        record if isinstance(record, dict) and record.get("target") in names else None
    )


def failed_critical_call(
    api: Any,
    conversation_id: str,
    names: Sequence[str],
    scope: Mapping[str, Any] | None,
) -> Exception | None:
    """The error of a critical private call that did not end ``ok`` (see the module text)."""
    critical = [name for name in names if _PRIMITIVES[name].critical]
    record = _record(api, conversation_id, critical)
    if record is None or record.get("status") not in ("failed", "aborted"):
        return None
    raised: Exception | None = (scope or {}).get(_RAISED)
    return raised or AgentError(
        f"the step {record['target']!r} failed ({record.get('reason')})"
    )


def drop_record_value(
    api: Any,
    conversation_id: str,
    names: Sequence[str],
    key: str = DEFAULT_CALL_RESULT_KEY,
) -> None:
    """Remove the returned value from the record (under *key*) of a private call (see the module text)."""
    record = _record(api, conversation_id, names, key)
    if record is None:
        return
    update: dict[str, Any] = {}
    if "value" in record:
        update[key] = {k: v for k, v in record.items() if k != "value"}
    if RECORD_TOOL in names:
        batch = raw_context(api, conversation_id).get(DEFAULT_PARALLEL_RESULT_KEY)
        if isinstance(batch, dict) and "value" in batch:
            update[DEFAULT_PARALLEL_RESULT_KEY] = {
                k: v for k, v in batch.items() if k != "value"
            }
    if update:
        api.update_context(conversation_id, update)
