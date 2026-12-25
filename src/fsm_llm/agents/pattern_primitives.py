"""Private primitives: tools of the shape ``f(context) -> updates`` applied by the ``call`` states of a pattern.

A graph document holds no code. What a pattern cannot express as a graph it does as a
TOOL that one ``call`` or ``parallel`` state applies after the turn committed. Such a
tool is private: it lives in a new registry of the run's own ``API`` and nowhere a
model picks tools from.

None of the primitives in ``applied_primitives`` asks an approval. The steps of a
variant (memory, verify) are in ``step_primitives`` instead.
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
from fsm_llm.agents.native_fc_turns import (
    check_repair,
    read_calls,
    record_forced,
    record_turn,
)
from fsm_llm.agents.orchestrator_workers import delegate_to_workers
from fsm_llm.agents.outcome import run_owned_keys
from fsm_llm.agents.parallel_react_steps import BATCH_STEPS, record_batch
from fsm_llm.agents.plan_execute_steps import (
    PLAN_RUN,
    REPLANS,
    TRACE_LENGTH,
    StepTools,
    check_step,
    describe_step,
    make_result_checker,
    pick_tool,
)
from fsm_llm.agents.rewoo_plan import next_step
from fsm_llm.agents.run_guards import RunScope, scope_of
from fsm_llm.agents.self_consistency_steps import take_sample, tally
from fsm_llm.agents.tool_registries import OverlayToolRegistry
from fsm_llm.agents.tools import fitted_input, has_tools
from fsm_llm.agents.verify_steps import (
    VERIFICATION_KEY,
    VERIFY_RESULT_KEY,
    VERIFY_TOOL,
    bind_verify,
    is_verify_file,
)
from fsm_llm.core.definitions import (
    CONTEXT_KEY_CUT_OFF,
    AgentError,
)
from fsm_llm.core.definitions.executable import ExecutableEnvelope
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
    "DISPATCHING_STEPS",
    "NATIVE_CALLS_TOOL",
    "NATIVE_FORCED_TOOL",
    "NATIVE_REPAIR_TOOL",
    "NATIVE_TURN_TOOL",
    "PICK_TOOL",
    "PLAN_TOOL",
    "RECORD_TOOL",
    "SAMPLE_TOOL",
    "VOTE_TOOL",
    "applied_primitives",
    "applies_tools",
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

#: The primitive ``patterns/rewoo.json`` applies between two tool calls of a plan.
PLAN_TOOL = "rewoo_next"
#: The primitives of ``patterns/plan_execute.json``: describe the step, ready its call, check it.
DESCRIBE_TOOL = "plan_execute_describe"
PICK_TOOL = "plan_execute_pick"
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
#: The primitives of ``patterns/native_fc.json``: read the calls of a reply, then write down each of
#: its three model turns.
NATIVE_CALLS_TOOL = "native_fc_calls"
NATIVE_TURN_TOOL = "native_fc_turn"
NATIVE_FORCED_TOOL = "native_fc_forced"
NATIVE_REPAIR_TOOL = "native_fc_repair"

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
    #: its body runs the agent's tools (or the host's workers) by itself: a role's ``tools`` and
    #: ``approval`` cannot see inside it, so a frame bounds the whole step (``agents.frames``)
    dispatches: bool = False


def _tools_of(agent: Agent, name: str) -> ToolRegistry:
    if agent.tools is None:
        raise AgentError(f"{name} needs the run's tools and the agent has none")
    return agent.tools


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
        holder=scope_of(agent).holder,
    )


def _bind_adapt(agent: Agent) -> _Body:
    return partial(
        adapt_subtasks,
        run_subtask=partial(sub_run, agent),
        max_depth=agent._options["max_depth"],
        holder=scope_of(agent).holder,
    )


def _bind_sample(agent: Agent) -> _Body:
    scope = scope_of(agent)
    return partial(
        take_sample,
        # the one API seam, without the graph's own tools and approver: a sample is a plain FSM run
        create_api=agent._create_api,
        seed=filter_caller_inputs(
            scope.seed,
            side=InputSide.IN_PROCESS,
            source="self_consistency initial_context",
            owned=run_owned_keys(agent._run_output_keys),
        ),
        deadline=math.inf if scope.deadline is None else scope.deadline,
        timeout_seconds=agent.config.timeout_seconds,
        holder=scope.holder,
    )


def _bind_vote(agent: Agent) -> _Body:
    return partial(tally, aggregate=agent._callables.get("aggregation_fn"))


def last_reply(api: Any) -> str:
    """The last reply of the run on *api*, ``""`` when it has not one conversation."""
    ids = api.list_active_conversations()
    if len(ids) != 1:
        return ""
    for exchange in reversed(api.get_conversation_history(ids[0])):
        if exchange.get("system"):
            return str(exchange["system"])
    return ""


def _parser(agent: Agent) -> Callable[[str], Any] | None:
    """The output schema parser of a run, ``None`` with no schema."""
    if agent.config.output_schema is None:
        return None
    return agent._callables.get("parse_structured")


def _bind_native_turn(agent: Agent) -> _Body:
    return partial(
        record_turn,
        max_tool_turns=agent.config.max_iterations,
        force_final_tool=agent.config.force_final_tool,
        parse_structured=_parser(agent),
    )


def _fitting(agent: Agent) -> Callable[[str, Any], dict[str, Any]]:
    """What makes the argument object of a call from the tool's name and the model's input."""
    return partial(fitted_input, agent.tools)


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
    # The engine runs the tools of a batch (a `parallel` state) and this body only records the entries: never run tools here, read the model's raw `tool_calls` or set `runs_tools=False`.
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
    NATIVE_CALLS_TOOL: _Primitive(
        reads=("reply",),
        writes=(_NATIVE.CALLS,),
        bind=lambda agent: partial(read_calls, fit=_fitting(agent)),
        description="Read the tool calls of a reply.",
        critical=True,
        beside_tools=True,
    ),
    NATIVE_TURN_TOOL: _Primitive(
        reads=(
            _NATIVE.MODEL_REPLY,
            _NATIVE.CALLS,
            _NATIVE.RESULTS,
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
        description="Write down the calls of the model's turn, or end the loop.",
        callables=("parse_structured",),
        critical=True,
        beside_tools=True,
    ),
    NATIVE_FORCED_TOOL: _Primitive(
        reads=(
            _NATIVE.FORCED_REPLY,
            _NATIVE.CALLS,
            _NATIVE.RESULTS,
            _NATIVE.TRACE,
            CONTEXT_KEY_CUT_OFF,
        ),
        writes=(_NATIVE.TRACE, _NATIVE.FORCE_PENDING, _NATIVE.CUT),
        bind=lambda agent: record_forced,
        description="Write down the calls of the forced turn.",
        critical=True,
        beside_tools=True,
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
        reads=(
            ContextKeys.PLAN_BLUEPRINT,
            ContextKeys.EVIDENCE,
            ContextKeys.EVIDENCE_STATUS,
            ContextKeys.REWOO_TRACE,
            ContextKeys.ACT_RESULT,
            "turn",
        ),
        writes=(
            ContextKeys.EVIDENCE,
            ContextKeys.EVIDENCE_STATUS,
            ContextKeys.REWOO_TRACE,
            ContextKeys.TOOL_NAME,
            ContextKeys.TOOL_INPUT,
            ContextKeys.PLAN_PENDING,
        ),
        bind=lambda agent: partial(next_step, fit=_fitting(agent)),
        description="Write down the last step of the plan and prepare the next.",
        beside_tools=True,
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
        beside_tools=True,
    ),
    PICK_TOOL: _Primitive(
        reads=(
            ContextKeys.TASK,
            ContextKeys.TOOL_NAME,
            ContextKeys.TOOL_INPUT,
            ContextKeys.MAX_ITERATIONS_REACHED,
        ),
        writes=(ContextKeys.TOOL_INPUT, ContextKeys.PLAN_PENDING),
        # a run with no tool takes the variant that has no state for this step
        bind=lambda agent: partial(
            pick_tool, tools=ToolRegistry() if agent.tools is None else agent.tools
        ),
        description="Ready the tool call of the current step.",
        beside_tools=True,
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
            ContextKeys.PLAN_PENDING,
            ContextKeys.ACT_RESULT,
            TRACE_LENGTH,
            REPLANS,
        ),
        writes=(PLAN_RUN,),
        bind=_bind_check,
        description="Check and record the current step of the plan.",
        beside_tools=True,
    ),
    # A whole delegation round is ONE tool call with the worker loop in Python: never a state per worker, never marked as running the agent's tools, no error holder on the agent.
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
        dispatches=True,
    ),
    # The whole decomposition is ONE tool call with the recursion in Python: never a graph recursion, never marked as running the agent's tools, seed and clock from the attempt's scope.
    ADAPT_TOOL: _Primitive(
        reads=(ContextKeys.SUBTASKS, ContextKeys.OPERATOR, ContextKeys.CURRENT_DEPTH),
        writes=(ContextKeys.SUBTASK_RESULTS,),
        bind=_bind_adapt,
        description="Run the subtasks of a decomposition, each one level down.",
        runs_tools=False,
    ),
    # A sample is the greeting of ONE one-state FSM run by a `parallel` branch, and the vote is a second primitive: never make the sample a graph or give its API the graph's tools.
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
    ),
}

#: The private primitives that dispatch (``_Primitive.dispatches``).
DISPATCHING_STEPS = frozenset(n for n, p in _PRIMITIVES.items() if p.dispatches)


# Never replace this with an `agent.step_budget` of the file: a plan step is eight graph steps and a replan four, and no per-iteration formula bounds both the run and its tool calls.
def plan_step_ceiling(max_iterations: int, max_replans: int) -> tuple[int, str]:
    """The core step ceiling of a graph that applies ``CHECK_TOOL``, and its formula."""
    replans = max(0, min(max_replans, max_iterations - 1))
    return (
        10 * max_iterations + 2 + 4 * replans,
        f"10 x max_iterations {max_iterations} + 2 + 4 x {replans} replans",
    )


def _call_targets(state: Mapping[str, Any]) -> Iterator[str]:
    """The literal targets of a ``call`` state and of the branches of a ``parallel``."""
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
    """The private primitives a state of the file names as a literal ``target``."""
    body: Any = envelope.body.fsm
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
    """The two memory steps of a file that takes a store, ``()`` for any other file."""
    return (RECALL_TOOL, REMEMBER_TOOL) if is_memory_file(envelope) else ()


def verify_primitives(envelope: ExecutableEnvelope) -> tuple[str, ...]:
    """The verify step of a file that takes a verifier, ``()`` for any other file."""
    return (VERIFY_TOOL,) if is_verify_file(envelope) else ()


def step_primitives(envelope: ExecutableEnvelope) -> tuple[str, ...]:
    """The private steps a variant of *envelope* adds: memory and verify."""
    return (*memory_primitives(envelope), *verify_primitives(envelope))


class _AsksNothingOfThePrivateSteps:
    """The host's approver, never asked about a private step of the run."""

    def __init__(self, approver: Any, names: frozenset[str]) -> None:
        self._approver = approver
        self._names = names

    @property
    def has_approval_policy(self) -> bool:
        return bool(self._approver.has_approval_policy)

    @property
    def has_approval_callback(self) -> bool:
        return bool(self._approver.has_approval_callback)

    # Hand the host's answer on as given: the engine tells `False` from a forgotten `return`.
    def requires_approval(self, call: Any, context: Any) -> Any:
        if call.tool_name in self._names:
            return False
        return self._approver.requires_approval(call, context)

    def request_approval(self, call: Any, context: Any) -> Any:
        return self._approver.request_approval(call, context)


def with_private_steps_unasked(envelope: ExecutableEnvelope, approver: Any) -> Any:
    """*approver*, wrapped so it is never asked about the private steps of *envelope*.

    An approver with a policy decides EVERY call a ``call`` state applies, so without
    the wrapper a human would be asked to approve a recall or a verification. The
    wrapper answers ``False`` to ``requires_approval`` for those names only.
    """
    # The approver is the approval boundary of the run: only a private step that runs none of the host's tools is exempt, never one with `runs_tools` or a name a model selects.
    names = frozenset(
        n for n in step_primitives(envelope) if not _PRIMITIVES[n].runs_tools
    )
    if approver is None or not names:
        return approver
    return _AsksNothingOfThePrivateSteps(approver, names)


def step_result_keys(envelope: ExecutableEnvelope) -> frozenset[str]:
    """The keys the private steps of a variant write for themselves (run outputs)."""
    return frozenset(
        ({REMEMBER_RESULT_KEY} if memory_primitives(envelope) else set())
        | (
            {VERIFY_RESULT_KEY, VERIFICATION_KEY}
            if verify_primitives(envelope)
            else set()
        )
    )


def applies_tools(envelope: ExecutableEnvelope) -> bool:
    """True for a file whose own ``call`` or ``parallel`` states apply the agent's tools.

    Such a file takes them as an option: ``tools`` or the closed list ``tool_targets``.
    """
    return bool(
        {"tools", "tool_targets"} & set(envelope.body.options_schema.properties)
    )


def runs_tools(names: Sequence[str]) -> bool:
    """True when one of the private primitives *names* runs the agent's tools."""
    return any(_PRIMITIVES[name].runs_tools for name in names)


def primitive_callables(envelope: ExecutableEnvelope) -> frozenset[str]:
    """The ``callables=`` names the private primitives and steps of the file read."""
    return frozenset(
        key
        for name in (*applied_primitives(envelope), *step_primitives(envelope))
        for key in _PRIMITIVES[name].callables
    )


def primitive_writes(envelope: ExecutableEnvelope) -> frozenset[str]:
    """The context keys the private primitives of the file write.

    They are run outputs a caller may not seed.
    """
    return frozenset(
        key for name in applied_primitives(envelope) for key in _PRIMITIVES[name].writes
    )


# A private primitive goes into a NEW registry of one run's `API`: never on the agent's `tools`, never wrapped in `ShownResults`, and no approval path for a flagged tool here.
def primitive_registry(
    agent: Agent,
    *,
    timeout_seconds: float | None = None,
    base: Any = None,
) -> ToolRegistry:
    """A NEW registry of the private primitives and steps of *agent*'s file.

    ``AgentError`` when a primitive needs the run's tools and the agent has none;
    ``NameCollisionError`` for an agent tool named like a private one.
    """
    names = (*applied_primitives(agent.envelope), *step_primitives(agent.envelope))
    tools = agent.tools if base is None else base
    # the agent's own tools stay on the agent's registry (a live view: a cache or a retry keeps its
    # behaviour, a tool's flag is read where it runs); the primitives are registered beside them
    registry: ToolRegistry = ToolRegistry()
    if tools is not None and any(_PRIMITIVES[n].beside_tools for n in names):
        # the view answers its own names (the private ones) first, so a tool of the host named like
        # a private one must be refused here: it would be hidden behind the private tool, never
        # reached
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


def _keeping_error(body: _Body, scope: RunScope) -> _Body:
    """*body*, with what it raises kept in the attempt's *scope*."""

    def run(context: dict[str, Any]) -> dict[str, Any]:
        try:
            return body(context)
        except Exception as error:
            scope.primitive_error = error
            raise

    return run
