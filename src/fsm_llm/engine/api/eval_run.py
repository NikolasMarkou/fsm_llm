"""The ``eval`` part of ``settle``: a graph that is a value, pushed as a frame behind the gate.

A ``call`` state with ``eval`` decides like any call (Pass 1 writes a ``running`` frame request,
``engine/kinds/call.py``). ``settle`` hands that request to this module after the commit: here the
value is read from the PARENT's own definition and context, judged by the one gate
(``core.verify.eval_gate``), pushed with its bound and, at the end, popped with the declared
``returns``.

Interface contract (``api`` is an ``API``, ``root_id`` its root conversation id; private to
``engine/api``):

- ``push_eval(api, root_id, frames, state, config, data, record, greetings, push, charge,
  refuse) -> bool``: applies the request at the top frame. Always ``True`` (a child was pushed or
  a FINAL record was written). In this order: a frame whose own bound is lost ends the call
  ``failed/run_lost``; a nesting over ``MAX_EVAL_DEPTH`` ends it ``failed/depth_refused``; a missing
  input ``failed/inputs_missing``; a record that already holds another ``graph_digest``
  ``failed/run_lost``; a value of a ``synthesize`` run state that the target resolver does not
  admit (``admits_graph_value``) ``failed/run_lost``; a graph the gate refuses ``failed/unknown_target`` (a name off the
  allow-list) or ``failed/push_failed`` (anything else), with the closed refusal codes under
  ``findings``; a spent ``max_runs`` ``failed/budget_spent``. Otherwise the digest is written into
  the record and the loaded graph is pushed with the declared inputs, the ambient role of the
  call state and an ``EvalScope``. ``push``, ``charge`` and ``refuse`` are ``call_push``'s own
  push body, run-ledger charge and refusal writer.
- ``popped_eval(api, top, parent, state, config, record, parent_data, *, ended, spent) -> dict``:
  what the pop of an evaluated frame merges into the parent: the outcome of an ordinary frame plus
  the digest, or ``failed/run_lost`` and nothing else when the value in the parent's context no
  longer has the recorded digest.
- ``lost_frame(api, conversation_id) -> bool``: whether the frame is bound by a lost scope.
- ``bind_pushed(api, parent_id) -> str | None``: the id of a frame ``API.push_fsm`` is about to
  start on top of *parent_id*, already bound to the parent's evaluated-graph scope and ambient
  role, before the child's first state runs; ``None`` (nothing bound) when the parent has
  neither. ``unbind_pushed(api, child_id)`` drops both for a push that failed.
- ``restore_scope(api, root_id, child_id)``: re-derive the bound of a frame a restore rebuilt, from
  the call state below it, or hand on the bound of the frame below it. Called for every rebuilt
  frame, bottom up. A frame the value does not prove is marked lost. Never leaves a frame above an
  evaluating call state unbound.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Collection, Mapping
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import CONTEXT_KEY_VISITS, DEFAULT_MAX_STACK_DEPTH
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    CallStateConfig,
    FSMDefinition,
    FSMError,
    State,
    fsm_id_of,
)
from fsm_llm.core.definitions.arrival import visit_overlay
from fsm_llm.core.definitions.limits import (
    DEFAULT_EVAL_MAX_STEPS,
    MAX_EVAL_DEPTH,
    SYNTHESIZE_ORIGIN,
)
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.engine.kinds.call_inputs import call_inputs
from fsm_llm.engine.kinds.call_records import final_record, is_running_in_mode
from fsm_llm.engine.kinds.frames import PushPlan
from fsm_llm.engine.kinds.primitives import primitive_or_none
from fsm_llm.engine.kinds.targets import TARGET_MODE_FRAME, EvalScope, tighter
from fsm_llm.engine.roles import AmbientRole
from fsm_llm.logging import logger

from .pop_outcome import _outcome
from .role_frames import ambient_below, ambient_for_call

if TYPE_CHECKING:
    from fsm_llm.core.verify.eval_gate import GraphValue

    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = [
    "bind_pushed",
    "lost_frame",
    "popped_eval",
    "push_eval",
    "restore_scope",
    "unbind_pushed",
]

#: The record key of the digest of the graph value a call evaluated.
GRAPH_DIGEST = "graph_digest"


def lost_frame(api: _ApiSurface, conversation_id: str) -> bool:
    """Whether the frame *conversation_id* is bound by a scope a restore could not prove."""
    bound = api.fsm_manager._eval_scopes.get(conversation_id)
    return bound is not None and bound.lost


# DECISION plan-2026-12-16T004830-b437dce8/D-014
# A frame the HOST pushes on top of an evaluated frame (or of a role frame) takes the same bound
# live that a resume derives for it (`restore_scope`, `restore_ambient`). Do NOT start such a child
# unbound: it would resolve every tool the host offers, and a restart would change what it may do.
def bind_pushed(api: _ApiSurface, parent_id: str) -> str | None:
    """The bound id of a frame pushed on top of *parent_id* (see the module docstring)."""
    outer = api.fsm_manager._eval_scopes.get(parent_id)
    ambient = ambient_below(api, parent_id)
    if outer is None and ambient is None:
        return None
    child_id = str(uuid.uuid4())
    if outer is not None:
        api.fsm_manager._eval_scopes[child_id] = outer.inherited()
    if ambient is not None:
        api.fsm_manager._ambient[child_id] = ambient
    return child_id


def unbind_pushed(api: _ApiSurface, child_id: str) -> None:
    """Drop what ``bind_pushed`` bound to *child_id* (a push that failed)."""
    api.fsm_manager._eval_scopes.pop(child_id, None)
    api.fsm_manager._ambient.pop(child_id, None)


def _read(config: CallStateConfig, data: Mapping[str, Any]) -> GraphValue | str:
    """The graph value of the call as it reads NOW from *data*, or the refusal code."""
    # lazy: the gate is a lazy core module, nothing at `import fsm_llm` loads it
    from fsm_llm.core.verify.eval_gate import read_graph_value

    assert config.eval is not None
    working = dict(data)
    working[CONTEXT_KEY_VISITS] = visit_overlay(data)
    try:
        value = evaluate_logic(config.eval.graph, working)
    except (
        Exception
    ):  # the evaluator's own bound, a bad operand, a value it cannot walk
        return "not-a-graph"
    return read_graph_value(value)


# DECISION plan-2026-12-16T004830-b437dce8/D-034
# The run state of a `synthesize` form evaluates a PUBLIC context value, and an approval was given
# for one graph. Whether this value may run is asked of the resolver that served the compile: it
# holds what it issued and whether its policy needs an approval. Do NOT decide it from a key, a
# record or the value itself (a handler or `update_context` writes all three), and do NOT treat a
# resolver that cannot answer as a yes. See decisions.md D-034.
def _admitted(
    api: _ApiSurface,
    state: State,
    config: CallStateConfig,
    data: Mapping[str, Any],
    digest: str,
) -> bool:
    """Whether the value with *digest* may run in *state*: always for a state a definition wrote,
    and for the run state of a ``synthesize`` form when the resolver admits it."""
    if state.origin != SYNTHESIZE_ORIGIN:
        return True
    admits = getattr(api._targets, "admits_graph_value", None)
    return callable(admits) and admits(config.result_key, data, digest) is True


def _spoken_as(definition: FSMDefinition, parent: FSMDefinition) -> FSMDefinition:
    """The evaluated graph as it is pushed: with the persona of the frame that evaluates it (a
    graph value may not name a persona, so the host's is the only one there can be)."""
    if parent.persona is None:
        return definition
    return definition.model_copy(update={"persona": parent.persona})


def _offered(api: _ApiSurface, conversation_id: str, name: str) -> bool:
    """Whether the frame *conversation_id* itself resolves *name*, as a frame or as a tool."""
    resolver, tools = api.fsm_manager._scope_for(conversation_id)
    try:
        if (
            resolver is not None
            and resolver.resolve_target(name, conversation_id=conversation_id)
            is not None
        ):
            return True
        return (
            primitive_or_none(resolver, tools, name, conversation_id=conversation_id)
            is not None
        )
    except Exception:  # a resolver that fails offers nothing
        return False


def _effective_allow(
    api: _ApiSurface,
    parent_id: str,
    declared: Collection[str],
    ambient: AmbientRole | None,
    outer: EvalScope | None,
) -> frozenset[str]:
    """The names a graph may use: what the state declares, within the tools of the ambient role,
    within the allow-list of the graph around it and within what the host offers the parent
    frame. Every step only removes names."""
    names = set(declared)
    if ambient is not None and ambient.tools is not None:
        names &= ambient.tools
    if outer is not None:
        names &= outer.allow
    return frozenset(name for name in names if _offered(api, parent_id, name))


async def push_eval(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    config: CallStateConfig,
    data: Mapping[str, Any],
    record: Mapping[str, Any],
    greetings: list[str],
    push: Callable[..., Awaitable[bool]],
    charge: Callable[[_ApiSurface], bool],
    refuse: Callable[..., Awaitable[None]],
) -> bool:
    """Judge and push the graph value of the call request at the top of the stack."""
    from fsm_llm.core.verify.eval_gate import EVAL_OFF_LIST, judge_eval_graph

    assert config.eval is not None
    top = frames[-1]
    recorded = record.get(GRAPH_DIGEST)
    proof: dict[str, Any] = {}

    async def end(reason: Reason, codes: Collection[str] = ()) -> bool:
        extra = dict(proof)
        if codes:  # closed codes only: never a value, never a name the graph wrote
            extra["findings"] = list(codes)
            logger.warning(
                f"Call state {state.id!r}: the graph value was refused ({', '.join(codes)})"
            )
        if reason is Reason.BUDGET_SPENT:
            extra["shared_budget"] = "runs"
        await refuse(api, root_id, state.id, config, reason, None, None, extra)
        return True

    outer = api.fsm_manager._eval_scopes.get(top.conversation_id)
    if outer is not None and outer.lost:
        return await end(Reason.RUN_LOST)
    depth = (0 if outer is None else outer.depth) + 1
    if depth > MAX_EVAL_DEPTH:
        return await end(Reason.DEPTH_REFUSED)
    inputs = call_inputs(config, data, copy_values=True)
    if inputs is None:
        return await end(Reason.INPUTS_MISSING)
    value = _read(config, data)
    # a request that was pushed before (a snapshot restored in the middle) runs the SAME graph
    # or none
    if recorded is not None and (isinstance(value, str) or value.digest != recorded):
        return await end(Reason.RUN_LOST)
    if isinstance(value, str):
        return await end(Reason.PUSH_FAILED, (value,))
    proof[GRAPH_DIGEST] = value.digest
    if not _admitted(api, state, config, data, value.digest):
        logger.warning(
            f"Call state {state.id!r}: the graph value is not the procedure that was obtained"
        )
        return await end(Reason.RUN_LOST)
    try:
        ambient = ambient_for_call(api, top.conversation_id, top.fsm_definition, state)
    except (FSMError, ValueError) as error:
        logger.warning(
            f"State '{state.id}' wears a role its frame cannot take: "
            f"{type(error).__name__}: {error}"
        )
        return await end(Reason.PUSH_FAILED)
    allow = _effective_allow(
        api, top.conversation_id, config.eval.allow, ambient, outer
    )
    verdict = judge_eval_graph(value, allow=allow, inputs=config.input_names)
    if verdict.definition is None:
        off_list = EVAL_OFF_LIST in verdict.codes
        return await end(
            Reason.UNKNOWN_TARGET if off_list else Reason.PUSH_FAILED, verdict.codes
        )
    plan = PushPlan(
        _spoken_as(verdict.definition, top.fsm_definition),
        inputs,
        config.max_steps or DEFAULT_EVAL_MAX_STEPS,
        tighter(config.max_seconds, None if ambient is None else ambient.max_seconds),
        outputs=tuple(config.returns.values()),
        declared_inputs=config.input_names,
    )
    # a push the depth bound of the stack refuses charges nothing: `push` writes that refusal
    if len(frames) < DEFAULT_MAX_STACK_DEPTH and not charge(api):
        return await end(Reason.BUDGET_SPENT)
    marked = {**record, GRAPH_DIGEST: value.digest}
    if recorded is None:
        api.update_context(root_id, {config.result_key: marked})

    async def refused(reason: Reason) -> None:
        await end(reason)

    return await push(
        api,
        root_id,
        frames,
        state,
        marked,
        plan,
        None,
        refused,
        greetings,
        ambient=ambient,
        bound=EvalScope(allow, depth, value.digest),
    )


def popped_eval(
    api: _ApiSurface,
    top: FSMStackFrame,
    parent: FSMStackFrame,
    state: State,
    config: CallStateConfig,
    record: Any,
    parent_data: dict[str, Any],
    *,
    ended: bool,
    spent: str | None,
) -> dict[str, Any]:
    """What the pop of an evaluated frame merges into its parent (see the module docstring)."""
    digest = record.get(GRAPH_DIGEST) if isinstance(record, dict) else None
    bound = api.fsm_manager._eval_scopes.get(top.conversation_id)
    value = _read(config, parent_data)
    proven = (
        bound is not None
        and not bound.lost
        and not isinstance(value, str)
        and bound.digest == digest == value.digest
    )
    if not proven:
        merged = {
            config.result_key: final_record(
                state.id, Status.FAILED, Reason.RUN_LOST, None, None, None
            )
        }
    else:
        merged = _outcome(
            api,
            top,
            state.id,
            config,
            None,
            parent_data,
            ended=ended,
            parent_definition=parent.fsm_definition,
            evaluated=True,
        )
    merged[config.result_key][GRAPH_DIGEST] = digest
    return merged


# DECISION plan-2026-12-16T004830-b437dce8/D-014
# The bound of an evaluated frame is derived again at a restore, from the call state BELOW the
# frame and the value in that frame's restored context, and compared with the digest on the record
# and with the frame's own `fsm_id`. Do NOT read the allow-list or the depth from the record or the
# log (they would choose their own bound), do NOT leave a frame above an evaluating call state
# without a scope when anything cannot be read (an unbound frame resolves everything the host
# offers), and do NOT re-run a frame the value no longer proves: it is lost and popped. See
# decisions.md D-014.
def restore_scope(api: _ApiSurface, root_id: str, child_id: str) -> None:
    """Re-derive the bound of the rebuilt frame *child_id* (see the module docstring)."""
    with api._stack_lock:
        stack = list(api.conversation_stacks.get(root_id) or ())
    ids = [frame.conversation_id for frame in stack]
    if child_id not in ids or ids.index(child_id) == 0:
        return
    index = ids.index(child_id)
    child, parent = stack[index], stack[index - 1]
    scopes = api.fsm_manager._eval_scopes
    outer = scopes.get(parent.conversation_id)
    peek = api.fsm_manager.peek_turn(parent.conversation_id)
    state = None if peek is None else parent.fsm_definition.states.get(peek[0])
    config = state.call if state is not None and kind_of(state).name == "call" else None
    if state is None or config is None or config.eval is None:
        if outer is not None:
            scopes[child_id] = outer.inherited()
        return
    depth = (0 if outer is None else outer.depth) + 1
    lost = EvalScope(frozenset(), depth, lost=True)
    scopes[child_id] = lost  # bound before anything below can fail
    data = api.fsm_manager.copy_raw_context_data(parent.conversation_id) or {}
    record = data.get(config.result_key)
    if not is_running_in_mode(record, state.id, TARGET_MODE_FRAME):
        return
    value = _read(config, data)
    if (
        isinstance(value, str)
        or value.digest != record.get(GRAPH_DIGEST)
        or depth > MAX_EVAL_DEPTH
        or (outer is not None and outer.lost)
    ):
        return
    from fsm_llm.core.verify.eval_gate import judge_eval_graph

    ambient = ambient_for_call(
        api, parent.conversation_id, parent.fsm_definition, state
    )
    allow = _effective_allow(
        api, parent.conversation_id, config.eval.allow, ambient, outer
    )
    verdict = judge_eval_graph(value, allow=allow, inputs=config.input_names)
    if verdict.definition is None:
        return
    if fsm_id_of(_spoken_as(verdict.definition, parent.fsm_definition)) != child.fsm_id:
        return
    scopes[child_id] = EvalScope(allow, depth, value.digest)
