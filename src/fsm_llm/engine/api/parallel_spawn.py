"""The run half of a ``parallel`` state: start its branches as runs and join their ends.

A branch that names a graph executable, or holds an inline ``graph``, is not applied in place: it
is a run of its own that the ``Runner`` hosts (the child host of ``call.spawn``, plan b437dce8
step 11; no second host and no frame pushed). ``settle_parallel`` (``parallel_run.py``) hands the
state here when any branch is a run; a state whose branches are all tools never comes here.

The record of the state while it works, in order:

1. ``{status: running, state, mode: parallel}``: decided in Pass 1 or on arrival.
2. plus ``handles``: one id per branch in branch order (``null`` for a branch that cannot start).
   Written BEFORE anything starts: a settle that died after it asks the Runner again with the same
   ids, which accepts the runs that exist, so a branch is started at most once per entry.
3. plus ``joined``: ``{"<index>": entry}``, the branches that have ended. From here the state
   WAITS: ``suspension_of`` answers ``awaiting_notice`` and every settle takes the queued
   ``call_done`` notices of source ``run`` whose correlation is one of the handles.
4. plus ``aggregating`` while the ``aggregate`` tool runs (never run twice: such a record ends
   ``failed/run_lost``).
5. the final record of the tool path (``parallel_run.conclude``) with ``handles``.

Interface contract (``api`` is an ``API``; module private to ``engine/api``):

- ``is_run_fan_out(api, top, record, config, data)``: whether the ``running`` record of a parallel
  state is applied here.
- ``settle_runs(api, root_id, frames, state, config, data) -> bool``: applies it; ``True`` when a
  record was written. A branch that cannot start is its own ``failed`` entry (``unknown_target``,
  ``inputs_missing``, ``push_failed``, or the Runner's refusal; a spent ``max_runs`` adds
  ``shared_budget: runs``) and the others run. The WHOLE state fails before anything starts for
  branches that mix tools and runs, a run whose API has no Runner or that sits in a pushed role
  frame (``push_failed``), and an ``aggregate`` that is no tool or needs an approval. Once the join
  is decided (``all``: every branch ended; ``any`` and a quorum: met, or no longer reachable) the
  branches still running are ``aborted/cancelled`` entries and, after the final record is written,
  their runs are DROPPED: a ``decision`` ``spawn_dropped`` names them in the parent's log and the
  Runner sets their cancel tokens. An entry holds the child's status, reason and declared outputs
  (the outputs as a run notice gives them: under the run-untrusted label).
- ``waiting_join(record, state_id) -> ChildJoin | None``: what a parallel state whose runs have
  started waits for; ``ChildJoin.takes(entry)`` is the one rule of which notice it takes.
- ``was_dropped(events, child)``: whether the events of a spawner name *child* as a dropped run
  (the ``Runner`` gives such a run no leg and owes it no ``call_done``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from fsm_llm.constants import new_spawned_handle
from fsm_llm.core.codes import MessageSource, Reason, Status
from fsm_llm.core.definitions import ParallelStateConfig, State
from fsm_llm.core.definitions.results import form_record
from fsm_llm.core.names import NameCollisionError
from fsm_llm.engine.kinds.call_inputs import call_inputs
from fsm_llm.engine.kinds.call_records import (
    branch_value_limit,
    chosen_target,
    fitted_value,
    is_running_in_mode,
)
from fsm_llm.engine.kinds.parallel import (
    PARALLEL_MODE,
    Branch,
    Plan,
    applications,
    has_run_branch,
    parallel_problem,
)
from fsm_llm.engine.kinds.primitives import primitive_or_none, tool_source
from fsm_llm.logging import logger
from fsm_llm.runtime import EventType

from .frames import approver_of
from .notice_payload import NOTICE_CALL_DONE, taken_payload
from .primitive_approval import cancelled, holds_run
from .primitive_run import STARTED, frame_is_top
from .spawn_run import handed_inputs, spawn_site

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = [
    "SPAWN_DROPPED",
    "ChildJoin",
    "is_run_fan_out",
    "settle_runs",
    "waiting_join",
    "was_dropped",
]

#: The keys a ``running`` record gains: the ids of the runs, then the branches that have ended.
_HANDLES = "handles"
_JOINED = "joined"
_AGGREGATING = "aggregating"
#: The ``kind`` of the ``decision`` a spawner logs for the runs its join no longer waits for.
SPAWN_DROPPED = "spawn_dropped"

_STATUSES = frozenset({Status.OK.value, Status.FAILED.value, Status.ABORTED.value})
_REASONS = frozenset(member.value for member in Reason)


@dataclass(frozen=True)
class ChildJoin:
    """What a fan-out of runs waits for: the ``call_done`` of each of its *handles*.

    It stands where a ``WaitStateConfig`` does in ``notices.awaited`` and ``notices.matches``
    (the ``Runner`` reads both), so it carries the same few names.
    """

    handles: tuple[str, ...]

    notice: ClassVar[str] = NOTICE_CALL_DONE
    notice_names: ClassVar[tuple[str, ...]] = (NOTICE_CALL_DONE,)
    is_multi: ClassVar[bool] = False
    correlation_key: ClassVar[None] = None

    def takes(self, entry: Mapping[str, Any]) -> bool:
        """True for a ``call_done`` of source ``run`` that is correlated with one of the runs:
        a user's notice of that name, and the end of another run, are never taken."""
        correlation = entry.get("correlation")
        return (
            entry.get("notice") == NOTICE_CALL_DONE
            and entry.get("source") is MessageSource.RUN
            and isinstance(correlation, str)
            and correlation in self.handles
        )


def waiting_join(record: Any, state_id: str) -> ChildJoin | None:
    """What *record* waits for, when it is the record of a fan-out whose runs have started."""
    if not is_running_in_mode(record, state_id, PARALLEL_MODE):
        return None
    handles = record.get(_HANDLES)
    if not isinstance(handles, list) or not isinstance(record.get(_JOINED), dict):
        return None
    return ChildJoin(tuple(h for h in handles if isinstance(h, str)))


def was_dropped(events: Iterable[Mapping[str, Any]], child: str) -> bool:
    """True when *events* (a spawner's log) hold a ``spawn_dropped`` decision naming *child*."""
    for event in events:
        if (
            event.get("type") == EventType.DECISION.value
            and event.get("kind") == SPAWN_DROPPED
        ):
            handles = event.get(_HANDLES)
            if isinstance(handles, list) and child in handles:
                return True
    return False


def is_run_fan_out(
    api: _ApiSurface,
    top: FSMStackFrame,
    record: Mapping[str, Any],
    config: ParallelStateConfig,
    data: Mapping[str, Any],
) -> bool:
    """Whether the running *record* of a parallel state is one of a fan-out of runs."""
    if _HANDLES in record:
        return True
    if record.get(STARTED) is not None:
        return False  # the marker of the tool path: it ends the state there
    resolver, _tools = api.fsm_manager._scope_for(top.conversation_id)
    return has_run_branch(config, data, resolver, top.conversation_id)


@dataclass(frozen=True)
class _RunBranch:
    """One branch derived from the definition and the context: what to ask the Runner for
    (``target`` is ``None`` for an inline graph), or the ``reason`` it cannot start."""

    target: str | None = None
    inputs: dict[str, Any] | None = None
    site: dict[str, Any] | None = None
    reason: Reason | None = None


def _entry(status: str, reason: str | None, value: Any = None) -> dict[str, Any]:
    return {"status": status, "reason": reason, "value": value}


def _refused(reason: Reason) -> dict[str, Any]:
    entry = _entry(Status.FAILED.value, reason.value)
    if reason is Reason.BUDGET_SPENT:
        entry["shared_budget"] = "runs"
    return entry


def _ended(payload: Any, limit: int) -> dict[str, Any]:
    """The entry of a run that ended, from the payload of its ``call_done``. A status that is
    none of a run's end is ``failed``; the outputs are cut to the branch's share of the cap."""
    body = payload if isinstance(payload, Mapping) else {}
    status, reason = body.get("status"), body.get("reason")
    value, cut = fitted_value(body.get("outputs"), limit)
    entry = _entry(
        status if status in _STATUSES else Status.FAILED.value,
        reason if reason in _REASONS else None,
        value,
    )
    if cut:
        entry["truncated"] = True
    return entry


def _plan(
    api: _ApiSurface,
    frames: list[FSMStackFrame],
    state: State,
    config: ParallelStateConfig,
    data: Mapping[str, Any],
) -> list[_RunBranch] | Reason:
    """Derive every branch from the parent's own definition and context, never from the record.
    A ``Reason`` refuses the whole state."""
    top = frames[-1]
    resolver, tools = api.fsm_manager._scope_for(top.conversation_id)
    problem = parallel_problem(config, data, None, runs=True)
    if problem is not None:
        return problem
    manager = api.fsm_manager
    if (
        len(frames) > 1 and manager._ambient.get(top.conversation_id)
    ) or top.conversation_id in manager._eval_scopes:
        logger.warning(
            f"Parallel state {state.id!r} starts runs from inside a role frame or an evaluated "
            "graph, which a spawned run cannot carry"
        )
        return Reason.PUSH_FAILED
    found: list[_RunBranch] = []
    for index, (application, view, chooser) in enumerate(applications(config, data)):
        graph = getattr(application, "graph", None)
        needed = graph is not None or getattr(application, "role", None) is not None
        if needed and len(frames) > 1:
            logger.warning(
                f"Parallel state {state.id!r}: a role or an inline graph is read from the root "
                "definition of a run, so it cannot start from a pushed frame"
            )
            found.append(_RunBranch(reason=Reason.PUSH_FAILED))
            continue
        target, resolved = None, None
        if graph is None:
            target = chosen_target(application, chooser)
            if target is None:
                found.append(_RunBranch(reason=Reason.UNKNOWN_TARGET))
                continue
            try:
                resolved = (
                    None
                    if resolver is None
                    else resolver.resolve_target(
                        target, conversation_id=top.conversation_id
                    )
                )
            except NameCollisionError:
                resolved = None
            if resolved is None:
                tool = primitive_or_none(
                    resolver, tools, target, conversation_id=top.conversation_id
                )
                if tool is not None:
                    logger.warning(
                        f"Parallel state {state.id!r} mixes the tool {target!r} with branches "
                        "that are runs: the branches of one state are all tools or all runs"
                    )
                    return Reason.PUSH_FAILED
                found.append(_RunBranch(reason=Reason.UNKNOWN_TARGET))
                continue
            if resolved.program is not None:
                found.append(_RunBranch(reason=Reason.PUSH_FAILED))
                continue
        inputs = call_inputs(application, view, copy_values=True)
        if inputs is None:
            found.append(_RunBranch(reason=Reason.INPUTS_MISSING))
            continue
        if resolved is not None and target is not None:
            inputs = handed_inputs(state.id, target, resolved, inputs)
        at = None if config.map is not None else index
        site = spawn_site(api, frames, state.id, branch=at, needed=needed)
        found.append(_RunBranch(target, inputs, site))
    return found


def _aggregate_plan(
    api: _ApiSurface, top: FSMStackFrame, config: ParallelStateConfig
) -> Plan | Reason | None:
    """The ``aggregate`` tool of the state resolved as the tool path resolves it, ``None`` with
    none, or the reason the state cannot run with it."""
    if config.aggregate is None:
        return None
    resolver, tools = api.fsm_manager._scope_for(top.conversation_id)
    source = tool_source(resolver, tools)
    found = (
        None
        if source is None
        else primitive_or_none(
            resolver, tools, config.aggregate, conversation_id=top.conversation_id
        )
    )
    if source is None or found is None:
        return Reason.UNKNOWN_TARGET
    plan = Plan(source, [], Branch(config.aggregate, found, None))
    from .parallel_run import (
        _needs_approval,  # here: `parallel_run` imports this module
    )

    if _needs_approval(approver_of(api, top.conversation_id), plan):
        return Reason.APPROVAL_REQUIRED  # the form never asks
    return plan


async def _launch(
    root_id: str,
    runner: Any,
    context: Any,
    plan: Sequence[_RunBranch],
    handles: Sequence[Any],
) -> dict[str, Any]:
    """Ask the Runner for every run of *plan* at once. Returns the entries of the branches that
    did not start, by index."""
    joined: dict[str, Any] = {}
    asked: list[int] = []
    requests: list[dict[str, Any]] = []
    for index, (branch, handle) in enumerate(zip(plan, handles, strict=True)):
        if branch.reason is not None or not isinstance(handle, str):
            joined[str(index)] = _refused(branch.reason or Reason.RUN_LOST)
            continue
        asked.append(index)
        requests.append(
            {
                "target": branch.target,
                "inputs": branch.inputs,
                "handle": handle,
                "site": branch.site,
            }
        )
    reasons = await runner.aspawn_all(root_id, requests, context=context)
    for index, reason in zip(asked, reasons, strict=True):
        if reason is not None:
            joined[str(index)] = _refused(reason)
    return joined


def _drop(
    api: _ApiSurface, root_id: str, frame: int, runner: Any, runs: list[str]
) -> None:
    """Let go of the *runs* a decided join no longer waits for: named in the parent's log (a
    restart then neither resumes them nor owes their ends), then cancelled at the Runner."""
    log = api._event_log
    if log is not None:
        try:
            log.append(
                root_id,
                EventType.DECISION,
                frame=frame,
                kind=SPAWN_DROPPED,
                handles=runs,
            )
        except Exception as error:
            logger.warning(
                f"run {root_id}: its dropped branches are not recorded ({type(error).__name__})"
            )
    drop = getattr(runner, "drop_runs", None)
    if callable(drop):
        drop(runs)


# DECISION plan-2026-12-16T004830-b437dce8/D-002
# A branch that is a run is a SPAWNED root run joined by this state. Do NOT push the branches as
# frames (the stack fold is depth-indexed and single-stack), do NOT host them here (the Runner is
# the one child host), do NOT mint a second handle for a record that has `handles` (a retry would
# start a second run), do NOT take a target, an input, a role or a graph from the record (derive
# them: `_plan`, and the Runner from the parent's definition), do NOT take a `call_done` that is
# not of source `run` or not correlated with a handle of the record, do NOT consume a notice
# before the record that holds its entry is written, and do NOT drop the losers before the final
# record is written (a death between the two would leave the state waiting for runs nobody
# resumes). See decisions.md D-002.
async def settle_runs(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    config: ParallelStateConfig,
    data: Mapping[str, Any],
) -> bool:
    """Apply the record of a fan-out of runs (see the module docstring)."""
    top, key = frames[-1], config.result_key
    record: dict[str, Any] = dict(data[key])
    context = getattr(api, "_context", None)
    runner = getattr(context, "runner", None)

    def write(values: Mapping[str, Any]) -> bool:
        if not frame_is_top(api, root_id, top, state.id):
            logger.warning(
                f"Parallel state {state.id!r}: the conversation moved on while its runs were "
                "handled; nothing is written"
            )
            return False
        api.update_context(root_id, dict(values))
        return True

    def end(reason: Reason) -> bool:
        return write({key: form_record(state.id, Status.FAILED, reason)})

    if not isinstance(record.get(_JOINED), dict):
        plan = _plan(api, frames, state, config, data)
        if isinstance(plan, Reason):
            return end(plan)
        aggregate = _aggregate_plan(api, top, config)
        if isinstance(aggregate, Reason):
            return end(aggregate)
        if runner is None:
            logger.warning(
                f"Parallel state {state.id!r} has branches that are runs but this run has no "
                "Runner: a spawned run needs a host that owns it (start the run through a Runner)"
            )
            return end(Reason.PUSH_FAILED)
        handles = record.get(_HANDLES)
        if handles is None:
            if cancelled(api):
                return False if holds_run(api) else end(Reason.CANCELLED)
            handles = [None if b.reason else new_spawned_handle() for b in plan]
            record[_HANDLES] = handles
            if not write({key: record}):
                return False
        if not isinstance(handles, list) or len(handles) != len(plan):
            return end(Reason.RUN_LOST)
        joined = await _launch(root_id, runner, context, plan, handles)
        record = {**record, _JOINED: joined}
        if not write({key: record}):
            return False
        await _join(api, root_id, frames, state, config, record, runner, write)
        return True
    return await _join(api, root_id, frames, state, config, record, runner, write)


async def _join(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    config: ParallelStateConfig,
    record: dict[str, Any],
    runner: Any,
    write: Any,
) -> bool:
    """Take the queued ends of the state's runs and, once the join is decided, write the final
    record. ``True`` when a record was written."""
    from .notices import _consume, matches  # here: `notices` imports this module
    from .parallel_run import conclude, run_aggregate

    top, key = frames[-1], config.result_key
    handles: list[Any] = list(record.get(_HANDLES) or ())
    joined: dict[str, Any] = dict(record[_JOINED])
    total = len(handles)
    wanted = ChildJoin(tuple(h for h in handles if isinstance(h, str)))
    with api._inbox_lock:
        queued = list(api._inbox.get(root_id) or ())
    taken = [e for e in queued if matches(e, wanted, {})]
    fresh = False
    for entry in taken:
        index = str(handles.index(entry["correlation"]))
        if index not in joined:
            joined[index] = _ended(taken_payload(entry), branch_value_limit(total))
            fresh = True

    def consume() -> None:
        _consume(api, root_id, frames, state, taken)
        taken.clear()

    pending = [index for index in range(total) if str(index) not in joined]
    ok = sum(entry.get("status") == Status.OK.value for entry in joined.values())
    needed = config.needed(total)
    if config.stops_early:
        decided = ok >= needed or ok + len(pending) < needed
    else:
        decided = not pending
    stopped = cancelled(api) and not decided
    if stopped and holds_run(api):
        return False  # a held leg leaves the state as it is (D-049)
    if not decided and not stopped:
        if fresh and not write({key: {**record, _JOINED: joined}}):
            return False
        consume()
        return fresh
    entries = [
        dict(
            joined.get(str(index))
            or _entry(Status.ABORTED.value, Reason.CANCELLED.value)
        )
        for index in range(total)
    ]
    aggregate: dict[str, Any] | None = None
    aggregated: tuple[Any] | None = None
    if config.aggregate is not None and not stopped:
        if record.get(_AGGREGATING) is not None:
            return bool(
                write({key: form_record(state.id, Status.FAILED, Reason.RUN_LOST)})
            )
        plan = _aggregate_plan(api, top, config)
        if not isinstance(plan, Plan):
            reason = plan or Reason.UNKNOWN_TARGET
            return bool(write({key: form_record(state.id, Status.FAILED, reason)}))
        # the marker, then the tool: a death in between ends the state `run_lost`
        if not write({key: {**record, _JOINED: joined, _AGGREGATING: True}}):
            return False
        consume()
        ran = await run_aggregate(
            api,
            root_id,
            plan,
            entries,
            lambda: not frame_is_top(api, root_id, top, state.id),
        )
        if ran is None:
            return False
        aggregate, aggregated = ran
    merged, final = conclude(
        state.id,
        config,
        entries,
        aggregate,
        aggregated,
        cancel=stopped,
        handles=handles,
    )
    if not write({**merged, key: final}):
        return False
    consume()
    losers = [handles[i] for i in pending if isinstance(handles[i], str)]
    if losers:
        _drop(api, root_id, len(frames) - 1, runner, losers)
    return True
