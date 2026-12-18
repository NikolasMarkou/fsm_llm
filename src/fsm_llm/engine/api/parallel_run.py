"""The parallel part of ``settle``: apply every branch of a ``parallel`` state after the turn.

A state whose branches are tools is applied here, in one settle. A state with a branch that is a
RUN (a graph target or an inline graph) is handed to ``parallel_spawn.py``, which starts the runs
and joins their ``call_done`` notices over several settles; it shares ``run_aggregate`` and
``conclude`` with this module.

The parallel executor (``engine/kinds/parallel.py``) DECIDES in Pass 1 or on arrival: it writes
a ``running`` record of ``mode: parallel`` as handler-only turn data, which rolls back with the
turn, and runs nothing. ``settle`` (``calls.py``) hands that record to this module after the
commit. No frame is pushed and nothing is popped.

Interface contract (``api`` is an ``API``, ``root_id`` its root conversation id):

- ``settle_parallel(api, root_id, frames, state, config, data) -> bool``: applies such a record
  at the top frame. ``True`` when it wrote a FINAL record; ``False`` when the frame was no
  longer the top of the stack or the state when the branches ended (nothing written). In this
  order:

  1. A ``running`` record of this state in another mode ends ``failed/unknown_target``: it is
     never waited for.
  2. A record that already carries ``started`` is one whose branches were started and whose end
     never landed (a cancel, a crash, a restore of a snapshot taken mid-run): the state ends
     ``failed/run_lost`` and NO branch is run again. The outcome of that run is unknown.
  3. Every branch is derived again from the PARENT's own definition and context
     (``branch_plan``), never from the record. A state-level problem ends the state with its
     reason. A flagged ``aggregate`` tool, or an approver with a policy beside an aggregate (it
     has no fixed call to ask about), ends it ``failed/approval_required`` before anything runs. Every other runnable tool branch is judged by ``review`` (the one
     approval gate, ``_judge_branches``): a denied or undecidable branch is its own entry. A branch
     that cannot run is its own ``failed`` entry and the others run.
  4. The run's cancel token set before the start ends the state ``failed/cancelled`` with no
     marker.
  5. The ``started`` marker is written (``SettleSite``: the record plus ``started: true``).
     There is no ``await`` between the marker and the start of the branches.
  6. The branches run through ``aoffload_all`` (``fsm_llm.aio``) with ``max_concurrency``, each
     one ``ToolSource.execute`` under the turn scope of the root (``event_scope``), so the tool
     seam writes ``tool/call`` and ``tool/result`` for each. The tool's own ``timeout_seconds``
     is the only bound. The cancel token is read before each branch starts: a branch that never
     started is ``failed/cancelled``. With a ``join`` of ``any`` or ``{"quorum": n}`` the same
     predicate also reads the ``JoinTally`` the branches report to: once the join is met no branch
     starts, and a branch that never started is ``aborted/cancelled`` (plan b437dce8 step 8). A
     branch that had started runs to its end and its entry is recorded as it came: a thread is
     never interrupted (the cancel hazard of ``aoffload``).
  7. When the frame is no longer the top of the stack or no longer in this state, nothing is
     written (a tool that pushed a frame or ended the conversation).
  8. With an ``aggregate`` tool (resolved with the branches: one that is no tool ends the state
     ``failed/unknown_target`` before anything runs, and it is a flagged tool or an approver with a
     policy that refuses the state as for a branch) the tool runs ONCE after the join, on one worker
     hop, with the whole list of entries as its one parameter ``entries``, unless the cancel token
     is set (then its entry is ``failed/cancelled``). It writes no second marker: the one
     ``started`` marker covers it, so a death during it ends ``run_lost`` and it never runs again.
  9. ONE ``update_context`` writes the final record and the declared ``returns``. The record
     holds ``value``, one entry ``{status, reason, value}`` per branch in order (``bounded_value``
     cuts the whole list: prompts show it), ``status`` ``ok`` only when the join is met (the
     default ``all``: every entry ``ok``; ``any``: one; a quorum: ``n``), else ``failed`` with reason
     ``branch_failed``, and, with an aggregate, ``aggregate``: its entry (its value cut for prompts).
     A failed aggregate on a met join gives the reason of the failed tool. The value of each entry is
     bounded BEFORE the join, and only when the whole list is over ``MAX_PRIMITIVE_RETURN_CHARS`` (a
     list that fits is returned byte for byte): each branch then has an equal share of the cap
     (``branch_value_limit``) and its value is cut to fit it (``fitted_value``), so the list always
     fits the cap and is always merged (D-049). A cut entry carries ``truncated: true`` and so
     does the final record (D-053): a cut value never reads as an unchanged ``ok``. ``returns`` maps
     a parent key to the output ``value`` (the WHOLE list of entries) or to ``aggregate`` and
     ``aggregate.<field>`` (the whole value of the aggregate tool, a key of it, only when it
     succeeded), and it is merged even when a branch failed, so the next state decides what a
     partial result is worth. A return that cannot be given (a ``null`` from an aggregate that
     succeeded included) ends the state ``failed/return_keys_missing``, as for a primitive call. The exception text of a tool never reaches the record.
- A ``CancelledError`` (or any ``BaseException``) while the branches run propagates and leaves
  the record ``running`` with the marker: the next entry ends it ``failed/run_lost``, running
  branches finish on their threads and a late result is dropped. A branch that raises a
  ``BaseException`` stops the branches that have not started and is re-raised after the join.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

from fsm_llm.aio import NOT_RUN, aoffload, aoffload_all
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMError, ParallelStateConfig, State
from fsm_llm.core.definitions.limits import PARALLEL_AGGREGATE_PARAMETER
from fsm_llm.core.definitions.results import form_record
from fsm_llm.engine.kinds.call_records import (
    MAX_PRIMITIVE_RETURN_CHARS,
    bounded_value,
    branch_entry,
    branch_value_limit,
    fitted_value,
    is_running_in_mode,
    is_running_unserved,
    within_return_cap,
)
from fsm_llm.engine.kinds.parallel import (
    PARALLEL_MODE,
    Branch,
    JoinTally,
    Plan,
    applications,
    branch_plan,
)
from fsm_llm.engine.kinds.primitives import needs_approval
from fsm_llm.logging import logger
from fsm_llm.runtime import to_jsonable

from .events import event_scope
from .frames import approver_of
from .parallel_spawn import is_run_fan_out, settle_runs
from .primitive_approval import BranchDerivation, cancelled, holds_run, review
from .primitive_run import (
    APPROVAL_AWAITED,
    AWAITING,
    STARTED,
    failure_reason,
    returned,
)
from .role_frames import ambient_for_role
from .settle_site import SettleSite

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = ["conclude", "run_aggregate", "settle_parallel"]


def _entry(
    branch: Branch, outcome: Any, limit: int, *, dropped: bool = False
) -> dict[str, Any]:
    """The ``{status, reason, value}`` entry of a branch; *outcome* is ``NOT_RUN`` for a branch
    that never started (``failed/cancelled``; ``aborted/cancelled`` when *dropped*: the join was
    met first); its value fits *limit* characters of JSON (``fitted_value``) and, when
    that cut it, the entry also carries ``truncated: true`` (an entry that was not cut has no
    such key)."""
    cut = False
    if branch.reason is not None:
        status, reason, value = Status.FAILED, branch.reason, None
    elif outcome is NOT_RUN:
        status = Status.ABORTED if dropped else Status.FAILED
        reason, value = Reason.CANCELLED, None
    elif outcome.success:
        status, reason = Status.OK, None
        value, cut = fitted_value(outcome.result, limit)
    else:
        status, reason, value = Status.FAILED, failure_reason(outcome), None
    return branch_entry(
        status, None if reason is None else reason.value, value, cut=cut
    )


def _entries(
    plan: Plan, outcomes: Sequence[Any], *, dropped: bool = False
) -> list[dict[str, Any]]:
    """One entry per branch of *plan* (*outcomes* holds one result per branch that could run, in
    order; *dropped*: a branch that never started lost to the join). The whole list first; when it
    is over the cap of a merged return, each value is cut to its equal share of the cap (D-049,
    D-053)."""
    for limit in (MAX_PRIMITIVE_RETURN_CHARS, branch_value_limit(len(plan.branches))):
        results = iter(outcomes)
        entries = [
            _entry(
                b,
                NOT_RUN if b.reason is not None else next(results),
                limit,
                dropped=dropped,
            )
            for b in plan.branches
        ]
        if within_return_cap(entries):
            break
    return entries


def _branch_roles(
    api: _ApiSurface,
    top: FSMStackFrame,
    state: State,
    config: ParallelStateConfig,
    data: Mapping[str, Any],
    plan: Plan,
) -> tuple[Plan, dict[int, tuple[Any, ...]]]:
    """Apply the role each TOOL branch wears, then return the plan and the role's approvers by
    branch index.

    A ``parallel`` branch may wear a role of the parent's table, with the fields of a ``call``
    state's role (gospel 2.10). For a branch that is a RUN the ``Runner`` reads the role from the
    spawner's definition; here, for a branch applied IN PLACE, the role narrows the name the
    branch may apply (off its ``tools``: ``unknown_target``) and its ``approval`` is asked in
    addition to the API's, exactly as for a ``call`` state to a tool (``settle_primitive``). A role
    that cannot be served marks that branch ``push_failed``; the other branches still run. The role
    is read from the parent's own definition, never a record.
    """
    apps = applications(config, data)
    branches = list(plan.branches)
    approvers: dict[int, tuple[Any, ...]] = {}
    for index, (branch, app) in enumerate(zip(branches, apps, strict=True)):
        application = app[0]
        role_name = getattr(application, "role", None)
        if role_name is None or branch.reason is not None or branch.target is None:
            continue
        try:
            ambient = ambient_for_role(
                api, top.conversation_id, top.fsm_definition, role_name
            )
        except (FSMError, ValueError) as error:
            logger.warning(
                f"Parallel state {state.id!r}: "
                f"branch role {role_name!r} cannot be served: "
                f"{type(error).__name__}: {error}"
            )
            branches[index] = replace(branch, inputs=None, reason=Reason.PUSH_FAILED)
            continue
        if ambient is None:
            continue
        if ambient.tools is not None and branch.target not in ambient.tools:
            branches[index] = replace(branch, inputs=None, reason=Reason.UNKNOWN_TARGET)
            continue
        if ambient.approvers:
            approvers[index] = ambient.approvers
    return Plan(plan.source, branches, plan.aggregate), approvers


# DECISION plan-2026-12-08T223831-e2f26d0e/D-031
# The branches of a `parallel` state run in `settle`, AFTER the turn committed, once, behind ONE
# durable `started` marker for the whole fan-out, and ONE final record follows. Do NOT run them in
# Pass 1 (a rolled back turn would keep the side effects), do NOT take a target, an input or an
# approval flag from the record (re-derive them: `branch_plan`), do NOT re-run a record that carries
# `started` (a restart leaves the outcome of every branch unknown), do NOT put an `await` between the
# marker and the start of the branches, do NOT catch `BaseException` here (a cancel leaves the record
# `running` and the next entry ends it `run_lost`), do NOT ask an approver for a branch (a flagged
# tool or an approver with a policy refuses the state: the grant of `primitive_approval.py` is bound
# to ONE call and a fan-out is not one), do NOT write when the frame is no longer the top of the
# stack, and do NOT add a thread pool or a second event path (`aoffload_all` is the one runner and
# the tool seam writes the events). See decisions.md D-031.
async def settle_parallel(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    config: ParallelStateConfig,
    data: Mapping[str, Any],
) -> bool:
    """Apply the parallel request at the top of the stack (see the module docstring)."""
    top = frames[-1]
    site = SettleSite(api, root_id, top, state.id, config.result_key)
    record: Any = data.get(config.result_key)
    if is_running_in_mode(record, state.id, PARALLEL_MODE) and is_run_fan_out(
        api, top, record, config, data
    ):
        return await settle_runs(api, root_id, frames, state, config, data)

    if not is_running_in_mode(record, state.id, PARALLEL_MODE):
        if is_running_unserved(record, state.id, PARALLEL_MODE):
            return site.fail(Reason.UNKNOWN_TARGET)  # a mode no one serves: never wait
        return False
    if record.get(STARTED) is not None:
        return site.fail(Reason.RUN_LOST)  # started, never ended: never run twice
    plan = branch_plan(
        config,
        data,
        *api.fsm_manager._scope_for(top.conversation_id),
        conversation_id=top.conversation_id,
    )
    if isinstance(plan, Reason):
        return site.fail(plan)
    if plan.aggregate is not None and _needs_approval(
        approver_of(api, top.conversation_id, [plan.aggregate.target]),
        Plan(plan.source, [], plan.aggregate),
    ):
        return site.fail(
            Reason.APPROVAL_REQUIRED
        )  # the aggregate has no fixed call to ask about
    plan, branch_roles = _branch_roles(api, top, state, config, data, plan)
    judged = await _judge_branches(
        api, root_id, top, state, config, record, data, plan, branch_roles
    )
    if judged is None:
        return False  # the world moved on during an ask, or an answer is pending
    if isinstance(judged, Reason):
        return site.fail(judged)
    plan, gated = judged
    # no marker: nothing started; a held leg leaves the state as it is (D-049)
    if cancelled(api):
        return False if holds_run(api) else site.fail(Reason.CANCELLED)

    from fsm_llm.tools import ToolCall  # lazy: `import fsm_llm` loads no tool layer

    calls: list[Callable[[], Any]] = [
        partial(
            plan.source.execute,
            ToolCall(tool_name=b.target, parameters=b.inputs),
            **({"gated": True} if i in gated else {}),
        )
        for i, b in enumerate(plan.branches)
        if b.target is not None and b.inputs is not None and b.reason is None
    ]
    join = JoinTally(config.needed(len(calls)) if config.stops_early else None)
    if (
        config.stops_early
    ):  # each branch reports its end, so a met join stops the launching
        calls = [_reporting(call, join) for call in calls]
    # the marker, then the branches: no await in between
    if not site.write_marker(record, **{STARTED: True}):
        return False
    with event_scope(api, root_id):
        outcomes = await aoffload_all(
            calls,
            limit=config.max_concurrency,
            cancelled=lambda: cancelled(api) or join.met,
        )

    def moved_on() -> bool:
        if site.is_top():
            return False
        logger.warning(
            f"Parallel state {state.id!r}: the conversation moved on while its branches "
            "ran; the result is not written"
        )
        return True

    if moved_on():
        return False

    entries = _entries(plan, outcomes, dropped=join.met)
    for branch, entry in zip(plan.branches, entries, strict=True):
        if entry["status"] != Status.OK.value:
            logger.warning(
                f"Parallel state {state.id!r}: branch {branch.target!r} failed "
                f"({entry['reason']})"
            )
    aggregate: dict[str, Any] | None = None
    aggregated: tuple[Any] | None = None  # the value of an aggregate that succeeded
    if plan.aggregate is not None:
        ran = await run_aggregate(api, root_id, plan, entries, moved_on)
        if ran is None:
            return False
        aggregate, aggregated = ran
    merged, final = conclude(state.id, config, entries, aggregate, aggregated)
    return site.write_final(final, merged)


async def _judge_branches(
    api: _ApiSurface,
    root_id: str,
    top: FSMStackFrame,
    state: State,
    config: ParallelStateConfig,
    record: Mapping[str, Any],
    data: Mapping[str, Any],
    plan: Plan,
    branch_roles: Mapping[int, tuple[Any, ...]],
) -> tuple[Plan, set[int]] | Reason | None:
    """Ask the approver about each runnable branch, one after another, through the one gate
    (``primitive_approval.review``): a branch the approver denies, or that nobody can decide, is
    its own ``failed`` entry and the others run. Returns the plan with those entries and the
    indexes of the branches an approver granted (they run with ``gated=True``); a reason when the
    whole state ends (a set cancel token); ``None`` when nothing may be written: the conversation
    moved on during an ask, or an answer is PENDING (the record waits with ``awaiting: "approval"``
    and no marker, and the next entry asks again, as for a ``call`` state)."""
    scope = api.fsm_manager._scope_for(top.conversation_id)

    def derive_for(index: int) -> Callable[[Mapping[str, Any]], tuple[Any, Any]]:
        def derive(fresh: Mapping[str, Any]) -> tuple[Any, Any]:
            again = branch_plan(
                config, fresh, *scope, conversation_id=top.conversation_id
            )
            if isinstance(again, Reason) or index >= len(again.branches):
                return None, None
            one = again.branches[index]
            return (one.target, one.inputs) if one.reason is None else (None, None)

        return derive

    branches = list(plan.branches)
    gated: set[int] = set()
    for index, branch in enumerate(branches):
        if branch.reason is not None or branch.target is None or branch.inputs is None:
            continue
        assert branch.primitive is not None
        verdict = await review(
            api,
            root_id,
            top,
            state,
            BranchDerivation(config.result_key, derive_for(index)),
            record,
            data,
            branch.target,
            needs_approval(plan.source, branch.target, branch.primitive),
            branch.inputs,
            extra=branch_roles.get(index, ()),
        )
        if verdict.stale:
            return None
        if verdict.awaiting:
            if record.get(AWAITING) != APPROVAL_AWAITED:
                SettleSite(api, root_id, top, state.id, config.result_key).write_marker(
                    record, **{AWAITING: APPROVAL_AWAITED}
                )
            return None
        if verdict.reason is Reason.CANCELLED:
            return verdict.reason
        if verdict.reason is not None:
            branches[index] = replace(branch, inputs=None, reason=verdict.reason)
        elif verdict.gated:
            gated.add(index)
    return Plan(plan.source, branches, plan.aggregate), gated


async def run_aggregate(
    api: _ApiSurface,
    root_id: str,
    plan: Plan,
    entries: list[dict[str, Any]],
    moved_on: Callable[[], bool],
) -> tuple[dict[str, Any], tuple[Any] | None] | None:
    """Run the ``aggregate`` tool of *plan* once over the joined *entries*.

    Contract: *plan* holds the resolved aggregate (``plan.aggregate`` set). Returns ``(entry,
    value)``: the ``{status, reason, value}`` entry of the tool and, only when it succeeded, its
    whole value as a one-tuple (a set cancel token runs nothing: ``failed/cancelled``); ``None``
    when *moved_on* says the conversation moved on while the tool ran (nothing may be written).
    """
    from fsm_llm.tools import ToolCall  # lazy: `import fsm_llm` loads no tool layer

    branch = plan.aggregate
    assert branch is not None and branch.target is not None
    call = partial(
        plan.source.execute,
        ToolCall(
            tool_name=branch.target,
            parameters={PARALLEL_AGGREGATE_PARAMETER: to_jsonable(entries)},
        ),
    )
    outcome: Any = NOT_RUN
    if not cancelled(api):
        with event_scope(api, root_id):
            outcome = await aoffload(call)
        if moved_on():
            return None
    entry = _entry(branch, outcome, MAX_PRIMITIVE_RETURN_CHARS)
    # the whole value, `None` included: `returns` is not cut like the record
    value = (outcome.result,) if entry["status"] == Status.OK.value else None
    return entry, value


def conclude(
    state_id: str,
    config: ParallelStateConfig,
    entries: list[dict[str, Any]],
    aggregate: dict[str, Any] | None,
    aggregated: tuple[Any] | None,
    *,
    cancel: bool = False,
    **keys: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The one end of a fan-out: ``(merged, final)``, what the ``returns`` merge into the parent
    and the final record of *state_id*.

    Contract: *entries* is one entry per branch in order; *aggregate* and *aggregated* are what
    ``run_aggregate`` gave (both ``None`` with no aggregate). The status is ``ok`` only when the
    join of *config* is met and the aggregate succeeded, *cancel* ends it ``failed/cancelled``;
    *keys* are extra keys of the record, after ``mode``.
    """
    ok_count = sum(entry["status"] == Status.OK.value for entry in entries)
    merged = _returns(state_id, config, entries, aggregated)
    status, reason = Status.OK, None
    if cancel:
        status, reason = Status.FAILED, Reason.CANCELLED
    elif merged is None:
        status, reason = Status.FAILED, Reason.RETURN_KEYS_MISSING
    elif ok_count < config.needed(len(entries)):
        status, reason = Status.FAILED, Reason.BRANCH_FAILED
    elif aggregate is not None and aggregate["status"] != Status.OK.value:
        status, reason = Status.FAILED, Reason(aggregate["reason"])
    extra: dict[str, Any] = {"mode": PARALLEL_MODE, **keys}
    if any(entry.get("truncated") for entry in entries):
        extra["truncated"] = True  # a value was cut: the entry says which
    if aggregate is not None:
        extra["aggregate"] = {**aggregate, "value": bounded_value(aggregate["value"])}
    final = form_record(state_id, status, reason, value=bounded_value(entries), **extra)
    return merged or {}, final


def _reporting(call: Callable[[], Any], join: JoinTally) -> Callable[[], Any]:
    """*call* that tells *join* how it ended (an exception passes through unrecorded)."""

    def run() -> Any:
        outcome = call()
        if getattr(outcome, "success", False):
            join.record()
        return outcome

    return run


def _returns(
    state_id: str,
    config: ParallelStateConfig,
    entries: list[dict[str, Any]],
    aggregated: tuple[Any] | None,
) -> dict[str, Any] | None:
    """What the declared ``returns`` merge into the parent, or ``None`` when one cannot be given
    (nothing is merged then). ``value`` reads the entries; ``aggregate`` and ``aggregate.<field>``
    read *aggregated*: the whole value of an aggregate tool that succeeded, as a one-tuple (so a
    ``null`` value is judged like any other), or ``None`` for one that did not run or failed
    (it gives none of them, its own reason is the state's)."""
    own = {k: o for k, o in config.returns.items() if o == "value"}
    merged = returned(state_id, "the branches", own, entries)
    theirs = {
        k: "value" + o[len("aggregate") :]
        for k, o in config.returns.items()
        if o != "value"
    }
    if merged is None or not theirs or aggregated is None:
        return merged
    more = returned(state_id, config.aggregate or "aggregate", theirs, aggregated[0])
    return None if more is None else {**merged, **more}


def _needs_approval(approver: Any, plan: Plan) -> bool:  # also read by `parallel_spawn`
    """Whether any call of the fan-out may need an approval: a flagged tool, or an approver
    whose policy may gate any call (the form never asks, so it refuses)."""
    if approver is not None and approver.has_approval_policy:
        return True
    return any(
        b.target is not None
        and b.primitive is not None
        and needs_approval(plan.source, b.target, b.primitive)
        for b in (*plan.branches, *((plan.aggregate,) if plan.aggregate else ()))
    )
