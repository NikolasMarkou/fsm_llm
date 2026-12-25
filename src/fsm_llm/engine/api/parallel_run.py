"""The parallel part of ``settle``: apply every branch of a ``parallel`` state after the turn.

The executor only DECIDES (a ``running`` record of ``mode: parallel``); ``settle`` hands that
record here after the commit. No frame is pushed or popped. A state whose branches are tools
is applied here in one settle; a state with a branch that is a RUN goes to
``parallel_spawn.py``, which shares ``run_aggregate`` and ``conclude``.

A ``BaseException`` while the branches run propagates and leaves the record ``running`` with
its marker: running branches finish on their threads (a thread is never interrupted) and a
late result is dropped. The exception text of a tool never reaches the record.
"""

from __future__ import annotations

import time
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
from .primitive_approval import (
    BranchDerivation,
    cancelled,
    holds_run,
    review,
    run_ledger,
)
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


# Read between the branches of a fan-out, whose tools are the one work a step does after the loop looked at the clock.
def _clock_spent(api: _ApiSurface, root_id: str, frame_id: str) -> bool:
    """Whether a clock that bounds the frame *frame_id* is spent: that of the bounded run
    over *root_id*, the frame's own, or the shared one of the run context."""
    deadline = api._run_deadlines.get(root_id)
    if deadline is not None and time.monotonic() >= deadline:
        return True
    shared = run_ledger(api)
    return api.fsm_manager.turn_budget_spent(frame_id) == "seconds" or (
        shared is not None and shared.spent() == "seconds"
    )


def _entry(
    branch: Branch,
    outcome: Any,
    limit: int,
    *,
    dropped: bool = False,
    spent: bool = False,
) -> dict[str, Any]:
    """The ``{status, reason, value}`` entry of a branch; *outcome* is ``NOT_RUN`` for a branch
    that never started (``failed/cancelled``; ``aborted/cancelled`` when *dropped*: the join was
    met first; ``failed/budget_spent`` when *spent*: the clock ran out first); its value fits *limit* characters of JSON (``fitted_value``) and, when
    that cut it, the entry also carries ``truncated: true`` (an entry that was not cut has no
    such key)."""
    cut = False
    if branch.reason is not None:
        status, reason, value = Status.FAILED, branch.reason, None
    elif outcome is NOT_RUN:
        status = Status.ABORTED if dropped else Status.FAILED
        late = spent and not dropped
        reason, value = Reason.BUDGET_SPENT if late else Reason.CANCELLED, None
    elif outcome.success:
        status, reason = Status.OK, None
        value, cut = fitted_value(outcome.result, limit)
    else:
        status, reason, value = Status.FAILED, failure_reason(outcome), None
    return branch_entry(
        status, None if reason is None else reason.value, value, cut=cut
    )


def _entries(
    plan: Plan,
    outcomes: Sequence[Any],
    *,
    dropped: bool = False,
    spent: bool = False,
) -> list[dict[str, Any]]:
    """One entry per branch of *plan* (*outcomes* holds one result per branch that could run, in
    order; *dropped*: a branch that never started lost to the join; *spent*: to the clock). The whole list first; when it
    is over the cap of a merged return, each value is cut to its equal share of the cap, so the
    list always fits and is always merged."""
    for limit in (MAX_PRIMITIVE_RETURN_CHARS, branch_value_limit(len(plan.branches))):
        results = iter(outcomes)
        entries = [
            _entry(
                b,
                NOT_RUN if b.reason is not None else next(results),
                limit,
                dropped=dropped,
                spent=spent,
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

    The role is read from the parent's own definition, never a record. Its ``tools`` narrow
    the name the branch may apply (off the list: ``unknown_target``) and its ``approval`` is
    asked in addition to the API's. A role that cannot be served marks that branch
    ``push_failed``; the other branches still run.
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


# Branches run in settle after the commit, once, behind one `started` marker; derive them again (never from the record), never re-run a started record or catch a cancel.
async def settle_parallel(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    config: ParallelStateConfig,
    data: Mapping[str, Any],
) -> bool:
    """Apply the parallel request at the top of the stack; True when it wrote a FINAL record.

    In order:

    1. A ``running`` record of this state in another mode ends ``failed/unknown_target``.
    2. A record that carries ``started`` ends ``failed/run_lost``: no branch runs again.
    3. The branches are derived again from the parent's own definition and context
       (``branch_plan``), never from the record. A flagged ``aggregate`` tool, or an
       approver with a policy beside an aggregate (it has no fixed call to ask about),
       ends the state ``failed/approval_required``.
    4. Each runnable branch is judged by the one approval gate. A branch that is denied or
       cannot run is its own ``failed`` entry and the others run.
    5. A set cancel token ends the state ``failed/cancelled`` with no marker.
    6. The ``started`` marker, then the branches (``aoffload_all``), with no ``await`` in
       between. The cancel token, a met join and the clock are read before each branch
       starts: one that never started is ``failed/cancelled``, ``aborted/cancelled`` once
       the join was met, or ``failed/budget_spent`` once the clock was spent. A branch that started runs to its end.
    7. The ``aggregate`` tool runs once over the entries, under the same marker.
    8. ONE write of the final record and the ``returns`` (``conclude``), and none when the
       frame is no longer the idle top in this state.
    """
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
    # no marker: nothing started; a held leg leaves the state as it is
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

    def out_of_time() -> bool:
        return _clock_spent(api, root_id, top.conversation_id)

    # the marker, then the branches: no await in between
    if not site.write_marker(record, **{STARTED: True}):
        return False
    with event_scope(api, root_id):
        outcomes = await aoffload_all(
            calls,
            limit=config.max_concurrency,
            cancelled=lambda: cancelled(api) or join.met or out_of_time(),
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

    entries = _entries(plan, outcomes, dropped=join.met, spent=out_of_time())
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

    Returns ``(entry, value)``: the entry of the tool and, only when it succeeded, its whole
    value as a one-tuple. A set cancel token runs nothing (``failed/cancelled``). ``None``
    when *moved_on* says the conversation moved on while the tool ran: nothing may be written.
    It writes no marker: the one ``started`` marker of the state covers it.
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

    The status is ``ok`` only when the join of *config* is met and the aggregate succeeded;
    else ``failed`` with ``branch_failed``, the aggregate's own reason, or
    ``return_keys_missing`` for a return that cannot be given; *cancel* ends it
    ``failed/cancelled``. The ``returns`` are merged even when a branch failed. The record's
    values are cut for prompts and it carries ``truncated`` when an entry was cut. *keys*
    are extra keys of the record.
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
