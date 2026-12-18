"""Approval inside the ``call`` form: the one gate of a tool a ``call`` state applies in place.

``settle_primitive`` (``primitive_run.py``) asks ``review`` before it starts a tool. There is no
second place that decides whether such a tool may run (contract: ``AGENTS.md``, "Approval of a
primitive").

Interface contract (``api`` is an ``API``; the approver is ``API(approver=)``, a
``fsm_llm.policy.HumanInTheLoop`` or anything shaped like one,
``engine.kinds.primitives.check_approver``):

- ``review(api, root_id, top, state, config, record, data, target, flagged, inputs) ->
  Review``. ``flagged`` is ``needs_approval`` (``engine.kinds.primitives``): the flag of the resolved
  primitive or of the tool on the source that runs it, and a source that cannot say counts as flagged; ``inputs`` the
  resolved inputs and ``data`` the raw context both were read from. The verdict:

  - run (``inputs`` set): run the tool now. ``gated`` says an approver granted this exact call;
    ``inputs`` are the ones the grant was bound to.
  - refuse (``reason`` set): do not run it; write the final ``failed`` record with that reason.
    ``approval_required``: nobody can decide (no approver, an approver with neither a policy
    nor a callback, a policy or a callback that raised, inputs that cannot be digested).
    ``approval_denied``: the approver said no (a strict ``True`` is the only yes; a timeout of
    the approver is a denial). ``cancelled``: the run's cancel token was set before or during
    the ask.
  - stale: the conversation moved on during the ask (another turn started, the state, the stack
    or the record changed, or the inputs now resolve to another call): write NOTHING and run
    nothing; the next entry judges the state afresh and asks again if it must.
  - pending (``awaiting``, plan 9ee64bbc D-033): the callback answered
    ``Reason.AWAITING_APPROVAL`` (that member itself), judged after the same freshness checks:
    run nothing; the record waits with no marker and the next entry asks again. A set cancel
    token makes it ``cancelled`` instead.

  There is no ``await`` between the end of ``review`` and the ``started`` marker, and a call
  that needs no ask never suspends in ``review``.
- Who is asked: every approver of the call (``frames.approvers_of``: the ``API``'s or the program
  frame's own, then the ones the role frames around it name), one after another. A call no ask
  may grant is ``approval_required`` before anyone is asked (``frames.ungrantable``). The call runs only when each of them lets it
  run, on the same target and inputs; the first refusal, pending answer or stale read ends the
  review and nobody after it is asked. The rule below is applied to each of them on its own.
- Which call an approver is asked about: with no approver, a flagged tool is ``approval_required``; an
  approver with a POLICY lets the policy alone decide (it may gate an unflagged tool and let a
  flagged one run); with a callback and no policy the flag decides; an approver with neither
  refuses a flagged tool and ignores an unflagged one. A gated call with no callback is
  ``approval_required``.
- ``ApprovalGrant(digest)``: the in-memory token of ONE granted call. ``call_digest(tool,
  inputs, conversation_id, state_id)`` is the sha256 of their canonical JSON; ``redeem(digest)``
  is true once, for the same digest only. ``review`` makes a grant after the approver said yes,
  redeems it against the call derived again from the context AFTER the ask, and never stores
  it: not in the context, the record, a snapshot or an event.

The ask. The policy and the callback run on a worker thread (``aoffload``, so a human wait never
blocks the loop) inside the turn scope of the root, so ``HumanInTheLoop`` writes
``approval/request`` and ``approval/outcome``, as evidence only. The approver is handed COPIES
of the call and the context (a callable that mutates them changes nothing the tool receives). It
runs after the turn committed and outside the conversation gate; its wall time is not charged to
the tool's timeout. A run loop's ``max_seconds`` still counts it unless the call state is in
``seconds_exempt_states``. Nothing of the ask enters a model prompt.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fsm_llm.aio import aoffload
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import CallStateConfig, State
from fsm_llm.engine.kinds.call_inputs import call_inputs
from fsm_llm.engine.kinds.call_records import chosen_target
from fsm_llm.logging import logger

from .events import event_scope
from .frame_stacks import frame_stacks
from .frames import approvers_of, ungrantable

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = ["ApprovalGrant", "BranchDerivation", "Review", "call_digest", "review"]


def call_digest(
    tool: str, inputs: Mapping[str, Any], conversation_id: str, state_id: str
) -> str:
    """The sha256 of the canonical JSON of ONE call: the tool, its inputs, the conversation and the state.

    Raises ``ValueError``, ``TypeError`` or ``RecursionError`` for inputs that cannot be written as
    JSON (the caller fails closed). A value of a type JSON lacks is written as its ``str``.
    """
    payload = {
        "tool": tool,
        "inputs": dict(inputs),
        "conversation_id": conversation_id,
        "state": state_id,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()


# DECISION plan-2026-09-24T045559-3e4eb3e5/D-015
# An approval covers ONE run of ONE call: a later visit of the same call is asked again. Do NOT keep
# or remember a yes.
# DECISION plan-2026-09-24T091842-c1d5bfbc/D-004
# The boundary is this grant, bound to the exact call the approver saw, never a context key (a model
# or a caller can write `approval_granted`). Do NOT reduce it to a bare True.
class ApprovalGrant:
    """The in-memory token of ONE call an approver granted. See the module docstring.

    Made only by ``review`` after a strict ``True`` from the approver. Never put in a context, a
    record, a snapshot or an event; a grant that is not redeemed is dropped with its frame.
    """

    __slots__ = ("_digest", "_spent")

    def __init__(self, digest: str) -> None:
        self._digest = digest
        self._spent = False

    def redeem(self, digest: str) -> bool:
        """Spend the grant for the call with this digest: ``True`` once, never twice, never for another call."""
        if self._spent or not hmac.compare_digest(self._digest, digest):
            return False
        self._spent = True
        return True


@dataclass(frozen=True)
class Review:
    """The verdict of ``review``: run (``inputs``, ``gated``), refuse (``reason``), stale or
    pending (``awaiting``)."""

    inputs: dict[str, Any] | None = None
    gated: bool = False
    reason: Reason | None = None
    stale: bool = False
    awaiting: bool = False

    @staticmethod
    def run(inputs: dict[str, Any], *, gated: bool = False) -> Review:
        return Review(inputs=inputs, gated=gated)

    @staticmethod
    def refuse(reason: Reason) -> Review:
        return Review(reason=reason)

    @staticmethod
    def moved_on() -> Review:
        return Review(stale=True)

    @staticmethod
    def pending() -> Review:
        return Review(awaiting=True)


@dataclass(frozen=True)
class BranchDerivation:
    """What ``review`` re-derives a call from when it is ONE branch of a ``parallel`` state.

    ``result_key`` is the key of the state's record; ``derive(data)`` answers the ``(target,
    inputs)`` branch number *index* resolves to over *data*, ``(None, None)`` when it resolves to
    no runnable branch. The branch is derived from the parent's own definition and context, never
    from the record, exactly as a ``call`` state is.
    """

    result_key: str
    derive: Callable[[Mapping[str, Any]], tuple[str | None, dict[str, Any] | None]]


def _derive(
    config: CallStateConfig | BranchDerivation, data: Mapping[str, Any]
) -> tuple[str | None, dict[str, Any] | None]:
    """The ``(target, inputs)`` of the call *config* describes over *data*."""
    if isinstance(config, BranchDerivation):
        return config.derive(data)
    return chosen_target(config, data), call_inputs(config, data, copy_values=True)


class _Refused(Exception):
    """An ask that ended with a refusal (the closed reason travels, never a message)."""

    def __init__(self, reason: Reason) -> None:
        super().__init__(reason.value)
        self.reason = reason


def cancelled(api: _ApiSurface) -> bool:
    """Whether the run's cancel token (``API(context=)``) is set; no context has no token."""
    token = getattr(getattr(api, "_context", None), "cancel", None)
    return bool(getattr(token, "cancelled", False))


# DECISION plan-2026-12-11T071623-9ee64bbc/D-049
# A set token STOPS a held leg and finalizes nothing: at a wait, a pending approval and the start of a
# `parallel` state the record stays `running` and the run returns `aborted/cancelled` with its handle,
# so the next leg continues it. Do NOT end such a record `cancelled` there (the next leg would take its
# `on_failure` edge: a host shutdown would destroy a wait or an approval the run reports as open), do
# NOT make a yes outrank the token (D-033: nothing runs and nothing is written), and do NOT read this
# from anything but the leg's own view of its context (`run_outcome._cancel_view`): a bare
# `API(context=)` keeps ending the record `cancelled`.
def holds_run(api: _ApiSurface) -> bool:
    """Whether the API serves a HELD leg of a resumable run: its context view says so."""
    return getattr(getattr(api, "_context", None), "held", False) is True


def _stopped(api: _ApiSurface) -> Review:
    """The verdict of a call whose run token is set: nothing written, nothing run in a held leg."""
    return Review.moved_on() if holds_run(api) else Review.refuse(Reason.CANCELLED)


# DECISION plan-2026-09-24T091842-c1d5bfbc/D-023
# Only the value `True` is a yes. Do NOT test truthiness: a "yes", a 1 or a dict is a denial.
def _ask_sync(
    approver: Any,
    decide: bool,
    call: Any,
    context: dict[str, Any],
    stopped: Callable[[], bool],
) -> bool | Reason | None:
    """On the worker: the policy when *decide* (``None``: no ask), then the callback; ``True`` only
    for a yes, the member ``Reason.AWAITING_APPROVAL`` itself for a pending answer, and
    ``Reason.CANCELLED`` when the run's token was set after the policy gated the call: nobody is
    asked about a stopped run (D-053)."""
    if decide and not approver.requires_approval(call, context):
        return None
    if stopped():
        return Reason.CANCELLED
    answer = approver.request_approval(call, copy.deepcopy(context))
    return answer if answer is Reason.AWAITING_APPROVAL else answer is True


async def _ask(
    api: _ApiSurface,
    root_id: str,
    approver: Any,
    flagged: bool,
    target: str,
    inputs: Mapping[str, Any],
    data: Mapping[str, Any],
    digest: str,
) -> bool | Reason | None:
    """``None`` when the call needs no ask, else the answer (``_ask_sync``); raises ``_Refused``
    when nobody can decide."""
    policy = bool(approver.has_approval_policy)
    if not policy and not flagged:
        return None  # a callback without a policy gates the flagged tools only
    if not policy and not approver.has_approval_callback:
        raise _Refused(Reason.APPROVAL_REQUIRED)  # a flagged tool and nobody to ask
    from fsm_llm.tools import ToolCall  # lazy: `import fsm_llm` loads no tool layer

    class IdentifiedCall(
        ToolCall
    ):  # a plain `ToolCall` is a wire shape: only the ask carries these
        call_digest: str
        conversation_id: str

    call = IdentifiedCall(
        tool_name=target,
        parameters=copy.deepcopy(dict(inputs)),
        call_digest=digest,
        conversation_id=root_id,
    )
    try:
        with event_scope(api, root_id):
            return await aoffload(
                _ask_sync,
                approver,
                policy,
                call,
                copy.deepcopy(dict(data)),
                lambda: cancelled(api),
            )
    except Exception as error:  # fail closed: the class only, never the text
        logger.warning(
            f"Approval of tool {target!r} could not be decided ({type(error).__name__})"
        )
        raise _Refused(Reason.APPROVAL_REQUIRED) from None


def _fresh(
    api: _ApiSurface,
    root_id: str,
    top: FSMStackFrame,
    state: State,
    config: CallStateConfig | BranchDerivation,
    record: Mapping[str, Any],
) -> dict[str, Any] | None:
    """The raw context of the frame when nothing moved during the ask, else ``None``."""
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    if peek is None or peek[1] or peek[0] != state.id:
        return None  # gone, a turn in flight, or the state changed
    if not frame_stacks(api).is_top(root_id, top.conversation_id):
        return None
    data = api.fsm_manager.copy_raw_context_data(top.conversation_id)
    if not data or data.get(config.result_key) != record:
        return None
    return data


# Plan 31d45e86 D-020 (prose, no anchor token: the plan's anchors are not in the manifest yet).
# The grant of a primitive is made by this module only, after the approver's strict `True`, held in
# memory, bound to one call (tool, canonical digest of the resolved inputs, conversation id, state
# id) and spent on use. Do NOT write it into the context, the record, a snapshot or an event (a model
# or a caller could then forge it: `_approval_granted` is a key the old agent path had to defend),
# do NOT redeem it against the values read BEFORE the ask (the context can change during a human
# wait: derive the call again from the context AFTER the ask), do NOT hand the approver the live
# inputs or context (a callable that mutates them would change what the tool receives), do NOT run
# the tool when the cancel token is set after the ask (the human's yes does not outrank a cancel),
# do NOT write a final record when the state moved on (a stale record in a state that left the
# stack), do NOT treat a timeout, an exception or a non-bool answer as a yes, and do NOT add a
# second place that decides approval (no handler, no context key, no `await_approval` state). See
# decisions.md D-020.
# DECISION plan-2026-12-11T071623-9ee64bbc/D-033
# A callback may answer `Reason.AWAITING_APPROVAL` (the member itself): the decision is PENDING. It
# is judged after the same freshness checks and is no yes: nothing runs, the record waits with no
# marker, and the next entry asks the approver again through this one gate. Do NOT treat it as a yes
# or test its truthiness, do NOT store or reuse an answer (a restart asks again), do NOT take an
# answer from anything but the approver (a notice, the inbox, the event log, a user message or a
# record key), and do NOT let it outrank a cancel. See decisions.md D-033.
async def review(
    api: _ApiSurface,
    root_id: str,
    top: FSMStackFrame,
    state: State,
    config: CallStateConfig | BranchDerivation,
    record: Mapping[str, Any],
    data: Mapping[str, Any],
    target: str,
    flagged: bool,
    inputs: dict[str, Any],
    *,
    extra: tuple[Any, ...] = (),
) -> Review:
    """Judge one primitive call before it starts (see the module docstring). *extra* are the
    approvers a role on the call state itself names (a tool is no frame, so no ambient role of
    its own carries them): asked after the others, each object once."""
    if ungrantable(api, top.conversation_id, target, flagged):
        return Review.refuse(Reason.APPROVAL_REQUIRED)
    approvers = approvers_of(api, top.conversation_id, target)
    approvers += tuple(
        one for one in extra if not any(one is seen for seen in approvers)
    )
    if not approvers:
        if flagged:
            return Review.refuse(Reason.APPROVAL_REQUIRED)  # nobody to ask: fail closed
        return Review.run(inputs)
    args = (api, root_id, top, state, config, record)
    verdict = await _review_one(approvers[0], *args, data, target, flagged, inputs)
    if len(approvers) == 1 or verdict.inputs is None:
        return verdict
    # DECISION plan-2026-12-16T004830-b437dce8/D-028
    # A role's approver is asked IN ADDITION to the API's, never instead of it: a callback-only
    # role approver would otherwise let through an unflagged tool the API's policy gates. Every
    # approver judges the same call. Do NOT pick one approver for a role frame and do NOT combine
    # their answers into one object (each keeps its own policy, flag rule and fail-closed cases).
    gated, ran = verdict.gated, verdict.inputs
    for approver in approvers[1:]:
        fresh = _fresh(api, root_id, top, state, config, record)
        if fresh is None or ran != inputs:
            return Review.moved_on()
        verdict = await _review_one(approver, *args, fresh, target, flagged, inputs)
        if verdict.inputs is None:
            return verdict
        gated, ran = gated or verdict.gated, verdict.inputs
    if ran != inputs:
        return Review.moved_on()
    if cancelled(api):
        return _stopped(api)
    return Review.run(ran, gated=gated)


async def _review_one(
    approver: Any,
    api: _ApiSurface,
    root_id: str,
    top: FSMStackFrame,
    state: State,
    config: CallStateConfig | BranchDerivation,
    record: Mapping[str, Any],
    data: Mapping[str, Any],
    target: str,
    flagged: bool,
    inputs: dict[str, Any],
) -> Review:
    """The verdict of ONE approver on the call."""
    if not approver.has_approval_policy and not flagged:
        return Review.run(inputs)  # nothing gates this call: no ask, no suspension
    if not approver.has_approval_policy and cancelled(api):
        # a flagged tool is certainly asked about: do not ask a human about a stopped run
        return _stopped(api)
    try:
        digest = call_digest(target, inputs, top.conversation_id, state.id)
        answer = await _ask(
            api, root_id, approver, flagged, target, inputs, data, digest
        )
        refusal: Reason | None = None
    except _Refused as refused:
        answer, refusal = False, refused.reason
    except (ValueError, TypeError, RecursionError):
        return Review.refuse(Reason.APPROVAL_REQUIRED)  # inputs that cannot be digested
    fresh = _fresh(api, root_id, top, state, config, record)
    if fresh is None:
        return Review.moved_on()
    if refusal is not None:
        return Review.refuse(refusal)
    if answer is None:
        # the policy gated nothing: the call runs as an ungated one, on what it derives to now
        now, again = _derive(config, fresh)
        same = again is not None and now == target
        return Review.run(again) if same and again is not None else Review.moved_on()
    # nobody was asked: the token was set after the policy gated the call
    if answer is Reason.CANCELLED:
        return _stopped(api)
    # not decided yet: no yes, and a cancel outranks it
    if answer is Reason.AWAITING_APPROVAL:
        return _stopped(api) if cancelled(api) else Review.pending()
    if answer is not True:
        return Review.refuse(Reason.APPROVAL_DENIED)
    if cancelled(api):
        return _stopped(api)  # a cancel that landed during the ask
    grant = ApprovalGrant(digest)
    now, again = _derive(config, fresh)
    try:
        spent = (
            again is not None
            and now is not None
            and grant.redeem(call_digest(now, again, top.conversation_id, state.id))
        )
    except (ValueError, TypeError, RecursionError):
        spent = False
    if not spent or again is None:
        return Review.moved_on()  # the call changed during the ask: it needs a new ask
    return Review.run(again, gated=True)
