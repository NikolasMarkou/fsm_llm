"""Approval inside the ``call`` form: the one gate of a tool a ``call`` state applies in place.

Layer ``engine`` (plan 31d45e86, step 8, roadmap Phase 1.3b; contract in ``AGENTS.md``, "Approval
of a primitive"). ``settle_primitive`` (``primitive_run.py``) asks ``review`` before it starts a
tool. There is no second place that decides whether a tool may run.

Interface contract (``api`` is an ``API``; the approver is ``API(approver=)``, a
``fsm_llm.policy.HumanInTheLoop`` or anything shaped like one, ``engine.kinds.primitives.check_approver``):

- ``review(api, root_id, top, state, config, record, data, target, flagged, inputs) -> Review``.
  ``flagged`` is ``requires_approval`` of the tool definition, ``inputs`` the resolved inputs
  (``call_inputs``) and ``data`` the raw context both were read from. The verdict is a ``Review``:

  - ``Review.run`` (``inputs`` set): run the tool now. ``gated`` says an approver granted this exact
    call (the tool then runs with ``gated=True``); ``inputs`` are the ones the grant was bound to.
  - ``Review.refuse`` (``reason`` set): do not run it; write the final ``failed`` record with that
    reason. ``approval_required``: nobody can decide (no approver, an approver with neither a policy
    nor a callback, a policy or a callback that raised, inputs that cannot be digested);
    ``approval_denied``: the approver said no (a strict ``True`` is the only yes; a timeout of the
    approver is a denial); ``cancelled``: the run's cancel token was set before or during the ask.
  - ``Review.stale``: the world moved on during the ask (another turn started, the state, the stack
    or the record changed, or the inputs now resolve to another call): write NOTHING and run
    nothing; the next entry judges the state afresh and asks again if it must.

  There is no ``await`` between the end of ``review`` and the ``started`` marker, and a call that
  needs no ask (no approver and an unflagged tool, an approver that does not gate it) never
  suspends in ``review``.
- The decision which call is asked about (one predicate, as ``HitlGateMixin._approval_predicate``
  of the agents): no approver and a flagged tool is ``approval_required``; with an approver that
  has a POLICY the policy alone decides (it may gate an unflagged tool and it may let a flagged
  one run, exactly as for the agents); with a callback and no policy the flag decides; an approver
  with neither refuses a flagged tool and ignores an unflagged one. A gated call with no callback is
  ``approval_required``.
- ``ApprovalGrant(digest)``: the in-memory token of ONE granted call. ``call_digest(tool,
  inputs, conversation_id, state_id)`` is the sha256 of their canonical JSON; ``redeem(digest)``
  is true once, for the same digest only. A grant is made by ``review`` after the approver said
  yes, redeemed by ``review`` against the call freshly derived from the context AFTER the ask, and
  never stored: not in the context, not in the record, not in a snapshot, not in an event.

The ask. The policy and the callback run on a worker thread (``aoffload``, so a human wait never
blocks the loop) inside the turn scope of the root (``event_scope``), so ``HumanInTheLoop`` writes
``approval/request`` and ``approval/outcome`` through the tool-observer seam, evidence only. The
approver is handed COPIES of the call and the context (a callable that mutates them changes
nothing the tool receives). It runs after the turn committed and outside the conversation gate;
its wall time is not charged to the tool's timeout (the tool starts after it). A host's run loop
``max_seconds`` still counts it unless the call state is in ``seconds_exempt_states``. What the
approver is shown is what ``HumanInTheLoop.request_approval`` shows, raw parameters and a filtered
context summary; nothing of it is added to a model prompt and the model never sees the ask.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fsm_llm.aio import aoffload
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import CallStateConfig, State
from fsm_llm.engine.kinds.call_inputs import call_inputs
from fsm_llm.engine.kinds.call_records import chosen_target
from fsm_llm.logging import logger

from .events import event_scope

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = ["ApprovalGrant", "Review", "call_digest", "review"]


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
    """The verdict of ``review``: run (``inputs``, ``gated``), refuse (``reason``) or stale."""

    inputs: dict[str, Any] | None = None
    gated: bool = False
    reason: Reason | None = None
    stale: bool = False

    @staticmethod
    def run(inputs: dict[str, Any], *, gated: bool = False) -> Review:
        return Review(inputs=inputs, gated=gated)

    @staticmethod
    def refuse(reason: Reason) -> Review:
        return Review(reason=reason)

    @staticmethod
    def moved_on() -> Review:
        return Review(stale=True)


class _Refused(Exception):
    """An ask that ended with a refusal (the closed reason travels, never a message)."""

    def __init__(self, reason: Reason) -> None:
        super().__init__(reason.value)
        self.reason = reason


def _cancelled(api: _ApiSurface) -> bool:
    """Whether the run's cancel token (``API(context=)``) is set; no context has no token."""
    token = getattr(getattr(api, "_context", None), "cancel", None)
    return bool(getattr(token, "cancelled", False))


# DECISION plan-2026-09-24T091842-c1d5bfbc/D-023
# Only the value `True` is a yes. Do NOT test truthiness: a "yes", a 1 or a dict is a denial.
def _ask_sync(
    approver: Any, decide: bool, call: Any, context: dict[str, Any]
) -> bool | None:
    """On the worker: the policy when *decide* (``None``: no ask), then the callback; ``True`` only for a yes."""
    if decide and not approver.requires_approval(call, context):
        return None
    return bool(approver.request_approval(call, copy.deepcopy(context)) is True)


async def _ask(
    api: _ApiSurface,
    root_id: str,
    approver: Any,
    flagged: bool,
    target: str,
    inputs: Mapping[str, Any],
    data: Mapping[str, Any],
) -> bool | None:
    """``None`` when the call needs no ask, else the answer; raises ``_Refused`` when nobody can decide."""
    policy = bool(approver.has_approval_policy)
    if not policy and not flagged:
        return None  # a callback without a policy gates the flagged tools only
    if not policy and not approver.has_approval_callback:
        raise _Refused(Reason.APPROVAL_REQUIRED)  # a flagged tool and nobody to ask
    from fsm_llm.tools import ToolCall  # lazy: `import fsm_llm` loads no tool layer

    call = ToolCall(tool_name=target, parameters=copy.deepcopy(dict(inputs)))
    try:
        with event_scope(api, root_id):
            return await aoffload(
                _ask_sync, approver, policy, call, copy.deepcopy(dict(data))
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
    config: CallStateConfig,
    record: Mapping[str, Any],
) -> dict[str, Any] | None:
    """The raw context of the frame when nothing moved during the ask, else ``None``."""
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    if peek is None or peek[1] or peek[0] != state.id:
        return None  # gone, a turn in flight, or the state changed
    with api._stack_lock:
        frames = api.conversation_stacks.get(root_id) or ()
        if not frames or frames[-1].conversation_id != top.conversation_id:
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
async def review(
    api: _ApiSurface,
    root_id: str,
    top: FSMStackFrame,
    state: State,
    config: CallStateConfig,
    record: Mapping[str, Any],
    data: Mapping[str, Any],
    target: str,
    flagged: bool,
    inputs: dict[str, Any],
) -> Review:
    """Judge one primitive call before it starts (see the module docstring)."""
    approver = getattr(api, "_approver", None)
    if approver is None:
        if flagged:
            return Review.refuse(Reason.APPROVAL_REQUIRED)  # nobody to ask: fail closed
        return Review.run(inputs)
    if not approver.has_approval_policy and not flagged:
        return Review.run(inputs)  # nothing gates this call: no ask, no suspension
    if not approver.has_approval_policy and _cancelled(api):
        # a flagged tool is certainly asked about: do not ask a human about a stopped run
        return Review.refuse(Reason.CANCELLED)
    try:
        digest = call_digest(target, inputs, top.conversation_id, state.id)
        answer = await _ask(api, root_id, approver, flagged, target, inputs, data)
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
        again = call_inputs(config, fresh, copy_values=True)
        same = again is not None and chosen_target(config, fresh) == target
        return Review.run(again) if same and again is not None else Review.moved_on()
    if not answer:
        return Review.refuse(Reason.APPROVAL_DENIED)
    if _cancelled(api):
        return Review.refuse(Reason.CANCELLED)  # a cancel that landed during the ask
    grant = ApprovalGrant(digest)
    again = call_inputs(config, fresh, copy_values=True)
    now = chosen_target(config, fresh)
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
