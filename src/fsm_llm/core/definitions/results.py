"""Transition evaluation results and the ``AdvanceResult`` of one message-free step."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from enum import Enum
from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fsm_llm.core.codes import SUSPENSION_REASONS, Reason, Status

from .arrival import StateResult
from .transition import TransitionOption


class _FormRecordHead(TypedDict):
    status: str
    state: str


class FormRecord(_FormRecordHead, total=False):
    """The shape of the result a form writes under its ``result_key``: ``status`` and ``state``
    are always present, ``reason`` and ``value`` only when they are not null (an absent key
    means null). A form adds its own keys beside these. ``form_record`` builds it."""

    reason: str
    value: Any


def form_record(
    state_id: str,
    status: Status,
    reason: Reason | None = None,
    value: Any = None,
    **extra: Any,
) -> dict[str, Any]:
    """The uniform record of a form: ``status``, ``state``, then ``reason`` and ``value`` when
    set, then the form's own keys.

    Interface contract (the one place the shared record shape is written; used by the ``call``
    record builders of ``engine/kinds/call_records.py`` and ``engine/kinds/call.py``):

    - ``state_id``: the id of the state that writes the record, stored as ``state`` (the stamp
      ``record_belongs`` reads).
    - ``status``, ``reason``: members, stored as their wire strings.
    - ``reason`` and ``value`` are OMITTED when ``None``: an absent key means null, so a record
      with nothing to say carries neither. A falsy value that is not ``None`` (``0``, ``""``,
      ``False``, ``[]``) is kept. ``value`` is the form's payload, never copied or checked.
    - ``extra``: the form's own keys, appended after the shared ones in the order given;
      ``status``, ``reason`` and ``value`` given here are a ``TypeError`` (a keyword given
      twice) and ``state`` is a ``ValueError``.

    Returns a new dict, key order ``status``, ``state``, ``reason``, ``value`` (each only when
    present), then the extras. Raises only for a ``state`` extra.
    """
    if "state" in extra:
        raise ValueError("form_record: 'state' is the first argument, not an extra key")
    record: dict[str, Any] = {"status": status.value, "state": state_id}
    if reason is not None:
        record["reason"] = reason.value
    if value is not None:
        record["value"] = value
    record.update(extra)
    return record


def last_failure_reason(
    data: Mapping[str, Any], *, entered_from: Collection[str] = ()
) -> Reason | None:
    """The reason of the form record of *data* that failed the run, else ``None``.

    Interface contract (callers: the run outcome of ``FsmInstance``, a popped child of a
    ``call`` state and ``Workflow.run``): *data* is the context of a run. A form record is a
    mapping with a ``status`` and the ``state`` that wrote it (``form_record``); the candidates
    are those whose status is ``failed`` or ``aborted``. *entered_from* names the states whose
    edge led into the failed terminal the run ended in (the state of its last step): a candidate
    stamped by one of them is the failure of the run, even when a flow that loops left a failed
    record of an earlier pass in a slot written later. With none of those, or when
    *entered_from* is empty, the last candidate in the order the keys were first written wins.
    The candidate gives its ``reason``, a known ``Reason`` value, else ``None``. Never raises.
    It is the reason a failed terminal state cannot carry, because the ``result`` of a state is
    static.
    """
    failed = [
        record
        for record in data.values()
        if isinstance(record, Mapping)
        and "state" in record
        and record.get("status") in (Status.FAILED.value, Status.ABORTED.value)
    ]
    own = [record for record in failed if record["state"] in entered_from]
    if not failed:
        return None
    try:
        return Reason((own or failed)[-1].get("reason"))
    except ValueError:
        return None


class TransitionEvaluationResult(str, Enum):
    """Results of transition evaluation."""

    DETERMINISTIC = "deterministic"  # Clear single transition
    AMBIGUOUS = "ambiguous"  # Multiple valid transitions, need LLM
    BLOCKED = "blocked"  # No valid transitions available


class TransitionEvaluation(BaseModel):
    """
    Result of evaluating possible transitions from current state.

    Used by the transition evaluator to determine next steps.
    """

    result_type: TransitionEvaluationResult = Field(
        ..., description="Type of evaluation result"
    )

    deterministic_transition: str | None = Field(
        None, description="Target state if deterministically determined"
    )

    available_options: list[TransitionOption] = Field(
        default_factory=list, description="Available transition options if ambiguous"
    )

    blocked_reason: str | None = Field(
        None, description="Reason if transitions are blocked"
    )

    @model_validator(mode="after")
    def validate_result_consistency(self) -> TransitionEvaluation:
        """Ensure populated fields match result_type."""
        if self.result_type == TransitionEvaluationResult.DETERMINISTIC:
            if (
                not self.deterministic_transition
                or not self.deterministic_transition.strip()
            ):
                raise ValueError(
                    "DETERMINISTIC result requires non-empty deterministic_transition"
                )
        elif self.result_type == TransitionEvaluationResult.AMBIGUOUS:
            if not self.available_options:
                raise ValueError(
                    "AMBIGUOUS result requires non-empty available_options"
                )
        elif self.result_type == TransitionEvaluationResult.BLOCKED:
            if self.blocked_reason is None:
                raise ValueError("BLOCKED result requires blocked_reason")
        return self


class AdvanceResult(BaseModel):
    """What one message-free step (``API.advance``) of a conversation did.

    Fields:
      - ``state_before`` / ``state_after``: the state id the step started in
        and the one it ended in; equal when the step stayed.
      - ``transition_outcome``: the transition evaluator's result for
        ``state_before``. Always set: a step never runs on a terminal state
        (``advance`` raises ``FSMError`` there), so an evaluation always ran.
        ``AMBIGUOUS`` with ``state_before == state_after`` means the classifier
        chose to stay; ``BLOCKED`` always stays.
      - ``response``: the Pass-2 reply of ``state_after``, or ``None`` when that
        state is silent (empty ``response_instructions``): no LLM call is made
        and nothing is appended to the history for it. ``API.advance`` follows it
        with the greeting of a child FSM a call state pushed at the end of the step,
        joined by one newline (plan baa37f40, D-023): the reply of the step as a
        whole, so a silent parent and a greeting child give the greeting alone.
      - ``ended``: ``True`` when ``state_after`` is terminal.
      - ``result``: the ``StateResult`` (``status``, ``reason``) the terminal ``state_after``
        declares, else ``None`` (the step did not end, or the terminal state declares none). A
        label the definition gives its outcome, never read as an authorization.
      - ``suspended``: why the run stopped without ending, when it did: one of
        ``SUSPENSION_REASONS`` (``needs_user_input``, ``awaiting_notice``,
        ``awaiting_approval``), else ``None``. Any other reason is refused, and so is a
        suspension on a step that ``ended`` (a suspended run has not ended). A label of the
        step: never an answer to what the run waits for, never an authorization.

    Frozen: a result is a record of a finished step.
    """

    model_config = ConfigDict(frozen=True)

    state_before: str = Field(..., description="State the step started in")
    state_after: str = Field(..., description="State the step ended in")
    transition_outcome: TransitionEvaluationResult = Field(
        ..., description="Transition evaluation result for state_before"
    )
    response: str | None = Field(
        None, description="Pass-2 reply, or None for a silent state"
    )
    ended: bool = Field(..., description="True when state_after is terminal")
    result: StateResult | None = Field(
        None, description="The result a terminal state_after declares, if any"
    )
    suspended: Reason | None = Field(
        None, description="A suspension reason when the run stopped without ending"
    )

    @model_validator(mode="after")
    def _validate_suspended(self) -> AdvanceResult:
        """Refuse a ``suspended`` reason that is no suspension, or one on a step that ended."""
        if self.suspended is None:
            return self
        if self.suspended not in SUSPENSION_REASONS:
            allowed = [
                reason.value for reason in Reason if reason in SUSPENSION_REASONS
            ]
            raise ValueError(
                f"suspended must be one of {allowed} or None, "
                f"got {self.suspended.value!r}"
            )
        if self.ended:
            raise ValueError(
                "suspended must be None on a step that ended: a suspended run has not "
                f"ended (got ended=True with suspended={self.suspended.value!r})"
            )
        return self
