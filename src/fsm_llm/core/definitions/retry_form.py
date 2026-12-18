"""The ``retry`` derived form (gospel 2.6): wrap a ``call`` with a visit bound and a backoff.

A state ``S`` with ``{"retry": {"call": C, "max_attempts": N, "backoff_seconds": B},
"transitions": T}`` becomes, before anything is validated, a call state plus one or two helpers:

- ``S`` applies the wrapped call ``C``. Its ``on_failure`` becomes ``S__backoff`` (with a backoff)
  or ``S__gate`` (with none), and every author transition that went to ``C``'s declared
  ``on_failure`` is rerouted the same way, so a failed call reaches the retry decision and never
  the author's failure state directly. The author's other transitions stay.
- ``S__backoff`` (only with ``backoff_seconds``) is a pure-deadline ``wait`` of that many seconds
  whose ``on_timeout`` and ``on_failure`` both go to ``S__gate``. A backoff SUSPENDS the run
  (``awaiting_notice``) until something touches it; core starts no timer.
- ``S__gate`` is a silent state: its retry edge goes back to ``S`` while ``visits.S`` is below
  ``max_attempts``, and its unconditional give-up edge goes to ``C``'s declared ``on_failure``
  otherwise. So the call runs at most ``max_attempts`` times and the last failure is the author's.

Core names no executable: the wrapped call may target any name the host resolves.

Interface contract (callers: ``FSMDefinition`` and ``core.loaders.expand_if_template``):

- ``holds_retry(data) -> bool``: whether *data* is a definition dict with such a state.
- ``expand_retry_states(data) -> dict``: *data* itself when it holds none (same object), else a
  new dict with the expanded states; *data* is never mutated. Raises ``ValueError`` naming the
  state for a field that is not a ``RetryConfig``, a role, a terminal state, a spawn, a declared
  ``on_failure`` that is no transition target, or an emitted id the definition already uses.
  Idempotent: an expanded dict holds no ``retry`` field.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .kinds import CallStateConfig
from .limits import (
    DEFAULT_RETRY_MAX_ATTEMPTS,
    WAIT_MAX_TIMEOUT_SECONDS,
)
from .limits import RETRY_ORIGIN as ORIGIN

__all__ = ["RetryConfig", "expand_retry_states", "holds_retry"]

#: The execution forms a retry state replaces with its wrapped call.
_FORMS = ("llm", "call", "parallel", "wait", "synthesize")
#: The extraction declarations a retry state may not also carry.
_EXTRACTION = (
    "extraction_instructions",
    "required_context_keys",
    "field_extractions",
    "classification_extractions",
)


class RetryConfig(BaseModel):
    """The ``retry`` field of a state, as its author writes it.

    ``call`` is the wrapped ``call`` config; ``max_attempts`` (1 or more, default
    ``DEFAULT_RETRY_MAX_ATTEMPTS``) is how many times the call runs before a failure is the
    author's; ``backoff_seconds`` (a number above 0 and at most ``WAIT_MAX_TIMEOUT_SECONDS``, or
    ``None``) is the deadline of the ``wait`` between two attempts. Frozen; unknown fields are
    refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    call: CallStateConfig
    max_attempts: int = Field(default=DEFAULT_RETRY_MAX_ATTEMPTS, ge=1, strict=True)
    backoff_seconds: float | None = Field(
        default=None, gt=0, le=WAIT_MAX_TIMEOUT_SECONDS
    )


def holds_retry(data: object) -> bool:
    """Whether *data* is a definition dict with at least one ``retry`` state."""
    states = data.get("states") if isinstance(data, Mapping) else None
    return isinstance(states, Mapping) and any(
        isinstance(state, Mapping) and state.get("retry") is not None
        for state in states.values()
    )


def _plain_edge(
    target: str, text: str, priority: int, logic: dict[str, Any]
) -> dict[str, Any]:
    return {
        "target_state": target,
        "description": text,
        "priority": priority,
        "conditions": [{"description": text, "logic": logic}],
    }


def _silent(sid: str, text: str) -> dict[str, Any]:
    return {
        "id": sid,
        "description": text,
        "purpose": text,
        "origin": ORIGIN,
        "response_instructions": "",
    }


def _config_of(state_id: str, state: Mapping[str, Any]) -> RetryConfig:
    """The checked config of the raw *state*, or the refusal of the form."""
    try:
        config = RetryConfig.model_validate(state["retry"])
    except ValueError as error:
        raise ValueError(f"State '{state_id}': {error}") from error
    if state.get("role") is not None:
        raise ValueError(f"State '{state_id}': a retry state cannot wear a role")
    for field in _FORMS:
        if state.get(field) is not None:
            raise ValueError(
                f"State '{state_id}': a retry state cannot also declare {field}"
            )
    for field in _EXTRACTION:
        if state.get(field):
            raise ValueError(
                f"State '{state_id}': a retry state cannot also declare {field}"
            )
    if not state.get("transitions"):
        raise ValueError(f"State '{state_id}': a retry state cannot be terminal")
    if config.call.spawn:
        raise ValueError(
            f"State '{state_id}': a retry state cannot wrap a spawn call "
            "(a spawn returns immediately, so it has no failure to retry)"
        )
    failure = config.call.on_failure
    targets = {
        edge.get("target_state")
        for edge in state["transitions"]
        if isinstance(edge, Mapping)
    }
    if failure not in targets:
        raise ValueError(
            f"State '{state_id}': the retry call on_failure {failure!r} is not the "
            "target of any of its transitions"
        )
    return config


def _emitted(
    state_id: str, state: Mapping[str, Any], config: RetryConfig
) -> dict[str, dict[str, Any]]:
    """The two or three states of one retry state, by id, the author's id first."""
    gate = f"{state_id}__gate"
    backoff = f"{state_id}__backoff"
    failure = config.call.on_failure
    failure_target = backoff if config.backoff_seconds is not None else gate
    key = f"{state_id}__backoff_result"
    call = config.call.model_dump(mode="json", exclude_none=True, by_alias=True)
    call["on_failure"] = failure_target
    base = {
        name: value
        for name, value in state.items()
        if name not in ("retry", "transitions")
    }
    edges = [
        {**edge, "target_state": failure_target}
        if isinstance(edge, Mapping) and edge.get("target_state") == failure
        else edge
        for edge in state["transitions"]
    ]
    emitted: dict[str, dict[str, Any]] = {
        state_id: {**base, "origin": ORIGIN, "call": call, "transitions": edges},
        gate: {
            **_silent(gate, "Decide whether to try the call again"),
            "transitions": [
                _plain_edge(
                    state_id,
                    "Attempts remain",
                    1,
                    {"<": [{"var": f"visits.{state_id}"}, config.max_attempts]},
                ),
                {
                    "target_state": failure,
                    "description": "The attempts are spent",
                    "priority": 2,
                },
            ],
        },
    }
    if config.backoff_seconds is not None:
        emitted[backoff] = {
            **_silent(backoff, "Wait before trying again"),
            "wait": {
                "timeout_seconds": config.backoff_seconds,
                "on_timeout": gate,
                "on_failure": gate,
                "result_key": key,
            },
            "transitions": [
                _plain_edge(
                    gate,
                    "The backoff is over",
                    1,
                    {"==": [{"var": f"{key}.reason"}, "budget_spent"]},
                ),
                _plain_edge(
                    gate,
                    "The wait failed",
                    2,
                    {"in": [{"var": f"{key}.status"}, ["failed", "aborted"]]},
                ),
            ],
        }
    return emitted


def expand_retry_states(data: dict[str, Any]) -> dict[str, Any]:
    """*data* with every ``retry`` state expanded (see the module docstring)."""
    if not holds_retry(data):
        return data
    states: dict[str, Any] = {}
    for state_id, state in data["states"].items():
        if not isinstance(state, Mapping) or state.get("retry") is None:
            emitted = {state_id: state}
        else:
            emitted = _emitted(state_id, state, _config_of(state_id, state))
        for new_id in emitted:
            if new_id in states or (new_id != state_id and new_id in data["states"]):
                raise ValueError(
                    f"State '{state_id}': the retry form needs the state id {new_id!r}, "
                    "which the definition already uses"
                )
        states.update(emitted)
    return {**data, "states": states}
