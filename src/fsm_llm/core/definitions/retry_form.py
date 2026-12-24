"""The ``retry`` derived form: wrap a ``call`` with a visit bound and a backoff.

A state ``S`` with ``{"retry": {"call": C, "max_attempts": N, "backoff_seconds": B}}`` becomes,
before anything is validated, a call state plus one or two helpers:

- ``S`` applies ``C``. Its ``on_failure``, and every author transition to ``C``'s declared
  ``on_failure``, is rerouted to ``S__backoff`` (with a backoff) or ``S__gate``, so a failed
  call reaches the retry decision first.
- ``S__backoff`` is a pure-deadline ``wait`` whose ``on_timeout`` and ``on_failure`` both go to
  ``S__gate``. It SUSPENDS the run until something touches it; core starts no timer.
- ``S__gate`` is silent: back to ``S`` while ``visits.S`` is below ``max_attempts``, else to
  ``C``'s declared ``on_failure``. So the call runs at most ``max_attempts`` times.

Core names no executable: the wrapped call may target any name the host resolves.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .call_chain import edge, silent_state, status_in
from .derived_forms import form_config, require_failure_edge
from .kinds import CallStateConfig
from .limits import (
    DEFAULT_RETRY_MAX_ATTEMPTS,
    WAIT_MAX_TIMEOUT_SECONDS,
)
from .limits import RETRY_ORIGIN as ORIGIN

__all__ = ["RetryConfig", "expand"]

#: The execution forms a retry state replaces with its wrapped call.
_FORMS = ("conversation", "llm", "call", "parallel", "wait", "synthesize")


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


def expand(
    state_id: str, state: Mapping[str, Any], data: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """The two or three states of one retry state, by id, the author's id first.

    Raises ``ValueError`` naming the state for a field that is not a ``RetryConfig``, a
    role, a terminal state, a spawn or a declared ``on_failure`` that is no transition target.
    """
    config = form_config(state_id, state, "retry", RetryConfig, _FORMS)
    if config.call.spawn:
        raise ValueError(
            f"State '{state_id}': a retry state cannot wrap a spawn call "
            "(a spawn returns immediately, so it has no failure to retry)"
        )
    failure = config.call.on_failure
    require_failure_edge(state_id, state, "the retry call", failure)
    gate = f"{state_id}__gate"
    backoff = f"{state_id}__backoff"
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
        {**written, "target_state": failure_target}
        if isinstance(written, Mapping) and written.get("target_state") == failure
        else written
        for written in state["transitions"]
    ]
    emitted: dict[str, dict[str, Any]] = {
        state_id: {**base, "origin": ORIGIN, "call": call, "transitions": edges},
        gate: {
            **silent_state(
                gate, description="Decide whether to try the call again", origin=ORIGIN
            ),
            "transitions": [
                edge(
                    state_id,
                    1,
                    {"<": [{"var": f"visits.{state_id}"}, config.max_attempts]},
                    text="Attempts remain",
                ),
                edge(failure, 2, text="The attempts are spent"),
            ],
        },
    }
    if config.backoff_seconds is not None:
        emitted[backoff] = {
            **silent_state(
                backoff, description="Wait before trying again", origin=ORIGIN
            ),
            "wait": {
                "timeout_seconds": config.backoff_seconds,
                "on_timeout": gate,
                "on_failure": gate,
                "result_key": key,
            },
            "transitions": [
                edge(
                    gate,
                    1,
                    {"==": [{"var": f"{key}.reason"}, "budget_spent"]},
                    text="The backoff is over",
                ),
                edge(
                    gate,
                    2,
                    status_in(key, "failed", "aborted"),
                    text="The wait failed",
                ),
            ],
        }
    return emitted
