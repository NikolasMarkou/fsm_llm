"""The configuration model of the ``wait`` form: a state that waits for a notice (``State.wait``).

A ``wait`` state stops the run until a NOTICE arrives from outside the graph or a deadline
passes, records it under ``result_key`` and routes on that record. Core only LOADS it, and a
model-written document may not hold one (G5, V7). The fields:

- ``notice`` or ``notices`` (1 to ``WAIT_MAX_NOTICES`` distinct names, collected in arrival
  order until ``mode`` is met: ``"any"``, ``"all"`` (default) or ``{"count": n}``), or NEITHER
  for a pure-deadline wait, which needs the timeout pair and takes no payload.
- ``correlation_key``: the context key whose value the correlation of a notice must equal.
- ``returns``: ``{parent key: output}``; a parent key is public, never internal; an output is
  ``value`` (the payload) or ``value.<field>``; with ``notices`` only ``value`` (the list of
  ``{notice, payload}`` entries).
- ``on_failure`` (required), and ``timeout_seconds`` with ``on_timeout`` (both or neither): a
  spent deadline ends the wait ``failed/budget_spent``, checked lazily (no timer, no thread).
"""

from __future__ import annotations

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from .kinds import (
    ResultKey,
    StateId,
    check_record_keys,
    check_result_key,
    checked_public_names,
)
from .limits import (
    ASCII_IDENTIFIER_PATTERN,
    DEFAULT_WAIT_RESULT_KEY,
    SYNTHESIZE_KEY_MAX_LENGTH,
    WAIT_MAX_NOTICES,
    WAIT_MAX_TIMEOUT_SECONDS,
    WAIT_NOTICE_MAX_LENGTH,
)

__all__ = ["WaitStateConfig"]

#: The record field that holds the payload of a notice: an output of ``returns`` is it, or one of
#: its keys (``value.<field>``).
_PAYLOAD = "value"


def _is_output(name: str) -> bool:
    """``value``, or ``value.<field>`` with a field that is not empty."""
    head, dot, field = name.partition(".")
    return head == _PAYLOAD and (not dot or bool(field))


_NoticeName = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=WAIT_NOTICE_MAX_LENGTH,
        pattern=ASCII_IDENTIFIER_PATTERN,
    ),
]


class WaitStateConfig(BaseModel):
    """The work of a ``wait`` state (``State.wait``): wait for its notice or notices, then route.

    See the module contract for the fields and their rules. Frozen; extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    notice: str | None = Field(
        default=None,
        min_length=1,
        max_length=WAIT_NOTICE_MAX_LENGTH,
        pattern=ASCII_IDENTIFIER_PATTERN,
    )
    notices: list[_NoticeName] | None = Field(
        default=None, min_length=1, max_length=WAIT_MAX_NOTICES
    )
    mode: str | dict[str, int] | None = None
    correlation_key: str | None = Field(
        default=None, min_length=1, max_length=SYNTHESIZE_KEY_MAX_LENGTH
    )
    returns: dict[str, str] = Field(default_factory=dict)
    on_failure: StateId
    timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        le=WAIT_MAX_TIMEOUT_SECONDS,
        strict=True,
        allow_inf_nan=False,
    )
    on_timeout: str | None = Field(
        default=None, min_length=1, max_length=100, pattern=ASCII_IDENTIFIER_PATTERN
    )
    result_key: ResultKey = DEFAULT_WAIT_RESULT_KEY

    @field_validator("mode", mode="before")
    @classmethod
    def _validate_mode(cls, value: object) -> object:
        if value is None or value in ("any", "all"):
            return value
        count = value.get("count") if isinstance(value, dict) else None
        if isinstance(value, dict) and set(value) == {"count"} and type(count) is int:
            return value
        raise ValueError(
            "wait mode must be 'any', 'all' or {'count': n} with a whole number n"
        )

    @field_validator("correlation_key", mode="before")
    @classmethod
    def _validate_correlation_key(cls, value: object) -> object:
        if value is not None:
            checked_public_names([value], argument="wait correlation_key")
        return value

    # A notice payload reaches the context only through these declared public names: no internal parent key, only `value` and `value.<field>`, and its own validator.
    @field_validator("returns", mode="before")
    @classmethod
    def _validate_returns(cls, value: object) -> object:
        if not isinstance(value, dict):
            raise ValueError(
                f"wait returns must be a mapping, not {type(value).__name__}"
            )
        checked_public_names(list(value), argument="wait returns")
        outputs = checked_public_names(list(value.values()), argument="wait returns")
        if not all(_is_output(output) for output in outputs):
            raise ValueError(
                "wait returns may name only the outputs 'value' and 'value.<field>' "
                "(the payload of the notice, or one key of it)"
            )
        return value

    @property
    def is_multi(self) -> bool:
        """True for the several-notice form (``notices``)."""
        return self.notices is not None

    @property
    def notice_names(self) -> tuple[str, ...]:
        """The name or names this state waits for."""
        if self.notices is not None:
            return tuple(self.notices)
        return () if self.notice is None else (self.notice,)

    @property
    def needed(self) -> int:
        """How many distinct notices complete the state: 1 for the single form."""
        if self.notices is None or self.mode == "any":
            return 1
        if isinstance(self.mode, dict):
            return self.mode["count"]
        return len(self.notices)

    @model_validator(mode="after")
    def _validate_config(self) -> WaitStateConfig:
        notice_forms = (self.notice is not None) + (self.notices is not None)
        if notice_forms > 1:
            raise ValueError("wait needs exactly one of notice and notices")
        if notice_forms == 0:
            # A wait suspends until a notice OR a deadline. No notice: it is a pure deadline,
            # so timeout_seconds and on_timeout are required and there is no payload to
            # return or correlate.
            if self.timeout_seconds is None or self.on_timeout is None:
                raise ValueError(
                    "a wait with no notice needs timeout_seconds and on_timeout "
                    "(it suspends until a deadline)"
                )
            if self.returns or self.correlation_key is not None:
                raise ValueError(
                    "a wait with no notice has no payload to return or correlate"
                )
        elif self.notices is None:
            if self.mode is not None:
                raise ValueError("wait mode is for the notices form")
        else:
            if len(set(self.notices)) != len(self.notices):
                raise ValueError("wait notices must be distinct")
            if not 1 <= self.needed <= len(self.notices):
                raise ValueError(
                    "wait mode count must be from 1 to the number of notices"
                )
            if set(self.returns.values()) - {_PAYLOAD}:
                raise ValueError(
                    "wait returns of the notices form may name only the output 'value' "
                    "(the list of notice and payload entries in arrival order)"
                )
        if (self.timeout_seconds is None) != (self.on_timeout is None):
            raise ValueError("wait timeout_seconds and on_timeout go together")
        check_result_key("wait", self.result_key)
        check_record_keys(
            "wait",
            self.result_key,
            {*self.returns, self.correlation_key},
            "the correlation key or a return key",
        )
        return self
