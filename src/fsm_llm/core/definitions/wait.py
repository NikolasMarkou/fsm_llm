"""The configuration model of the ``wait`` form: a state that waits for a notice (``State.wait``).

Interface contract:

- ``WaitStateConfig`` (frozen, extras refused; definition version 5.0). A ``wait`` state stops
  the run until a NOTICE of its name arrives from outside the graph, records it under
  ``result_key`` and routes on that record. Fields:

  - ``notice``: the name of the notice, an ASCII identifier (``ASCII_IDENTIFIER_PATTERN``) of
    at most ``WAIT_NOTICE_MAX_LENGTH`` characters. Exactly one of ``notice`` and ``notices``, or
    NEITHER for a pure-deadline wait (gospel 2.3: a wait suspends until a notice OR a deadline);
    that form requires ``timeout_seconds`` and ``on_timeout`` and takes no payload (no
    ``returns`` and no ``correlation_key``).
  - ``notices``: 1 to ``WAIT_MAX_NOTICES`` DISTINCT names of that shape, the several-notice form
    (plan b437dce8 step 6). The state collects the first matching notice of each name, in
    arrival order, until ``mode`` is met. The ``correlation_key`` rule applies to every notice.
  - ``mode`` (``notices`` only): ``"any"`` (one notice), ``"all"`` (every name; the default) or
    ``{"count": n}`` (``n`` names, 1 to the length of ``notices``).
  - ``correlation_key`` (optional): the context key whose value the correlation of a notice
    must equal for this state to take it. A public, non-reserved, non-secret key name, the
    rule of a call's ``choose.key``; the state READS it (``KindSpec.read_keys``).
  - ``returns``: ``{parent key: output}``. A parent key is a public, non-reserved, non-secret
    name and never an internal one. An output is ``value`` (the whole payload of the notice)
    or ``value.<field>`` (one key of a payload that is an object; the rest of the name is one
    key, not a path), the outputs of a tool a ``call`` state applies. With ``notices`` the only
    output is ``value``: the list of ``{notice, payload}`` entries in arrival order.
  - ``on_failure`` (required): a state id one transition of the state reaches (the kind's
    ``check_state``).
  - ``timeout_seconds`` and ``on_timeout`` (plan b437dce8 step 7, D-003, D-013; both or neither):
    a finite number above 0, at most ``WAIT_MAX_TIMEOUT_SECONDS``, and the state id the wait goes
    to when that long passed with its notices not met; the state must be one transition of the
    state reaches (the kind's ``check_state``). The engine writes a wall-clock ``deadline`` into
    the ``running`` record on arrival and checks it lazily, whenever the run is touched (no timer,
    no thread): a spent deadline ends the wait ``failed/budget_spent`` (the partial list of a
    several-notice wait kept as ``value``), and the loader requires the edge to ``on_timeout`` to
    WIN on that record, the edge to ``on_failure`` on the other failures.
  - ``result_key`` (default ``wait_result``): the public, non-reserved key the record is
    written to; none of the return keys and not the correlation key. The pipeline makes it
    handler-only (``KindSpec.result_key``).

  The model also gives ``notice_names`` (the names, one or several), ``is_multi`` and ``needed``
  (how many notices complete the state). A bad field raises pydantic's ``ValidationError``; the
  model reads no context, clock or model. With no timeout a wait waits until its notice arrives
  or the host cancels the run (plan 9ee64bbc D-009). Core only LOADS it: the loader judges the
  state's edges by the result-edge rule of ``core/kind_call.py`` (``wait_edge_rule``), and a
  model-written document may not hold a wait state (G5 through
  ``KindSpec.raw_declared_targets``, V7).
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

    # DECISION plan-2026-12-11T071623-9ee64bbc/D-027
    # A notice is data any caller of `notify` sends, so its payload reaches the context only
    # through these declared names. Do NOT admit an internal parent key (the `call` form's
    # transcript exception, `kinds.transcript_return_problem`: an internal key is where a
    # framework flag such as the approval grant lives), do NOT accept an output other than
    # `value` and `value.<field>`, and do NOT reuse the `call` validator to save lines.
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
            # Gospel 2.3: a wait suspends until a notice OR a deadline. No notice: it is a pure
            # deadline, so timeout_seconds and on_timeout are required and there is no payload
            # to return or correlate.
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
