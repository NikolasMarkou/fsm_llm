"""The configuration model of the ``wait`` form: a state that waits for a notice (``State.wait``).

Interface contract:

- ``WaitStateConfig`` (frozen, extras refused; definition version 5.0). A ``wait`` state stops
  the run until a NOTICE of its name arrives from outside the graph, records it under
  ``result_key`` and routes on that record. Fields:

  - ``notice`` (required): the name of the notice, an ASCII identifier
    (``ASCII_IDENTIFIER_PATTERN``) of at most ``WAIT_NOTICE_MAX_LENGTH`` characters.
  - ``correlation_key`` (optional): the context key whose value the correlation of a notice
    must equal for this state to take it. A public, non-reserved, non-secret key name, the
    rule of a call's ``choose.key``; the state READS it (``KindSpec.read_keys``).
  - ``returns``: ``{parent key: output}``. A parent key is a public, non-reserved, non-secret
    name and never an internal one. An output is ``value`` (the whole payload of the notice)
    or ``value.<field>`` (one key of a payload that is an object; the rest of the name is one
    key, not a path), the outputs of a tool a ``call`` state applies.
  - ``on_failure`` (required): a state id one transition of the state reaches (the kind's
    ``check_state``).
  - ``result_key`` (default ``wait_result``): the public, non-reserved key the record is
    written to; none of the return keys and not the correlation key. The pipeline makes it
    handler-only (``KindSpec.result_key``).

  A bad field raises pydantic's ``ValidationError``; the model reads no context, clock or
  model. There is no timeout: a wait waits until its notice arrives or the host cancels the run
  (plan 9ee64bbc D-009). Core only LOADS it: the loader judges the state's edges by the
  result-edge rule of ``core/kind_call.py`` (``wait_check_definition``), and a model-written
  document may not hold a wait state (G5 through ``KindSpec.raw_declared_targets``, V7).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .kinds import checked_public_names, is_public_result_key
from .limits import (
    ASCII_IDENTIFIER_PATTERN,
    DEFAULT_WAIT_RESULT_KEY,
    SYNTHESIZE_KEY_MAX_LENGTH,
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


class WaitStateConfig(BaseModel):
    """The work of a ``wait`` state (``State.wait``): wait for one notice, then route.

    See the module contract for the fields and their rules. Frozen; extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    notice: str = Field(
        min_length=1,
        max_length=WAIT_NOTICE_MAX_LENGTH,
        pattern=ASCII_IDENTIFIER_PATTERN,
    )
    correlation_key: str | None = Field(
        default=None, min_length=1, max_length=SYNTHESIZE_KEY_MAX_LENGTH
    )
    returns: dict[str, str] = Field(default_factory=dict)
    on_failure: str = Field(
        min_length=1, max_length=100, pattern=ASCII_IDENTIFIER_PATTERN
    )
    result_key: str = Field(
        default=DEFAULT_WAIT_RESULT_KEY,
        min_length=1,
        max_length=SYNTHESIZE_KEY_MAX_LENGTH,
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

    @model_validator(mode="after")
    def _validate_config(self) -> WaitStateConfig:
        if not is_public_result_key(self.result_key):
            raise ValueError(
                f"wait result_key {self.result_key!r} must be a public, "
                "non-reserved context key"
            )
        if self.result_key in {*self.returns, self.correlation_key}:
            raise ValueError(
                "wait result_key cannot be the correlation key or a return key"
            )
        return self
