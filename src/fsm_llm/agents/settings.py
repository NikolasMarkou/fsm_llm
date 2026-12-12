"""``AgentSettings``: the validated settings an ``Agent`` runs with (plan f2de25c6 step 7.2, D-046).

Interface contract (private to ``agents``: not exported, no host builds one; ``Agent(model=, temperature=, ...)`` is
how a host gives a setting and ``Agent.config`` is what it reads back):

- ``AgentSettings(**fields)``: a frozen-by-convention pydantic record of the fourteen settings of a run (``model``,
  ``max_iterations``, ``timeout_seconds``, ``temperature``, ``max_tokens``, ``output_schema``, ``transition_config``,
  ``max_history_size``, ``enable_prompt_cache``, ``reflect_every_n``, ``auto_summarize_after``, ``verification_fn``,
  ``force_final_tool``, ``instructions``). An unknown field is refused (``extra="forbid"``). A bad value raises
  ``pydantic.ValidationError`` (a ``ValueError``): a bool where a number is wanted, an int over
  ``Defaults.MAX_INT_LIMIT``, a blank model, a non-finite or non-positive ``timeout_seconds``, a temperature outside
  0..2, an ``output_schema`` that is no pydantic model. No ``model`` and no ``LLM_MODEL`` raises
  ``ModelNotConfiguredError`` (use ``config_for_interface`` where an injected interface owns the model).
- ``settings.updated(**fields) -> AgentSettings``: a validated copy with *fields* applied (``model_copy(update=)``
  would not validate); the original is not changed.

The rules are the ones the old config model of agents held (D-046) and ``MetaBuilderConfig`` still shares (one function each in
``definitions``: ``_refuse_bool_number``, ``_bound_int_limit``, ``_check_model``, ``_check_max_tokens``,
``_check_temperature``, ``_check_timeout_seconds``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from fsm_llm.agents.constants import Defaults
from fsm_llm.agents.definitions import (
    _bound_int_limit,
    _check_max_tokens,
    _check_model,
    _check_temperature,
    _check_timeout_seconds,
    _refuse_bool_number,
    resolve_agent_model,
)

__all__ = ["AgentSettings"]


class AgentSettings(BaseModel):
    """The settings of an ``Agent`` run (see the module docstring)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    model: str = Field(default_factory=resolve_agent_model)
    max_iterations: int = Defaults.MAX_ITERATIONS
    timeout_seconds: float = Defaults.TIMEOUT_SECONDS
    temperature: float = Defaults.TEMPERATURE
    max_tokens: int = Defaults.MAX_TOKENS
    """Maximum tokens per LLM response, not the token budget of the run."""
    output_schema: type | None = Field(default=None, exclude=True)
    """A pydantic model class: the answer is validated against it (``Agent.parsed``)."""
    transition_config: Any = Field(default=None, exclude=True)
    """A ``TransitionEvaluatorConfig`` for the run's ``API``; ``None`` is the core default."""
    max_history_size: int | None = None
    """Cap on the conversation history kept per turn; ``None`` is the core ``API`` default."""
    enable_prompt_cache: bool = False
    """Forward ``caching=True`` to the interface ``Agent`` builds (refused beside ``llm_interface=``)."""
    reflect_every_n: int | None = None
    """Think turns between reflection notes of the ``react`` family (its ``reflect`` variant); ``None`` disables it."""
    auto_summarize_after: int | None = None
    """Observation count after which the summarizer handler condenses them; below ``MAX_OBSERVATIONS``."""
    verification_fn: Callable[..., Any] | None = Field(default=None, exclude=True)
    """``(answer, context) -> bool | dict``, read by the ``verify`` state of ``verified_react`` (``verify_steps``); ``None`` accepts every answer."""
    force_final_tool: str | None = None
    """The tool ``native_fc`` calls once after its loop when the loop never called it."""
    instructions: str | None = Field(
        default=None, max_length=Defaults.MAX_INSTRUCTIONS_LENGTH
    )
    """Standing instructions prefixed to every non-empty prompt instruction of the file's FSM; they share the
    5000-char slot budget of core with the tool catalogue."""

    def updated(self, **fields: Any) -> AgentSettings:
        """A validated copy of this record with *fields* applied (see the module docstring)."""
        current = {name: getattr(self, name) for name in type(self).model_fields}
        return type(self)(**{**current, **fields})

    @field_validator(
        "max_iterations",
        "timeout_seconds",
        "temperature",
        "max_tokens",
        "max_history_size",
        "reflect_every_n",
        "auto_summarize_after",
        mode="before",
    )
    @classmethod
    def refuse_bool_number(cls, v: Any) -> Any:
        return _refuse_bool_number(v)

    @field_validator(
        "max_iterations", "max_tokens", "max_history_size", "reflect_every_n"
    )
    @classmethod
    def bound_int_limit(cls, v: int | None) -> int | None:
        return _bound_int_limit(v)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        return _check_model(v)

    @field_validator("max_history_size", "reflect_every_n", "auto_summarize_after")
    @classmethod
    def validate_optional_positive(cls, v: int | None) -> int | None:
        if v is not None and v < 1:
            raise ValueError("value must be a positive integer when set")
        return v

    @field_validator("auto_summarize_after")
    @classmethod
    def validate_auto_summarize_after(cls, v: int | None) -> int | None:
        # Observations are pruned to MAX_OBSERVATIONS: a threshold at or above
        # it never fires.
        if v is not None and v >= Defaults.MAX_OBSERVATIONS:
            raise ValueError(
                f"auto_summarize_after must be below {Defaults.MAX_OBSERVATIONS} "
                "(the observation list never grows past it)"
            )
        return v

    @field_validator("max_iterations")
    @classmethod
    def validate_max_iterations(cls, v: int) -> int:
        if v < 1:
            raise ValueError("max_iterations must be at least 1")
        return v

    @field_validator("max_tokens")
    @classmethod
    def validate_max_tokens(cls, v: int) -> int:
        return _check_max_tokens(v)

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        return _check_temperature(v)

    @field_validator("force_final_tool")
    @classmethod
    def validate_force_final_tool(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("force_final_tool must be a non-empty tool name when set")
        return v

    @field_validator("output_schema")
    @classmethod
    def validate_output_schema(cls, v: type | None) -> type | None:
        if v is not None and not (isinstance(v, type) and issubclass(v, BaseModel)):
            raise ValueError("output_schema must be a Pydantic BaseModel subclass")
        return v

    @field_validator("timeout_seconds")
    @classmethod
    def validate_timeout_seconds(cls, v: float) -> float:
        return _check_timeout_seconds(v)
