"""Pydantic models and the model and setting rules of the agents package."""

from __future__ import annotations

import math
from typing import Any, TypeVar

from pydantic import BaseModel, Field

from fsm_llm.agents.constants import Defaults
from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.llm import PLACEHOLDER_MODEL, interface_model, resolve_model


def resolve_agent_model(model: str | None = None) -> str:
    """The model an agent uses: *model*, else env ``LLM_MODEL``; never a default.

    Raises ``ModelNotConfiguredError`` when both are unset or blank.

    Do NOT make the ``model`` setting default to ``None`` and resolve later:
    ``config.model`` is read directly at many sites and each needs a concrete string.
    """
    return resolve_model(model)


# ``PLACEHOLDER_MODEL`` (imported above from ``fsm_llm.llm``, its one home) is
# what the ``model`` setting holds where no model was chosen: an agent with an
# injected ``llm_interface`` that states no ``model`` (the interface owns the
# model).
# ``resolve_model`` counts it as unset.


def model_or_placeholder(model: str | None = None) -> str:
    """*model*, else env ``LLM_MODEL``, else ``PLACEHOLDER_MODEL``; never raises.

    The placeholder names nothing and is never sent to a provider.
    """
    try:
        return resolve_agent_model(model)
    except ModelNotConfiguredError:
        return PLACEHOLDER_MODEL


_LimitT = TypeVar("_LimitT", bound="int | None")


# The rules of the settings ``AgentSettings`` shares with ``fsm_llm.meta.MetaBuilderConfig``: one
# function each, so the two models cannot drift (the checks of one limit are those of the other).


def _refuse_bool_number(v: Any) -> Any:
    # Never accept a bool as a number: pydantic coerces `True` to 1, so `temperature=True` would run as a silent 1; it is a caller mistake.
    if isinstance(v, bool):
        raise ValueError("must be a number, not a bool")
    return v


def _bound_int_limit(v: _LimitT) -> _LimitT:
    # An int field stops at `Defaults.MAX_INT_LIMIT` and refuses more, never clamps: `max_iterations=10**5000` was valid and its `repr()` raised in every log line.
    if v is not None and v > Defaults.MAX_INT_LIMIT:
        raise ValueError(f"must be at most {Defaults.MAX_INT_LIMIT}")
    return v


def _check_model(v: str) -> str:
    if not v.strip():
        raise ValueError("model must not be blank")
    return v


def _check_max_tokens(v: int) -> int:
    if v < 1:
        raise ValueError("max_tokens must be at least 1")
    return v


def _check_temperature(v: float) -> float:
    if not (0.0 <= v <= 2.0):
        raise ValueError("temperature must be between 0.0 and 2.0")
    return v


def _check_timeout_seconds(v: float) -> float:
    # NaN passes ``v <= 0`` and inf is no limit at all: both are refused.
    if not math.isfinite(v) or v <= 0:
        raise ValueError("timeout_seconds must be a finite positive number")
    return v


_ModelConfigT = TypeVar("_ModelConfigT", bound=BaseModel)


def config_for_interface(
    config_cls: type[_ModelConfigT],
    llm_interface: Any = None,
    *,
    model_owned_elsewhere: bool = False,
    **fields: Any,
) -> _ModelConfigT:
    """A *config_cls* for an agent that may hold an injected interface.

    With an interface the model is its own ``model`` string, else ``LLM_MODEL``, else
    ``PLACEHOLDER_MODEL``: the interface decides which model answers. Without one,
    ``config_cls(**fields)``. *model_owned_elsewhere* counts as an interface: the caller
    holds a factory it must not call an extra time.
    """
    # Never build `AgentSettings()` eagerly for an agent with an injected interface (with no model it would raise), and read a model from the interface only through `interface_model`.
    if llm_interface is None and not model_owned_elsewhere:
        return config_cls(**fields)
    model = interface_model(llm_interface) or model_or_placeholder()
    return config_cls(**{"model": model, **fields})


# ---------------------------------------------------------------------------
# Pattern-specific models
# ---------------------------------------------------------------------------


class EvaluationResult(BaseModel):
    """Result from an evaluation pass."""

    passed: bool
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    feedback: str = ""
    criteria_met: list[str] = Field(default_factory=list)


class ChainStep(BaseModel):
    """A step definition for prompt chaining.

    ``gate`` names a tool of the agent's registry that judges the step result (``agents.host_tools``);
    a step with none is not gated.
    """

    step_id: str
    name: str
    extraction_instructions: str
    response_instructions: str
    gate: str | None = None

    # extra="forbid": a removed spelling must raise, not be dropped, or the
    # step would run with no gate.
    model_config = {"extra": "forbid"}
