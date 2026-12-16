"""
Pydantic models for the agents package.
"""

from __future__ import annotations

import math
from typing import Any, TypeVar

from pydantic import BaseModel, Field

from fsm_llm.agents.constants import Defaults
from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.llm import PLACEHOLDER_MODEL, interface_model, resolve_model


def resolve_agent_model(model: str | None = None) -> str:
    """The model an agent uses: *model*, else env ``LLM_MODEL``; never a default.

    Interface contract (callers: the ``model`` default factory of ``AgentSettings`` and
    ``MetaBuilderConfig`` and ``model_or_placeholder``):
        - A non-empty *model* wins. Otherwise a non-blank ``LLM_MODEL`` (read
          now, stripped). Always returns a non-empty string.
        - Raises ``ModelNotConfiguredError`` (an ``FSMError`` and a
          ``ValueError``) when both are unset; pydantic lets a
          ``default_factory`` exception propagate, so ``AgentSettings()`` raises
          it too. An agent that holds an injected ``llm_interface`` does not
          come here: see ``config_for_interface``.

    # DECISION plan-2026-09-29T103145-06a5ec0a/D-013
    Do NOT make the ``model`` setting default to ``None`` and resolve later:
    ``config.model`` is read directly at more than 20 sites (native_fc,
    SelfConsistency, ReasoningReact, meta builder, log lines),
    and every one of them needs a concrete string.
    """
    return resolve_model(model)


# ``PLACEHOLDER_MODEL`` (imported above from ``fsm_llm.llm``, its one home) is
# what the ``model`` setting holds where no model was chosen: an agent with an
# injected ``llm_interface`` that states no ``model`` (the interface owns the
# model).
# ``resolve_model`` counts it as unset.


def model_or_placeholder(model: str | None = None) -> str:
    """*model*, else env ``LLM_MODEL``, else ``PLACEHOLDER_MODEL``; never raises.

    Interface contract (callers: ``config_for_interface``): for a config that must hold a model string although the
    model is owned elsewhere (an injected interface) or is not
    used at all (validating a template). Where an agent is really built from a
    config, ``AgentSettings()`` and ``resolve_agent_model`` keep raising
    ``ModelNotConfiguredError``. The placeholder names nothing and is never
    sent to a provider.
    """
    try:
        return resolve_agent_model(model)
    except ModelNotConfiguredError:
        return PLACEHOLDER_MODEL


_LimitT = TypeVar("_LimitT", bound="int | None")


# The rules of the settings ``AgentSettings`` shares with ``fsm_llm.meta.MetaBuilderConfig``: one
# function each, so the two models cannot drift (the checks of one limit are those of the other).


def _refuse_bool_number(v: Any) -> Any:
    # DECISION plan-2026-11-06T093029-0068b055/D-020: do NOT accept a bool
    # as a number. ``True`` is an ``int`` subclass and pydantic coerces it
    # to 1 / 1.0, so ``temperature=True`` or ``max_iterations=True`` would
    # run as a silent 1; it is a caller mistake, not a value. Digit strings
    # and integral floats still coerce as before.
    if isinstance(v, bool):
        raise ValueError("must be a number, not a bool")
    return v


def _bound_int_limit(v: _LimitT) -> _LimitT:
    # DECISION plan-2026-11-06T093029-0068b055/D-030 (extends D-020,
    # step 12.35): an int field stops at ``Defaults.MAX_INT_LIMIT``, the bound
    # ``require_int_limit`` puts on every constructor limit. Do NOT accept
    # more: ``max_iterations=10**5000`` was valid and its ``repr()`` raised
    # (the 4300-digit conversion limit), as did every log line and JSON
    # dump of the config. Do NOT clamp (a refusal tells the caller);
    # ``auto_summarize_after`` is already capped far below this.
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
    """A *config_cls* for an agent that may hold an injected interface; *fields* are set on it.

    Interface contract (callers: ``Agent`` and ``MetaBuilderAgent``, the
    meta-builder executable):
        - ``config_cls``: a model with a ``model`` field (``AgentSettings``, ``MetaBuilderConfig``).
        - ``llm_interface``: the interface injected into the agent, or ``None``.
        - ``model_owned_elsewhere``: the caller holds an interface it has not
          built yet (a ``RunContext.llm_factory``, which must not be called an
          extra time); it counts as an interface for the model only.
        - No interface and not owned elsewhere: ``config_cls(**fields)``, which raises
          ``ModelNotConfiguredError`` when no ``LLM_MODEL`` is set and *fields* name no model.
        - An interface: its own ``model`` string, else ``LLM_MODEL`` when set,
          else ``PLACEHOLDER_MODEL``; never raises for the model, because the
          interface, not this config, decides which model answers. A ``model`` in *fields* wins.
    """
    # DECISION plan-2026-11-12T073150-d454fd62/D-005
    # Do NOT build ``AgentSettings()`` eagerly for an agent that holds an injected
    # interface: with no built-in model it would raise for a user test that
    # passes only a double. Do NOT read a model from the interface any other
    # way than ``interface_model`` (a mock attribute is not a model).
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
