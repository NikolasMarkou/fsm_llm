"""
Pydantic models for the agents package.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import Enum
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from fsm_llm.agents.constants import Defaults, MetaDefaults
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.core.results import RunResult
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
# model), and the second validation pass of ``AgentArtifactBuilder._config_problems``.
# ``resolve_model`` counts it as unset.


def model_or_placeholder(model: str | None = None) -> str:
    """*model*, else env ``LLM_MODEL``, else ``PLACEHOLDER_MODEL``; never raises.

    Interface contract (callers: ``config_for_interface``, ``SwarmAgent`` and
    its executable): for a config that must hold a model string although the
    model is owned elsewhere (an injected interface, member agents) or is not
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


# The rules of the settings a config shares with ``MetaBuilderConfig``: one function each, so the
# two models cannot drift (the checks of one limit are the checks of the other).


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
    """A step definition for prompt chaining."""

    step_id: str
    name: str
    extraction_instructions: str
    response_instructions: str
    validation_fn: Callable[[dict[str, Any]], bool] | None = Field(
        default=None, exclude=True
    )

    model_config = {"arbitrary_types_allowed": True}


# ---------------------------------------------------------------------------
# Meta-builder models
# ---------------------------------------------------------------------------


class ArtifactType(str, Enum):
    """Type of artifact the meta-builder can build."""

    FSM = "fsm"
    WORKFLOW = "workflow"
    AGENT = "agent"


class BuildProgress(BaseModel):
    """Progress tracking for artifact building."""

    total_required: int = 0
    completed: int = 0
    missing: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def percentage(self) -> float:
        if self.total_required == 0:
            return 0.0
        return (self.completed / self.total_required) * 100.0

    @property
    def is_complete(self) -> bool:
        return len(self.missing) == 0 and self.total_required > 0


class MetaBuilderConfig(BaseModel):
    """Configuration of the meta-builder agent: the settings it reads and no others.

    ``model``, ``temperature`` and ``max_tokens`` configure the conversation's
    LLM interface; ``timeout_seconds`` is its per-request timeout;
    ``max_turns`` caps ``send`` calls; ``max_repair_rounds`` and ``max_repair_seconds`` bound
    the repair loop of an FSM build.

    A standalone model (plan f2de25c6 D-016) with fields of its own. It is
    ``extra="forbid"``: every setting of an agent that the meta-builder never reads
    (``max_iterations``, ``instructions``, ``enable_prompt_cache``, ``max_history_size``,
    ``transition_config``, ``output_schema``, ``reflect_every_n``, ``auto_summarize_after``,
    ``verification_fn``, ``force_final_tool``) is refused by name, whatever its value.
    """

    model_config = ConfigDict(extra="forbid")

    model: str = Field(default_factory=resolve_agent_model)
    """litellm model id. Default: env ``LLM_MODEL`` at construction; unset
    raises ``ModelNotConfiguredError`` (there is no built-in model)."""

    timeout_seconds: float = Defaults.TIMEOUT_SECONDS
    temperature: float = MetaDefaults.TEMPERATURE
    max_tokens: int = MetaDefaults.MAX_TOKENS
    max_turns: int = MetaDefaults.MAX_TURNS
    # The repair loop of an FSM build: at most this many further build calls after the first,
    # none after ``max_repair_seconds`` is spent (0 rounds: one call, as before).
    max_repair_rounds: int = Field(
        default_factory=lambda: MetaDefaults.MAX_REPAIR_ROUNDS, ge=0
    )
    max_repair_seconds: float = Field(default=MetaDefaults.MAX_REPAIR_SECONDS, gt=0)

    @field_validator("timeout_seconds", "temperature", "max_tokens", mode="before")
    @classmethod
    def refuse_bool_number(cls, v: Any) -> Any:
        return _refuse_bool_number(v)

    @field_validator("max_tokens")
    @classmethod
    def bound_int_limit(cls, v: int) -> int:
        return _bound_int_limit(v)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        return _check_model(v)

    @field_validator("max_tokens")
    @classmethod
    def validate_max_tokens(cls, v: int) -> int:
        return _check_max_tokens(v)

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        return _check_temperature(v)

    @field_validator("timeout_seconds")
    @classmethod
    def validate_timeout_seconds(cls, v: float) -> float:
        return _check_timeout_seconds(v)

    @field_validator("max_turns")
    @classmethod
    def validate_max_turns(cls, v: int) -> int:
        if v < 1:
            raise ValueError("max_turns must be at least 1")
        return v


class MetaBuilderResult(BaseModel):
    """Result of a meta-builder session.

    A standalone model (plan f2de25c6 D-016) with fields of its own: it holds
    the build and how it ended, and nothing of an agent trace. ``status`` is how the session
    ended (``success`` is derived from it, so ``MetaBuilderResult(success=...)`` is refused);
    ``run_result()`` projects it onto the core ``RunResult`` envelope.
    """

    model_config = ConfigDict(extra="forbid")

    answer: str = ""
    status: Status = Status.OK
    artifact_type: ArtifactType = ArtifactType.FSM
    artifact: dict[str, Any] = Field(default_factory=dict)
    artifact_json: str = ""
    is_valid: bool = Field(
        default=True,
        description=(
            "For fsm artifacts: the artifact loads as an FSMDefinition and passes "
            "the real check. For workflow and agent artifacts: the compiled "
            "executable document passes the executable check (it loads and every "
            "name resolves; it is not proven to give a good answer)."
        ),
    )
    validation_errors: list[str] = Field(default_factory=list)
    validation_warnings: list[str] = Field(
        default_factory=list,
        description=(
            "For fsm artifacts: the warnings of the real check (a state that does not wait "
            "for its data, a state that says nothing, ...). They do not make the build invalid."
        ),
    )
    repair_rounds_used: int = Field(
        default=0,
        description="The repair rounds (extra build calls) the build spent; 0 for no repair.",
    )
    repair_seconds: float = Field(
        default=0.0, description="Seconds the build call and its repair rounds took."
    )
    conversation_turns: int = 0
    final_context: dict[str, Any] = Field(default_factory=dict)
    """The artifact, its type and the verdict of the check, as the session ended with them."""

    @property
    def success(self) -> bool:
        """True exactly when the session ended ``ok`` (derived from ``status``)."""
        return self.status is Status.OK

    def run_result(self) -> RunResult:
        """This result as the core ``RunResult`` envelope.

        ``status`` is ``failed`` for an invalid artifact whatever ``status`` says; ``answer``
        carries over; ``outputs`` holds ``artifact`` and ``artifact_type``; ``detail`` holds
        ``is_valid`` and ``validation_errors`` and the three facts of an agent run the envelope
        has always carried for this result (``stop_reason`` none, ``iterations_used`` 0,
        ``tools_used`` empty: a build is no tool loop).
        """
        return RunResult(
            status=self.status if self.is_valid else Status.FAILED,
            outputs={
                "artifact": self.artifact,
                "artifact_type": self.artifact_type.value,
            },
            answer=self.answer,
            detail={
                "stop_reason": None,
                "iterations_used": 0,
                "tools_used": [],
                "is_valid": self.is_valid,
                "validation_errors": list(self.validation_errors),
            },
        )

    def __str__(self) -> str:
        return self.answer


class MetaDraft(BaseModel):
    """The draft a meta-builder session holds, as ``MetaBuilderAgent.get_draft`` returns it.

    A read-only copy: the model is frozen and ``artifact`` is a deep copy, so changing either
    never changes the session. ``spec`` is the model's own spec text the current artifact was
    compiled from (``""`` when none is stored: ``refine`` then shows the compiled artifact);
    ``requirements`` are the stored request lines, ``warnings`` the check warnings of the build.
    The same fields go back in through ``MetaBuilderAgent.adopt``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_type: ArtifactType
    artifact: dict[str, Any]
    spec: str = ""
    requirements: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    is_valid: bool = True
    repair_rounds_used: int = 0
