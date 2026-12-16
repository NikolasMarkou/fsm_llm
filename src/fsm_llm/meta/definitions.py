"""Pydantic models of the meta-builder: its profile, config, result and draft.

The rules of the settings ``MetaBuilderConfig`` shares with the agents' ``AgentSettings`` are the
functions of ``fsm_llm.agents.definitions``: one function each, so the two models cannot drift.
"""

from __future__ import annotations

from enum import Enum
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
from fsm_llm.core.codes import Status
from fsm_llm.core.results import RunResult
from fsm_llm.meta.constants import MetaDefaults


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
    compiled from (``""`` when none is stored: the edit lane then reads the compiled artifact);
    ``requirements`` are the stored request lines, ``warnings`` the check warnings of the build.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_type: ArtifactType
    artifact: dict[str, Any]
    spec: str = ""
    requirements: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    is_valid: bool = True
    repair_rounds_used: int = 0
