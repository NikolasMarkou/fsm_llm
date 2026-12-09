"""
Pydantic v2 models for the FSM-LLM reasoning engine.

Defines all data models used throughout the reasoning engine,
with comprehensive validation, type safety, and computed properties.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_serializer,
    field_validator,
)

# ============================================================================
# ENUMS AND CONSTANTS
# ============================================================================


class ConfidenceLevel(str, Enum):
    """Confidence levels for various assessments."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class ProblemDomain(str, Enum):
    """Common problem domains."""

    MATHEMATICS = "mathematics"
    LOGIC = "logic"
    CREATIVE = "creative"
    ANALYTICAL = "analytical"
    SCIENTIFIC = "scientific"
    BUSINESS = "business"
    TECHNICAL = "technical"
    GENERAL = "general"


# ============================================================================
# BASE MODELS
# ============================================================================


class TimestampedModel(BaseModel):
    """Base model with automatic timestamping."""

    model_config = ConfigDict(
        # Enable arbitrary types for datetime
        arbitrary_types_allowed=True,
        # Use enum values in serialization
        use_enum_values=True,
        # Validate assignment
        validate_assignment=True,
        # Unknown input fields are ignored
        extra="ignore",
        # Enable JSON schema generation
        json_schema_extra={"examples": []},
    )

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC timestamp when this model was created",
        json_schema_extra={"example": "2024-01-01T12:00:00Z"},
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def age_seconds(self) -> float:
        """Calculate age in seconds since creation."""
        return (datetime.now(UTC) - self.timestamp).total_seconds()


# ============================================================================
# REASONING PROCESS MODELS
# ============================================================================


class ReasoningTrace(TimestampedModel):
    """
    Complete trace of the reasoning process with comprehensive analytics.
    """

    steps: list[dict[str, Any]] = Field(
        default_factory=list, description="Sequence of reasoning steps taken"
    )

    reasoning_types_used: set[str] = Field(
        default_factory=set,
        description="Types of reasoning employed during the process",
    )

    # DECISION plan-2026-09-29T091843-0051e159/D-002
    # Serialize the set here, as a sorted list, so every writer (model_dump,
    # CLI --output json, --save) gets JSON-native deterministic output. Do NOT
    # teach `redacting_json_default` about sets and do NOT use `default=str`
    # in the JSON writers (D-008 of plan 8b258a25): a set there is redacted.
    @field_serializer("reasoning_types_used")
    def _serialize_reasoning_types(self, value: set[str]) -> list[str]:
        """Dump the reasoning types as a sorted list."""
        return sorted(value)

    final_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Final confidence in the overall reasoning process",
    )

    execution_time_seconds: float | None = Field(
        default=None, ge=0.0, description="Total execution time in seconds"
    )

    context_evolution: list[dict[str, Any]] = Field(
        default_factory=list, description="How context changed throughout reasoning"
    )

    decision_points: list[dict[str, Any]] = Field(
        default_factory=list, description="Key decision points in the reasoning process"
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_steps(self) -> int:
        """Total number of steps in the reasoning process."""
        return len(self.steps)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def unique_states_visited(self) -> list[str]:
        """Get unique states visited during reasoning."""
        states = set()
        for step in self.steps:
            if isinstance(step, dict):
                for key in ("from", "to"):
                    val = step.get(key)
                    if val is not None:
                        s_val = str(val).strip()
                        if s_val:
                            states.add(s_val)
        return sorted(states)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def reasoning_complexity(
        self,
    ) -> Literal["simple", "moderate", "complex", "highly_complex"]:
        """Assess complexity based on steps and reasoning types."""
        if self.total_steps < 5 and len(self.reasoning_types_used) <= 1:
            return "simple"
        elif self.total_steps < 10 and len(self.reasoning_types_used) <= 2:
            return "moderate"
        elif self.total_steps < 20 and len(self.reasoning_types_used) <= 3:
            return "complex"
        else:
            return "highly_complex"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def average_step_time(self) -> float | None:
        """Average time per step if execution time is available."""
        if self.execution_time_seconds is None or self.total_steps == 0:
            return None
        return self.execution_time_seconds / self.total_steps


# ============================================================================
# CLASSIFICATION AND CONTEXT MODELS
# ============================================================================


class ReasoningClassificationResult(TimestampedModel):
    """
    Result of problem classification with comprehensive analysis.
    """

    recommended_type: str = Field(
        ..., min_length=1, description="Primary recommended reasoning type"
    )

    justification: str = Field(
        ..., min_length=0, description="Detailed justification for the recommendation"
    )

    domain: ProblemDomain | str = Field(
        default=ProblemDomain.GENERAL, description="Identified problem domain"
    )

    alternatives: list[str] = Field(
        default_factory=list,
        description="Alternative reasoning approaches that could work",
    )

    confidence: ConfidenceLevel = Field(
        default=ConfidenceLevel.MEDIUM, description="Confidence in the classification"
    )

    complexity_assessment: Literal["low", "medium", "high", "very_high"] = Field(
        default="medium", description="Assessment of problem complexity"
    )

    domain_indicators: list[str] = Field(
        default_factory=list,
        description="Specific indicators that led to domain classification",
    )

    @field_validator("alternatives")
    @classmethod
    def validate_alternatives_unique(cls, v: list[str]) -> list[str]:
        """Ensure alternative reasoning types are unique."""
        return list(dict.fromkeys(v))  # Preserve order while removing duplicates

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_alternatives(self) -> bool:
        """Whether alternative approaches are available."""
        return len(self.alternatives) > 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def classification_summary(self) -> str:
        """Human-readable classification summary."""
        alt_text = (
            f" (with {len(self.alternatives)} alternatives)"
            if self.has_alternatives
            else ""
        )
        return f"{self.recommended_type} reasoning for {self.domain} domain{alt_text}"
