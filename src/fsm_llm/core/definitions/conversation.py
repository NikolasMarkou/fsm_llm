"""The configuration model of the ``conversation`` form: one turn with a person."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fsm_llm.constants import RESERVED_PUBLIC_CONTEXT_KEYS, has_internal_prefix

from .classification import ClassificationExtractionConfig
from .extraction import FieldExtractionConfig
from .kinds import check_result_key
from .limits import STATE_TEXT_MAX_LENGTH, SYNTHESIZE_KEY_MAX_LENGTH

__all__ = ["ConversationStateConfig"]


class ConversationStateConfig(BaseModel):
    """The work of a conversation state (``State.conversation``): extract, route, reply.

    ``response_instructions`` left out gives the default reply prompt and ``""`` a silent
    state; ``say`` replies with a static text instead. Frozen; extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    purpose: str = Field(
        ...,
        description="What should be accomplished in this state",
        min_length=1,
        max_length=500,
    )
    extraction_instructions: str | None = Field(
        None,
        description="Instructions for data extraction in this state",
        max_length=5000,
    )
    response_instructions: str | None = Field(
        None,
        description="Instructions for response generation in this state",
        max_length=5000,
    )
    required_context_keys: list[str] | None = Field(
        default=None, description="Context keys that should be collected"
    )
    extraction_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        description=(
            "Number of refinement extraction passes when confidence is low "
            "or required_context_keys are missing. 0 disables multi-pass."
        ),
    )
    extraction_confidence_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum confidence for extraction to be accepted without retry. "
            "0.0 disables confidence-based retry (only missing-key retry applies)."
        ),
    )
    field_extractions: list[FieldExtractionConfig] | None = Field(
        default=None,
        description=(
            "Targeted field extractions to run after bulk extraction. "
            "Each entry extracts a single named field with custom instructions, "
            "dynamic context selection, and validation rules."
        ),
    )
    classification_extractions: list[ClassificationExtractionConfig] | None = Field(
        default=None,
        description=(
            "Classification-based extractions to run during Pass 1. "
            "Each entry classifies user input into predefined categories "
            "and stores the result in context for transition evaluation."
        ),
    )
    say: str | None = Field(
        default=None,
        description=(
            "Static text shown to the user on this state with no model call (plain "
            "text, no template)."
        ),
        min_length=1,
        max_length=STATE_TEXT_MAX_LENGTH,
    )

    result_key: str | None = Field(
        default=None,
        min_length=1,
        max_length=SYNTHESIZE_KEY_MAX_LENGTH,
        description=(
            "Public context key each turn of this state writes its record to before the "
            "state routes: ok, or failed when the extraction call failed, with the names "
            "of the extracted keys. None writes none (a record is shown to every later prompt)."
        ),
    )

    @model_validator(mode="after")
    def _validate_conversation(self) -> ConversationStateConfig:
        """Refuse two reply sources and a name that can never be extracted."""
        if self.say is not None and self.response_instructions is not None:
            raise ValueError(
                "say and response_instructions are two reply sources: a state sets one "
                "(say is static text, no model call)"
            )
        if self.result_key is not None:
            check_result_key("conversation", self.result_key)
        fields = [c.field_name for c in self.field_extractions or []]
        classified = [c.field_name for c in self.classification_extractions or []]
        # Per list, never across the two: an extraction named like a classification field is its below-threshold fallback (`state_kinds._conversation_minted_keys`).
        for channel, names in (
            ("field_extractions", fields),
            ("classification_extractions", classified),
        ):
            duplicates = sorted({name for name in names if names.count(name) > 1})
            if duplicates:
                raise ValueError(
                    f"field_name(s) {duplicates} are declared more than once in {channel}"
                )
        for channel, names in (
            ("required_context_keys", self.required_context_keys or []),
            ("field_extractions", fields),
            ("classification_extractions", classified),
        ):
            bad_keys = [
                key for key in names if not key.strip() or has_internal_prefix(key)
            ]
            if bad_keys:
                raise ValueError(
                    f"{channel} {bad_keys} are empty or internal-prefixed and can never "
                    "be extracted"
                )
            reserved = sorted(RESERVED_PUBLIC_CONTEXT_KEYS.intersection(names))
            if reserved:
                raise ValueError(
                    f"{channel} {reserved} are reserved names (the visit counter) and "
                    "can never be extracted or required"
                )
        return self
