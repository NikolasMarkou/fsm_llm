"""The ``State`` model."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from fsm_llm.constants import (
    RESERVED_PUBLIC_CONTEXT_KEYS,
    TRANSITION_CLASSIFICATION_THRESHOLD_KEY,
    has_internal_prefix,
)
from fsm_llm.core.state_kinds import kind_of, state_problem

from .arrival import StateResult, arrival_state_problem
from .classification import ClassificationExtractionConfig
from .extraction import FieldExtractionConfig
from .kinds import (
    CallStateConfig,
    ContextScope,
    LLMStateConfig,
    ParallelStateConfig,
    SynthesizeConfig,
)
from .legacy import removed_state_field_problem
from .limits import (
    ARRIVAL_MAX_KEYS,
    ASCII_IDENTIFIER_PATTERN,
    STATE_ORIGIN_MAX_LENGTH,
    STATE_TEXT_MAX_LENGTH,
)
from .role import ROLE_ID_MAX_LENGTH
from .transition import Transition
from .wait import WaitStateConfig


class State(BaseModel):
    """
    Enhanced state definition for the 2-pass architecture.

    Separates data extraction concerns from response generation.
    """

    id: str = Field(
        ...,
        description="Unique state identifier",
        min_length=1,
        max_length=100,
        pattern=ASCII_IDENTIFIER_PATTERN,
    )

    description: str = Field(
        ...,
        description="Human-readable state description",
        min_length=1,
        max_length=300,
    )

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

    transitions: list[Transition] = Field(
        default_factory=list, description="Available transitions from this state"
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

    transition_classification: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Custom classification config for ambiguous transition resolution. "
            "dict: user-provided config with custom intent descriptions and thresholds. "
            "None: auto-generate classification schema from transition descriptions. "
            "Classification is always-on for ambiguous transitions."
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

    context_scope: ContextScope | None = Field(
        default=None,
        description=(
            "Optional context scoping for this state (a ContextScope or a dict "
            "with only 'read_keys' and/or 'write_keys', each a list of strings). "
            "Controls which context keys are injected into LLM prompts. "
            "When None, all user-visible context is injected (default behavior)."
        ),
    )

    # DECISION plan-2026-10-01T093600-944e2692/D-003: one optional, additive
    # field (v4.1 unchanged: every existing definition loads as before). Its
    # Pass-1 work is a `complete` call over a consumer-owned transcript in
    # context, NEVER `Conversation.exchanges` (25 readers assume str pairs).
    # Do NOT rename it `tool_calling` (it also carries the structured turn),
    # do NOT make an LLM call inside a handler instead (a second call path
    # beside Pass 1, outside rollback and the meter), and do NOT add a
    # required companion field (STOP IF 9 of plan 944e2692). See D-003.
    # Plan 9013b0e3 D-004 (appended): "v4.1 unchanged" was true for the 4.1
    # default; the definition default is now 4.2, so an explicit "version":
    # "4.1" is hashed into `fsm_id` and the library digest and differs from an
    # omitted one (omitted-version ids did not move).
    # Plan 31d45e86 D-021 (appended): the field was `completion` until definition version 5.0
    # (kind `llm` since). `FSMDefinition` upgrades a 4.x dict before validation
    # (`core/definitions/legacy.py`) and refuses `completion` at 5.0; a `State(completion=...)`
    # is refused by `_refuse_removed_fields`. Do NOT keep `completion` as a second spelling.
    llm: LLMStateConfig | None = Field(
        default=None,
        description=(
            "LLM state: Pass 1 is one LLM completion (tool calling or a "
            "structured turn) over a consumer-owned transcript in context; the "
            "result {kind, text, calls} is written to its result_key. Excludes "
            "field_extractions, classification_extractions, "
            "required_context_keys and extraction_instructions."
        ),
    )

    # DECISION plan-2026-11-10T194139-2cefeb61/D-002: one optional, additive
    # field (v4.1 unchanged, no existing `fsm_id` moves). Core only LOADS it;
    # an executor outside core gives it meaning. Do NOT make
    # `FSMValidator.validate()` stricter than this loader (the never-stricter
    # tests pin it; the flow gates live in `core/verify/flow.py`).
    # [SUPERSEDED BY plan baa37f40 D-041 for the engine half: the old rule "do NOT
    # add a push seam to the pipeline or `FSMManager` (a bare `converse` stays
    # BLOCKED, by design)" is gone. A bare engine now refuses a definition that
    # holds a synthesize state with `MissingExecutorError`, because the kind sets
    # `requires_executor`; the executor is `fsm_llm.synthesis.SynthesizeExecutor`,
    # given through `executors=`.]
    # Plan 9013b0e3 D-004 (appended): "no existing `fsm_id` moves" holds for
    # definitions that omit `version`; the default is now 4.2, so an explicit
    # "version": "4.1" definition has a new `fsm_id`.
    synthesize: SynthesizeConfig | None = Field(
        default=None,
        description=(
            "Synthesize state: an executor pushes a procedure for the goal and "
            "writes the outcome to result_key. Excludes llm and every "
            "extraction field."
        ),
    )

    # Plan baa37f40 D-015 (roadmap E3.1): one optional, additive field, registered
    # at definition version 4.3 (the default moved with it; no `fsm_id` moves for a
    # definition that omits `version`). Core only LOADS it; the engine's call
    # executor and settle step run the target. Do NOT make `call` a conversation
    # or llm option (a call state declares no extraction and no model
    # call), do NOT resolve `choose.targets_from` here (core has no registry; the
    # closed `targets` is required), and do NOT make `FSMValidator.validate()`
    # stricter than this loader.
    call: CallStateConfig | None = Field(
        default=None,
        description=(
            "Call state: the engine runs one target (an executable id, or one "
            "chosen from a closed list by a context key) and writes the outcome to "
            "result_key. Excludes llm, synthesize and every extraction field."
        ),
    )

    # Plan e2f26d0e D-006 (the `parallel` form, version 1, definition version 5.0): one optional
    # field, so no `fsm_id` moves for a definition that omits it. Core only LOADS it; the engine's
    # parallel executor decides and `settle` applies the branches. Do NOT make it a conversation
    # or llm option, do NOT give a branch a frame (every branch is one tool), and do NOT let a
    # model write it (G5 through `KindSpec.raw_declared_targets`, V7 outright).
    parallel: ParallelStateConfig | None = Field(
        default=None,
        description=(
            "Parallel state: the engine applies several tools at once (a fixed list of "
            "branches, or one per item of a context list) and writes one record to "
            "result_key. Excludes llm, synthesize, call and every extraction field."
        ),
    )

    # Plan 9ee64bbc D-009 (the `wait` form, definition version 5.0): one optional field, so no
    # `fsm_id` moves for a definition that omits it. Core only LOADS it (`wait.WaitStateConfig`).
    # Do NOT make it a conversation or llm option, do NOT give it a timeout or a deadline here
    # (no clock in core), and do NOT let a model write it (G5 through
    # `KindSpec.raw_declared_targets`, V7 outright).
    wait: WaitStateConfig | None = Field(
        default=None,
        description=(
            "Wait state: the run waits for a notice of the given name from outside; the "
            "notice is recorded under result_key and the declared returns are merged. "
            "Excludes llm, synthesize, call, parallel and every extraction field."
        ),
    )

    # Plan 32019baf D-001 (roles per phase, definition version 4.4): ONE optional
    # `str | None` naming an entry of `FSMDefinition.roles`; what the role means is read
    # through `KindSpec.role_fields`, never through `state.<field>`. Do NOT add a new state
    # kind for it, do NOT make it a model-valued field (it would join the config-field set
    # `kind_of` reads), and do NOT resolve the name here (the loader rule is
    # `role.role_problem`, run by `FSMDefinition`, which sees the table).
    role: str | None = Field(
        default=None,
        description=(
            "Name of an entry of the definition's roles table: the persona, model, "
            "tools, approval or budget this phase wears (which fields apply depends on "
            "the kind of the state)."
        ),
        min_length=1,
        max_length=ROLE_ID_MAX_LENGTH,
        pattern=ASCII_IDENTIFIER_PATTERN,
    )

    # Plan 31d45e86 D-012 (One Graph v3, definition version 5.0): five optional fields, each
    # None, so a definition that omits them keeps its `fsm_id` (`definition_canonical` hashes
    # `exclude_defaults`). They are NOT a state kind: do NOT add a config model for them to the
    # kind registry, do NOT make any of them a `kind_of` input (the config-field set `kind_of`
    # reads stays `llm`, `synthesize`, `call`), and do NOT resolve `set` names or
    # expressions here (the rules are `arrival.arrival_state_problem` and `arrival_problem`, so
    # the loader and `FSMValidator` agree and neither is stricter). Core only loads and judges
    # them; the engine gives them meaning in a later step, and `origin` only a macro expander
    # writes (a model-origin gate refuses it). Do NOT annotate a later field with the builtin
    # `set[...]` inside this class body: the name `set` is a field here.
    set: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Context keys to write when the state is entered: key to a JsonLogic "
            "expression, evaluated in insertion order after `clear`. Keys are public, "
            "non-reserved, non-secret names that are no result key."
        ),
        max_length=ARRIVAL_MAX_KEYS,
    )

    clear: list[str] | None = Field(
        default=None,
        description=(
            "Context keys to drop when the state is entered, before `set` writes "
            "(public, non-reserved, non-secret names that are no result key)."
        ),
        max_length=ARRIVAL_MAX_KEYS,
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

    result: StateResult | None = Field(
        default=None,
        description=(
            "The outcome a terminal state reports: a status (a core Status value) and "
            "an optional reason. Valid only on a state with no transitions."
        ),
    )

    origin: str | None = Field(
        default=None,
        description=(
            "Where the state came from, written by a macro expander only; a "
            "model-origin gate refuses it and nothing reads it as authorization."
        ),
        min_length=1,
        max_length=STATE_ORIGIN_MAX_LENGTH,
    )

    @field_validator("transition_classification")
    @classmethod
    def _validate_transition_classification(
        cls, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Check the shape ``_build_transition_classification_schema`` reads.

        The reserved key ``TRANSITION_CLASSIFICATION_THRESHOLD_KEY`` maps to a
        real number (not a bool) in [0, 1]. Every other key names a target state
        and maps to a dict whose only allowed key is ``description`` (a str or
        None). None (auto mode) and an empty dict pass.
        """
        if value is None:
            return value
        for key, entry in value.items():
            if key == TRANSITION_CLASSIFICATION_THRESHOLD_KEY:
                if (
                    isinstance(entry, bool)
                    or not isinstance(entry, int | float)
                    or not 0.0 <= entry <= 1.0
                ):
                    raise ValueError(
                        f"transition_classification {key!r} must be a number "
                        f"within 0.0..1.0, got {entry!r}"
                    )
                continue
            if not isinstance(entry, dict):
                raise ValueError(
                    f"transition_classification {key!r} must be a dict like "
                    f'{{"description": "..."}}, got {entry!r}'
                )
            unknown = sorted(str(k) for k in set(entry) - {"description"})
            if unknown:
                raise ValueError(
                    f"transition_classification {key!r} has unknown keys "
                    f"{unknown}; only 'description' is allowed"
                )
            description = entry.get("description")
            if description is not None and not isinstance(description, str):
                raise ValueError(
                    f"transition_classification {key!r} 'description' must be "
                    f"a str, got {description!r}"
                )
        return value

    @model_validator(mode="before")
    @classmethod
    def _refuse_removed_fields(cls, data: Any) -> Any:
        """Refuse a removed field name (``legacy.removed_state_field_problem``): pydantic
        would otherwise drop the unknown key and load a state with no work to do."""
        problem = removed_state_field_problem(data)
        if problem is not None:
            raise ValueError(problem)
        return data

    @model_validator(mode="after")
    def _validate_extraction_configs(self) -> State:
        """Reject state configs that can never work (B10).

        # DECISION plan-2026-09-21T203800-8a03483a/D-016
        # A plain ValueError (pydantic `value_error`, promoted to ERROR by
        # validator.py) so loader and `fsm-llm-validate` agree. Do NOT downgrade
        # these to warnings: two configs of one channel writing one
        # `field_name` race for the same context key, and an empty or
        # internal-prefixed required key is never extracted (internal keys are
        # filtered out of extraction), so the state can never be satisfied.
        # DECISION plan-2026-09-21T203800-8a03483a/D-033: duplicates are checked
        # per list. Do NOT extend the check ACROSS field_extractions and
        # classification_extractions: one explicit extraction named like a
        # classification field is the supported below-threshold fallback of
        # plan-2026-09-19T175721-21cd7f8e/D-006 (now enforced in
        # `_conversation_minted_keys`, src/fsm_llm/core/state_kinds.py). See decisions.md
        # D-016, D-033.
        """
        for channel, configs in (
            ("field_extractions", self.field_extractions),
            ("classification_extractions", self.classification_extractions),
        ):
            names = [c.field_name for c in configs or []]
            duplicates = sorted({name for name in names if names.count(name) > 1})
            if duplicates:
                raise ValueError(
                    f"State '{self.id}': field_name(s) {duplicates} are declared "
                    f"more than once in {channel}"
                )
        # The same rule for the names of both extraction channels (B5 of plan
        # 52ce5464): an internal-prefixed key is stripped from an extraction after
        # a wasted call, and a blank one would be committed as a context key.
        # A padded name is not refused (only emptiness after `strip()` is).
        for channel, names in (
            ("required_context_keys", self.required_context_keys or []),
            ("field_extractions", [c.field_name for c in self.field_extractions or []]),
            (
                "classification_extractions",
                [c.field_name for c in self.classification_extractions or []],
            ),
        ):
            bad_keys = [
                key for key in names if not key.strip() or has_internal_prefix(key)
            ]
            if bad_keys:
                raise ValueError(
                    f"State '{self.id}': {channel} {bad_keys} are empty or "
                    "internal-prefixed and can never be extracted"
                )
        # The visit counter's public name is the engine's overlay and is never extracted:
        # not as a field, not as a required key, and not as a key an edge requires (the
        # pipeline mints an extraction for each).
        reserved = sorted(
            {
                key
                for key in (
                    *(self.required_context_keys or []),
                    *(c.field_name for c in self.field_extractions or []),
                    *(c.field_name for c in self.classification_extractions or []),
                    *(
                        key
                        for t in self.transitions
                        for c in t.conditions or []
                        for key in c.requires_context_keys or []
                    ),
                )
                if key in RESERVED_PUBLIC_CONTEXT_KEYS
            }
        )
        if reserved:
            raise ValueError(
                f"State '{self.id}': {reserved} are reserved names (the visit counter) "
                "and can never be extracted or required"
            )
        # The llm and synthesize rules (forbidden declarations, needs a
        # transition, on_failure must be a target) live with their kind: see
        # `state_kinds.state_problem`.
        problem = state_problem(self)
        if problem is not None:
            raise ValueError(f"State '{self.id}': {problem}")
        return self

    @model_validator(mode="after")
    def _validate_arrival_fields(self) -> State:
        """Refuse a ``set``, ``clear`` or ``result`` that breaks the arrival rules of a
        state (``arrival.arrival_state_problem``), for every origin."""
        problem = arrival_state_problem(self)
        if problem is not None:
            raise ValueError(f"State '{self.id}': {problem}")
        return self

    # DECISION plan-2026-11-12T073150-d454fd62/D-015: `kind` is a plain
    # property over the kind registry. Do NOT make it a field, a
    # `computed_field` or a `PrivateAttr`: each would reach `model_dump`, which
    # `API.process_fsm_definition` hashes with `exclude_defaults=True`, and move
    # every `fsm_id` and library digest (a plain property is also absent from
    # `model_fields` and the JSON schema; a test pins all three).
    @property
    def kind(self) -> str:
        """The state's kind name: ``conversation``, ``llm``,
        ``synthesize``, ``call``, ``parallel`` or ``wait`` (see ``fsm_llm.core.state_kinds``). Derived from the config
        fields; not part of the definition, its dump or its ``fsm_id``."""
        return kind_of(self).name
