"""The ``State`` model."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from fsm_llm.constants import (
    RESERVED_PUBLIC_CONTEXT_KEYS,
    TRANSITION_CLASSIFICATION_THRESHOLD_KEY,
)
from fsm_llm.core.state_kinds import kind_of, state_problem

from .arrival import ComputedResult, StateResult, arrival_state_problem
from .conversation import ConversationStateConfig
from .kinds import (
    CallStateConfig,
    ContextScope,
)
from .limits import (
    ARRIVAL_MAX_KEYS,
    ASCII_IDENTIFIER_PATTERN,
    STATE_ORIGIN_MAX_LENGTH,
)
from .llm_state import LLMStateConfig
from .parallel import ParallelStateConfig
from .role import ROLE_ID_MAX_LENGTH
from .transition import Transition
from .wait import WaitStateConfig


class State(BaseModel):
    """One state: what it binds on entry, at most one form (what it does), its transitions."""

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

    transitions: list[Transition] = Field(
        default_factory=list, description="Available transitions from this state"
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

    context_scope: ContextScope | None = Field(
        default=None,
        description=(
            "Optional context scoping for this state (a ContextScope or a dict "
            "with only 'read_keys', a list of strings). "
            "Controls which context keys are injected into LLM prompts. "
            "When None, all user-visible context is injected (default behavior)."
        ),
    )

    # The forms: at most one, and none means the state only binds (`set`, `clear`) and routes. Core only LOADS them. Do not add a form here without a `KindSpec` and an executor, and do not let a model write `parallel` or `wait` (G5 and V7 refuse them).
    conversation: ConversationStateConfig | None = Field(
        default=None,
        description=(
            "Conversation state: one turn with a person. Pass 1 extracts data from the "
            "user's message and Pass 2 writes the reply."
        ),
    )

    llm: LLMStateConfig | None = Field(
        default=None,
        description=(
            "LLM state: Pass 1 is one LLM completion (tool calling or a "
            "structured turn) over a consumer-owned transcript in context; the "
            "record is written to its result_key."
        ),
    )

    call: CallStateConfig | None = Field(
        default=None,
        description=(
            "Call state: the engine runs one target (an executable id, or one "
            "chosen from a closed list by a context key) and writes the outcome to "
            "result_key."
        ),
    )

    parallel: ParallelStateConfig | None = Field(
        default=None,
        description=(
            "Parallel state: the engine applies several tools at once (a fixed list of "
            "branches, or one per item of a context list) and writes one record to "
            "result_key."
        ),
    )

    wait: WaitStateConfig | None = Field(
        default=None,
        description=(
            "Wait state: the run waits for a notice of the given name from outside; the "
            "notice is recorded under result_key and the declared returns are merged."
        ),
    )

    # ONE optional `str | None` naming an entry of `FSMDefinition.roles`; what the role means
    # is read through `KindSpec.role_fields`, never through `state.<field>`. Do NOT add a new
    # state kind for it, do NOT make it a model-valued field (it would join the config-field
    # set `kind_of` reads), and do NOT resolve the name here (the loader rule is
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

    # Four optional fields, each None, so a definition that omits them keeps its `fsm_id`.
    # They are NOT a state kind: do NOT add a config model for them to the kind registry, do
    # NOT make any of them a `kind_of` input, and do NOT resolve `set` names or expressions
    # here (the rules are `arrival.arrival_state_problem` and `arrival_problem`, so the
    # loader and `FSMValidator` agree and neither is stricter). `origin` is written by a
    # macro expander only (a model-origin gate refuses it). Do NOT annotate a later field
    # with the builtin `set[...]` inside this class body: the name `set` is a field here.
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

    result: StateResult | ComputedResult | None = Field(
        default=None,
        description=(
            "The outcome a terminal state reports: a status (a core Status value) and "
            "an optional reason, each a literal or a JsonLogic expression over the "
            "context, visits and last_reply. Valid only on a state with no transitions."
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
        """Refuse a removed field name: pydantic would otherwise drop the unknown key and
        load a state with no work to do."""
        moved = (
            [name for name in ConversationStateConfig.model_fields if name in data]
            if isinstance(data, dict)
            else []
        )
        if moved:
            raise ValueError(
                f"the state field(s) {moved} are settings of the conversation form: write "
                f'"conversation": {{"{moved[0]}": ...}} '
                "(this script rewrites a file: https://github.com/NikolasMarkou/fsm_llm/"
                "blob/main/scripts/convert_to_conversation_form.py)"
            )
        if isinstance(data, dict) and "completion" in data:
            raise ValueError("the state field 'completion' is named 'llm': write 'llm'")
        if isinstance(data, dict) and data.get("synthesize") is not None:
            raise ValueError(
                "synthesize is a derived form, expanded into call states when the "
                "FSM definition is loaded: build an FSMDefinition from the raw states"
            )
        if isinstance(data, dict) and data.get("retry") is not None:
            raise ValueError(
                "retry is a derived form, expanded into call states when the "
                "FSM definition is loaded: build an FSMDefinition from the raw states"
            )
        return data

    @model_validator(mode="after")
    def _validate_kind(self) -> State:
        """Refuse an edge that requires a reserved name, and a broken rule of the kind."""
        reserved = sorted(
            {
                key
                for t in self.transitions
                for c in t.conditions or []
                for key in c.requires_context_keys or []
                if key in RESERVED_PUBLIC_CONTEXT_KEYS
            }
        )
        if reserved:
            raise ValueError(
                f"State '{self.id}': {reserved} are reserved names (the visit counter) "
                "and can never be extracted or required"
            )
        # The rules of each kind (one form at most, needs a transition,
        # on_failure must be a target) live with the kind: `state_kinds.state_problem`.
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

    # `kind` is a plain property over the kind registry: a field, `computed_field` or `PrivateAttr` would reach `model_dump` and move every `fsm_id`.
    @property
    def kind(self) -> str:
        """The name of the state's form, ``conversation`` for a state with none (see
        ``fsm_llm.core.state_kinds``). Not part of the definition, its dump or its ``fsm_id``."""
        return kind_of(self).name
