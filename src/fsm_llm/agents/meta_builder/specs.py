"""The build reply as typed specs: untrusted model output parsed into pydantic shapes (plan d454fd62 step 90; the old ``agents/meta_builder.py``, same dotted path).

Unknown keys are ignored and nothing is coerced (``StrictStr``), so a wrong-typed field is a
``ValidationError`` that ``_shape_errors`` turns into one validation error per field; ``_given`` reads a
field only when the reply set it. ``_SPEC_MODELS`` maps an artifact type to its spec model. Read by the
assembly mixin (``assembly.py``) only.
"""

from __future__ import annotations

from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
)

from fsm_llm.agents.definitions import ArtifactType


class _ReplySpec(BaseModel):
    """Base of the build-reply shapes: unknown keys ignored, no coercion."""

    model_config = ConfigDict(extra="ignore")


class _FSMStateSpec(_ReplySpec):
    state_id: StrictStr = ""
    description: StrictStr = ""
    purpose: StrictStr = ""
    extraction_instructions: StrictStr | None = None
    response_instructions: StrictStr | None = None
    required_context_keys: list[StrictStr] = Field(default_factory=list)
    # DECISION plan-2026-12-04T145454-32019baf/D-018
    # `role` is untyped on purpose. Do NOT give it a type: a reply with a
    # wrong-typed role would then be a ValidationError, so MALFORMED, with roles OFF, a changed
    # outcome for a build that must stay byte-identical. The roles code judges the value when on.
    # Read only when the operator enabled roles (`MetaBuilderAgent(roles=)`): typed `Any` on
    # purpose, so a reply with a wrong-typed `role` is still ignored like any unknown key when
    # roles are off (a typed field would make it a `ValidationError`, a changed outcome), and
    # `meta_builder/roles.py` and `assembly.py` judge the value when they are on.
    role: Any = None


class _WhenSpec(_ReplySpec):
    """The gate of a transition (``conditions.compile_when``); a raw ``logic`` key is ignored."""

    key: StrictStr = ""
    op: StrictStr = ""
    value: StrictStr | StrictInt | StrictFloat = ""

    @property
    def is_blank(self) -> bool:
        """A gate the model left empty (the schema asked for the object): no gate at all."""
        return not (self.key.strip() or self.op.strip() or str(self.value).strip())


class _FSMTransitionSpec(_ReplySpec):
    from_state: StrictStr = ""
    target_state: StrictStr = ""
    description: StrictStr = ""
    when: _WhenSpec | None = None


class _FSMSpec(_ReplySpec):
    name: StrictStr = "Unnamed FSM"
    description: StrictStr = ""
    persona: StrictStr | None = None
    states: list[_FSMStateSpec] = Field(default_factory=list)
    transitions: list[_FSMTransitionSpec] = Field(default_factory=list)
    # The role specs of the reply, raw: read only when roles are enabled, see `_FSMStateSpec.role`.
    # `roles.compile_roles` is the one judge of their shape, so there is no `_RoleSpec` model.
    roles: Any = None


class _WorkflowStepSpec(_ReplySpec):
    id: StrictStr = ""
    run: StrictStr = ""
    reads: list[StrictStr] | StrictStr = "input"


class _WorkflowSpec(_ReplySpec):
    name: StrictStr = "Unnamed Workflow"
    description: StrictStr = ""
    steps: list[_WorkflowStepSpec] = Field(default_factory=list)


class _AgentSpec(_ReplySpec):
    name: StrictStr = ""
    description: StrictStr = ""
    extends: StrictStr = ""
    task_template: StrictStr = ""
    options: dict[StrictStr, StrictStr | StrictBool | StrictInt | StrictFloat] = Field(
        default_factory=dict
    )


_SPEC_MODELS: dict[ArtifactType, type[_ReplySpec]] = {
    ArtifactType.FSM: _FSMSpec,
    ArtifactType.WORKFLOW: _WorkflowSpec,
    ArtifactType.AGENT: _AgentSpec,
}


def _given(spec: BaseModel, field: str, default: Any) -> Any:
    """``spec.<field>`` when the reply set it, else ``default``."""
    return getattr(spec, field) if field in spec.model_fields_set else default


def _shape_errors(error: ValidationError) -> list[str]:
    """One validation error per wrong-typed field of a build reply."""
    errors: list[str] = []
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"])
        message = (
            "Input should be an object"
            if item["type"] in {"model_type", "dict_type"}
            else item["msg"]
        )
        errors.append(f"Build reply field '{where}': {message}")
    return errors
