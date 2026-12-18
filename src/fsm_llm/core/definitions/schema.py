"""The field-introduction registry: which definition version added each field.

A leaf core module: it imports nothing from ``fsm_llm`` (so ``definitions`` can import
``SCHEMA_VERSION_DEFAULT`` from it), never logs and never raises on a loaded definition.
``newer_fields`` returns frozen findings; the loader and the validator decide how to report
them.

``FIELD_VERSIONS`` holds one tier per field of every model reachable from ``FSMDefinition``;
a test walks the annotations, so a field or nested model missing from the table fails the
build. The tiers are coarse on purpose: everything the 4.0 schema already had is ``4.0`` and
everything added during the 4.1 line is ``4.1``. A renamed field takes the tier of its new
name while the model it holds keeps its own: ``State.llm`` (``completion`` before) is
``5.0`` and the ``LLMStateConfig`` fields are ``4.1``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

__all__ = [
    "EXECUTABLE_SCHEMA_ID",
    "FIELD_VERSIONS",
    "SCHEMA_VERSION_DEFAULT",
    "SCHEMA_VERSION_OLDEST",
    "SchemaFinding",
    "newer_fields",
    "parse_version",
]

# The `schema` header value of an executable envelope (roadmap 6.5.1). Here, in the eager leaf,
# so `fsm-llm-validate` can route on the header without importing the lazy envelope module
# (`core/definitions/executable.py`); the envelope's own versions live in that module.
EXECUTABLE_SCHEMA_ID = "fsm-llm/executable"

# DECISION plan-2026-12-04T145454-32019baf/D-005
# the default moved 4.3 to 4.4 WITH the role fields, in one commit.
# `fsm_id` hashes the non-default fields, so an explicit `"version": "4.3"` now moves its id
# (the remedy is `fsm-llm-validate --upgrade`, recorded as BREAKING in CHANGELOG.md). Do NOT
# put the role fields at tier "4.3" (a field with no honest tier fails the registry test) and
# do NOT add a tier above the default.
# Plan 31d45e86 D-012 (appended): the default moved 4.4 to 5.0 WITH the `set`, `clear`, `say`,
# `result` and `origin` fields of a state, in one commit, by the same rule: an explicit
# `"version": "4.4"` now moves its id and an omitted version keeps it.
# The version an omitted `FSMDefinition.version` takes.
SCHEMA_VERSION_DEFAULT = "5.0"

# The oldest version this registry knows the shape of. A declared version
# below it (or not of the form N.M) is "unknown": no finding, and
# `fsm-llm-validate --upgrade` never rewrites it.
SCHEMA_VERSION_OLDEST = "4.0"

# model -> {introduced version -> its field names, space separated}
_TABLE: dict[str, dict[str, str]] = {
    "FSMDefinition": {
        "4.0": "name description states initial_state version persona",
        "4.1": "handler_only_keys",
        "4.4": "roles",
    },
    "State": {
        "4.0": "id description purpose transitions required_context_keys",
        "4.1": (
            "extraction_instructions response_instructions extraction_retries "
            "extraction_confidence_threshold transition_classification "
            "field_extractions classification_extractions context_scope"
        ),
        "4.3": "call",
        "4.4": "role",
        "5.0": "set clear say result origin llm parallel wait",
    },
    "StateResult": {"5.0": "status reason"},
    "Transition": {
        "4.0": "target_state description conditions priority llm_description",
    },
    "TransitionCondition": {
        "4.0": "description requires_context_keys logic evaluation_priority",
    },
    "FieldExtractionConfig": {
        "4.1": (
            "field_name field_type extraction_instructions context_keys "
            "validation_rules required confidence_threshold"
        ),
    },
    "ClassificationExtractionConfig": {
        "4.1": (
            "intents fallback_intent confidence_threshold field_name required "
            "model prompt_config context_keys"
        ),
    },
    "IntentDefinition": {"4.1": "name description"},
    "ContextScope": {"4.1": "read_keys write_keys"},
    # `State.llm` is the 4.1 field `completion` renamed at 5.0 (plan 31d45e86 D-021): the
    # container is the 5.0 field, its own fields keep the 4.1 tier of their history.
    "LLMStateConfig": {
        "4.1": (
            "tools tool_choice response_format_key instructions messages_key result_key"
        ),
        "5.0": "plain max_tokens purpose functions say extract",
    },
    # `CallStateConfig.inputs` (introduced 4.3 as a list of key names) also accepts a mapping
    # `{parameter: JsonLogic expression}` and a string (the key of the argument object) since
    # 5.0. The table is keyed by field NAME, so that widening of the SHAPE has no row of its own
    # (plan 31d45e86 step 7): the list form is unchanged and still loads at any version, and the
    # other two load at any declared version too (as `set` expressions do), so no
    # `newer_fields` finding names them.
    "CallStateConfig": {
        "4.3": (
            "target choose inputs returns on_failure result_key max_steps max_seconds"
        ),
        "5.0": "preserve_history spawn inbox member handle_key eval",
    },
    # `call.eval` holds these (plan b437dce8 step 21); 5.0 whole, like the form
    "CallEval": {"5.0": "graph allow"},
    # `call.inbox` holds these (spawn only; plan b437dce8 step 11); 5.0 whole, like the form
    "SpawnInboxEntry": {"5.0": "notice payload"},
    "CallChoose": {"4.3": "key targets targets_from fallback"},
    "CallTargetsFrom": {"4.3": "capability"},
    # `parallel` is a 5.0 field (unreleased, so no `fsm_id` moves) and its models are 5.0 whole.
    "ParallelMap": {"5.0": "target choose inputs over role"},
    # a branch of a parallel state: a call application, or an inline graph, with a role
    "ParallelBranch": {"5.0": "target choose inputs graph role"},
    "InlineGraph": {"5.0": "fsm outputs"},
    "ParallelStateConfig": {
        "5.0": (
            "branches map max_concurrency join aggregate returns on_failure result_key"
        ),
    },
    # `wait` is a 5.0 field (unreleased, so no `fsm_id` moves) and its model is 5.0 whole.
    "WaitStateConfig": {
        "5.0": (
            "notice notices mode correlation_key returns on_failure timeout_seconds "
            "on_timeout result_key"
        ),
    },
    "Role": {
        "4.4": "persona instructions model tools approval context_scope max_seconds",
    },
}

# "Model.field" -> the definition version that introduced it.
FIELD_VERSIONS: dict[str, str] = {
    f"{model}.{name}": version
    for model, tiers in _TABLE.items()
    for version, names in tiers.items()
    for name in names.split()
}

_VERSION_RE = re.compile(r"([0-9]+)\.([0-9]+)", re.ASCII)


def parse_version(text: object) -> tuple[int, int] | None:
    """Parse an exact ``N.M`` version, or return None.

    Contract:
        text: any value; only a `str` of ASCII digits, one dot, ASCII digits
            parses ("4.1" -> (4, 1)).
    Returns: `(major, minor)`, or None for anything else ("4", "4.1.1",
        "v4.1", "", " 4.1", a non-string). Never raises.
    """
    if not isinstance(text, str):
        return None
    match = _VERSION_RE.fullmatch(text)
    return (int(match[1]), int(match[2])) if match else None


@dataclass(frozen=True)
class SchemaFinding:
    """A field a definition uses although its declared version predates it."""

    model: str
    field: str
    introduced: str
    declared: str
    state_id: str | None = None

    @property
    def message(self) -> str:
        where = f" in state '{self.state_id}'" if self.state_id else ""
        return (
            f"{self.model}.{self.field}{where} needs definition version "
            f"{self.introduced}, but the definition declares {self.declared}"
        )


def newer_fields(definition: BaseModel) -> tuple[SchemaFinding, ...]:
    """List the fields `definition` uses that its declared version predates.

    Contract:
        definition: a loaded `FSMDefinition` (any pydantic model with a string
            `version` works). Not mutated.
    Returns: findings in walk order (field declaration order, states in
        definition order), one per (model, field, state id). Empty when the
        declared version is unparseable or below 4.0 (the shape of an older
        file is unknown) or at least every field used.
    A field counts as used when the author supplied it with a value that is
    neither None nor equal to the field default. Fields of a model held by a
    newer field are not listed again: the container already says it. Never
    raises on a loaded definition and never logs.
    """
    declared_text = getattr(definition, "version", None)
    declared = parse_version(declared_text)
    oldest = parse_version(SCHEMA_VERSION_OLDEST)
    if declared is None or oldest is None or declared < oldest:
        return ()
    findings: dict[tuple[str, str, str | None], SchemaFinding] = {}
    _walk(definition, str(declared_text), declared, None, findings)
    return tuple(findings.values())


def _introduced(model: BaseModel, field_name: str) -> tuple[str, str | None]:
    owner = type(model).__name__
    return owner, FIELD_VERSIONS.get(f"{owner}.{field_name}")


def _walk(
    model: BaseModel,
    declared_text: str,
    declared: tuple[int, int],
    state_id: str | None,
    findings: dict[tuple[str, str, str | None], SchemaFinding],
    lookup: Callable[[BaseModel, str], tuple[str, str | None]] = _introduced,
    models_in: Callable[[Any], list[BaseModel]] | None = None,
) -> None:
    # shared with `executable.newer_envelope_fields`: `lookup` answers (reported model, introduced
    # version or None) for a field of a model, `models_in` the models below a value to walk
    name = type(model).__name__
    if name == "State":
        state_id = str(getattr(model, "id", state_id))
    for field_name, field in type(model).model_fields.items():
        if field_name not in model.model_fields_set:
            continue
        value = getattr(model, field_name)
        if value is None or (
            not field.is_required()
            and value == field.get_default(call_default_factory=True)
        ):
            continue
        owner, introduced = lookup(model, field_name)
        parsed = parse_version(introduced)
        if parsed is not None and parsed > declared:
            findings.setdefault(
                (owner, field_name, state_id),
                SchemaFinding(
                    owner, field_name, str(introduced), declared_text, state_id
                ),
            )
            continue
        for child in (models_in or _models_in)(value):
            _walk(child, declared_text, declared, state_id, findings, lookup, models_in)


def _models_in(value: Any) -> list[BaseModel]:
    """The pydantic models held directly by a value, a list or a dict.

    Walked with an explicit stack, in the order a recursive walk visits them: a deeply nested
    data list (a JsonLogic ``in`` list is free-form data) must not raise ``RecursionError``.
    A container met twice is walked once, which also ends a cycle.
    """
    # DECISION plan-2026-11-28T050702-8525c797/D-007: do NOT make this recursive again. A
    # condition's data list is never depth-checked (D-014 of plan 8a03483a), so a list 500
    # deep reached `FSMDefinition(**d)` and raised a raw `RecursionError` from here.
    found: list[BaseModel] = []
    seen: set[int] = set()
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, BaseModel):
            found.append(node)
            continue
        if isinstance(node, (list, tuple)):
            children: Any = node
        elif isinstance(node, dict):
            children = node.values()
        else:
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(reversed(list(children)))
    return found
