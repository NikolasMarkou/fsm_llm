"""The executable envelope: one JSON document that wraps a runnable body (V1 of its load).

An executable is a header (``schema``, ``schema_version``, ``id``, ``version``, ``name``,
``description``, ``contract``, ``requires``, ``capabilities``, ``lifecycle``, ``variables``,
``metadata``) and a ``body`` of one of two shapes: the graph body of ``executable_pattern``
(``GraphBody``) and, when it has ``initial_step_id``, the step documents of
``executable_workflow`` (run by the workflows adapter). No field names a kind:
``adapter_label`` reads it off the shape. ``FSMDefinition`` and ``State`` have no field for
any of this: ``body.fsm`` is the FSM dict, checked by the body loader (V2,
``core.verify.executable``) and loaded by ``instantiate_envelope`` exactly as ``API`` loads
it.

``lifecycle``, ``capabilities``, ``contract`` and ``requires`` are CLAIMS of the document,
never authorization. Document text is data: nothing here executes, imports or resolves it by
name. A caller's input is data too: ``contract.input_templates`` render caller arguments
into an input VALUE, and ``variables`` are operator values that may not be named like an
input.

The two identities (the digest of the document as written, and of the instantiated body) and
the instantiation are in ``executable_instance``, which imports this module; this module
never imports it.

Interface contract:

- ``parse_executable(data) -> ExecutableEnvelope``: raises ``ExecutableDocumentError`` (its
  ``problems`` hold one line per refusal) for a non-mapping, a document nested deeper than
  ``MAX_DOCUMENT_DEPTH`` or any model error, and nothing else.
- ``adapter_label(document)``: the adapter label (``fsm``, ``strategy``, ``procedure``,
  ``pattern`` or ``workflow``) of an envelope or a raw document.
- ``is_envelope_1x(document)``: whether a raw document is of format 1.x, which no model here
  reads (``ENVELOPE_1X_REFUSAL`` is the line a loader gives it). Never raises.
- ``newer_envelope_fields(envelope)``: findings for fields newer than the declared
  ``schema_version`` (its own table, never ``schema.newer_fields``, which reads
  ``.version``).
- ``executable_json_schema()`` and ``schema_text()``: the generated JSON Schema and its
  canonical text. ``SCHEMA_PATH`` is the shipped file, written by
  ``python -m tests.executables_corpus --write`` and held equal to the models by a test (its
  bytes depend on the pinned pydantic).
- ``scan_placeholders(node)``: the ``{{name}}`` placeholders in the leaves and in the keys.

Imported by name (``from fsm_llm.core.definitions.executable import parse_executable``);
neither ``fsm_llm/__init__.py`` nor ``core/definitions/__init__.py`` imports it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    ValidationError,
    field_validator,
    model_validator,
)

from fsm_llm.core.codes import Lifecycle
from fsm_llm.text import capped_line

from .errors import FSMError
from .executable_pattern import PATTERN_FIELD_VERSIONS, GraphBody, StrategyDecl
from .executable_workflow import WORKFLOW_FIELD_VERSIONS, WorkflowBody
from .limits import (
    EXECUTABLE_ID_MAX_LENGTH,
    EXECUTABLE_ID_PATTERN,
    EXECUTABLE_MAX_ITEMS,
    EXECUTABLE_NAME_MAX_LENGTH,
    nests_deeper_than,
)
from .schema import SchemaFinding, parse_version

__all__ = [
    "ENVELOPE_1X_REFUSAL",
    "ENVELOPE_FIELD_VERSIONS",
    "ENVELOPE_SCHEMA_VERSION_DEFAULT",
    "ENVELOPE_SCHEMA_VERSION_OLDEST",
    "MAX_DOCUMENT_DEPTH",
    "PROBLEM_LINE_CHARS",
    "Capability",
    "Contract",
    "ExecutableDocumentError",
    "ExecutableEnvelope",
    "ExecutableError",
    "GraphBody",
    "InstanceIdentityMismatchError",
    "InstantiationError",
    "Requires",
    "StrategyDecl",
    "WorkflowBody",
    "adapter_label",
    "executable_json_schema",
    "is_envelope_1x",
    "newer_envelope_fields",
    "parse_executable",
    "scan_placeholders",
    "schema_text",
]

#: The format version an omitted ``schema_version`` takes, and the oldest the table knows. Their
#: own pair, never the FSM definition version (``schema.SCHEMA_VERSION_DEFAULT``).
ENVELOPE_SCHEMA_VERSION_DEFAULT = "2.0"
ENVELOPE_SCHEMA_VERSION_OLDEST = "2.0"

#: The one line of a 1.x document: the loader reads none, the command rewrites one.
ENVELOPE_1X_REFUSAL = (
    "this is a 1.x executable document, which this release does not read: convert it with "
    "`fsm-llm-validate --fsm <file> --upgrade`"
)

#: Deepest container nesting a document may have. A valid FSM body nests about 100 levels
#: (a JsonLogic maximum of 50 operators) below the header. The identity walks the free-form
#: body itself (``_json_tree``), so no serializer depth guard of the platform applies (D-056).
MAX_DOCUMENT_DEPTH = 200

#: Longest problem line of a refused document (and of every ``load_executable`` message), and
#: the longest key or path part inside one: a line carries document text, so it is bounded.
PROBLEM_LINE_CHARS = 300
_PROBLEM_PART_CHARS = 60

#: The shipped JSON Schema, generated from the models (package data).
SCHEMA_PATH = Path(__file__).with_name("schemas") / "executable.schema.json"

_BODY_TAGS = ("graph", "workflow")
_PLACEHOLDER = re.compile(r"\{\{([a-z][a-z0-9_]*)\}\}")
_MAX_ITEMS = EXECUTABLE_MAX_ITEMS
_Name = Annotated[str, Field(min_length=1, max_length=EXECUTABLE_NAME_MAX_LENGTH)]
_Names = Annotated[list[_Name], Field(max_length=_MAX_ITEMS)]
_VariableName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]


class ExecutableError(FSMError):
    """Root of the executable format errors."""


class ExecutableDocumentError(ExecutableError, ValueError):
    """V1 refused a document; ``problems`` holds one line per refusal."""

    def __init__(
        self,
        message: str,
        *,
        problems: Sequence[str] = (),
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message, details)
        self.problems = tuple(problems)


class InstantiationError(ExecutableError, ValueError):
    """Variables, options or the instantiated body were refused."""


class InstanceIdentityMismatchError(InstantiationError):
    """A rebuilt instance does not hash to the identity that was logged."""

    def __init__(
        self,
        message: str,
        *,
        expected: str | None = None,
        actual: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message, details)
        self.expected = expected
        self.actual = actual


class Capability(str, Enum):
    """What an executable claims to do (a claim, never authorization)."""

    TOOLS = "tools"
    HITL = "hitl"
    STREAMING = "streaming"
    STRATEGY = "strategy"  # selectable by reasoning
    CONVERSATIONAL = "conversational"  # talks to a user

    @classmethod
    def from_string(cls, value: Capability | str) -> Capability:
        """The member for a member or an exact value; ``ValueError`` otherwise."""
        try:
            return cls(value)
        except ValueError:
            valid = [m.value for m in cls]
            raise ValueError(f"unknown capability {value!r}; valid: {valid}") from None


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Contract(_Model):
    """The keys an executable reads and writes (checked at load against the flow analysis)."""

    inputs: _Names = Field(default_factory=list, description="Keys the caller supplies")
    outputs: _Names = Field(default_factory=list, description="Keys the run returns")
    handler_only_keys: _Names = Field(
        default_factory=list, description="Keys only a handler may write"
    )
    input_templates: dict[_Name, Annotated[str, Field(max_length=2000)]] = Field(
        default_factory=dict,
        description=(
            "input name -> text with {{placeholders}}, rendered from caller "
            "arguments into that input's VALUE, never into instruction text"
        ),
    )


class Requires(_Model):
    """Every name the body uses, resolved at load. ``tools`` may be a bare claim."""

    tools: _Names | Literal["none", "some"] = Field(default_factory=list)
    callables: _Names = Field(default_factory=list)
    executables: _Names = Field(default_factory=list)


def _body_shape(body: object) -> str:
    """The tag of a body: a workflow body is the one with ``initial_step_id``."""
    if isinstance(body, Mapping):
        return "workflow" if "initial_step_id" in body else "graph"
    return "workflow" if isinstance(body, WorkflowBody) else "graph"


_Body = Annotated[
    Annotated[GraphBody, Tag("graph")] | Annotated[WorkflowBody, Tag("workflow")],
    Discriminator(_body_shape),
]


class ExecutableEnvelope(_Model):
    """The common header and a graph or workflow body.

    ``schema_`` is stored under that name because ``schema`` shadows a ``BaseModel``
    attribute; its alias is the wire key ``schema``. The identities are functions of
    ``executable_instance``, never fields.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["fsm-llm/executable"] = Field(
        alias="schema", description="The envelope format id"
    )
    schema_version: str = Field(
        ENVELOPE_SCHEMA_VERSION_DEFAULT,
        pattern=r"^[0-9]+\.[0-9]+$",
        description="The envelope format version (not the FSM definition version)",
    )
    id: str = Field(pattern=EXECUTABLE_ID_PATTERN, max_length=EXECUTABLE_ID_MAX_LENGTH)
    version: str = Field("1", min_length=1, max_length=64, description="Author's label")
    name: str = Field("", max_length=200)
    description: str = Field("", max_length=2000)
    contract: Contract = Field(default_factory=Contract)
    requires: Requires = Field(default_factory=Requires)
    capabilities: list[Capability] = Field(default_factory=list, max_length=_MAX_ITEMS)
    lifecycle: Lifecycle = Lifecycle.DRAFT
    variables: Annotated[list[_VariableName], Field(max_length=_MAX_ITEMS)] = Field(
        default_factory=list,
        description="Operator-filled {{name}} placeholders; never a caller's input",
    )
    body: _Body
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def graph(self) -> GraphBody:
        """The graph body; ``TypeError`` for a workflow (read its ``body``)."""
        if not isinstance(self.body, GraphBody):
            raise TypeError(f"executable {self.id!r} is a workflow: it has no graph")
        return self.body

    @field_validator("schema_version")
    @classmethod
    def _readable_version(cls, value: str) -> str:
        parsed = parse_version(value)
        newest = parse_version(ENVELOPE_SCHEMA_VERSION_DEFAULT)
        oldest = parse_version(ENVELOPE_SCHEMA_VERSION_OLDEST)
        if parsed is None or newest is None or oldest is None:
            raise ValueError(f"{value!r} is not an N.M version")
        if parsed[0] != newest[0] or parsed < oldest:
            raise ValueError(
                f"version {value!r} is not readable (this release reads "
                f"{ENVELOPE_SCHEMA_VERSION_OLDEST} to {newest[0]}.x)"
            )
        return value

    @model_validator(mode="after")
    def _caller_input_is_data(self) -> Self:
        """A caller's input is data: no variable or option is named like one."""
        inputs = set(self.contract.inputs)
        templates = self.contract.input_templates
        if stray := sorted(set(templates) - inputs):
            raise ValueError(f"input_templates name undeclared inputs: {stray}")
        arguments = scan_placeholders(list(templates.values()))[0]
        options: set[str] = (
            set(self.body.options_schema.properties)
            if isinstance(self.body, GraphBody)
            else set()
        )
        if clash := sorted((set(self.variables) | options) & (inputs | arguments)):
            raise ValueError(
                f"variables and options {clash} are named like a contract input or an "
                "input template placeholder; a caller's input is never a variable"
            )
        return self

    @model_validator(mode="after")
    def _workflow_takes_no_variables(self) -> Self:
        if self.variables and isinstance(self.body, WorkflowBody):
            raise ValueError(
                "a workflow takes no variables: no placeholder reaches a step"
            )
        return self


def _error_where(loc: Sequence[Any]) -> str:
    """The path of an error as plain text: each part control-stripped and capped."""
    parts = (capped_line(str(part), _PROBLEM_PART_CHARS) for part in loc)
    return ".".join(parts) or "document"


def _problems(error: ValidationError) -> tuple[str, ...]:
    """One line per refusal. Key names and messages come from the document, so each part and
    each line is control-stripped and capped."""
    lines = []
    for item in error.errors(
        include_url=False, include_context=False, include_input=False
    ):
        loc = item["loc"]
        if loc[:1] == ("body",) and loc[1:2] and loc[1] in _BODY_TAGS:
            loc = ("body", *loc[2:])  # the union's tag is not a path
        where = _error_where(loc)
        message = item["msg"].removeprefix("Value error, ")
        lines.append(capped_line(f"{where}: {message}", PROBLEM_LINE_CHARS))
    return tuple(lines)


def parse_executable(data: object) -> ExecutableEnvelope:
    """V1: *data* as an envelope, or ``ExecutableDocumentError``."""
    if not isinstance(data, Mapping):
        raise ExecutableDocumentError(
            "an executable document must be a JSON object",
            problems=("document: must be a JSON object",),
        )
    try:
        if nests_deeper_than(data, MAX_DOCUMENT_DEPTH):
            raise RecursionError
        return ExecutableEnvelope.model_validate(data)
    except RecursionError:
        line = f"document: nests deeper than {MAX_DOCUMENT_DEPTH} levels"
        raise ExecutableDocumentError(line, problems=(line,)) from None
    except ValidationError as error:
        problems = _problems(error)
        raise ExecutableDocumentError(
            f"not a valid executable document: {problems[0]}", problems=problems
        ) from None


def is_envelope_1x(document: object) -> bool:
    """True for an executable document of format 1.x: a ``kind`` or a major-1 ``schema_version``.

    ``schema_version`` may be omitted by a 1.x document, ``kind`` may not. Never raises.
    """
    if not isinstance(document, Mapping):
        return False
    version = parse_version(document.get("schema_version"))
    return document.get("schema") == "fsm-llm/executable" and (
        "kind" in document or (version is not None and version[0] == 1)
    )


# DECISION plan-2026-12-12T001207-8c77cf9e/D-130
# A mark is a value a full dump of another document never writes: `extends`, `agent` or
# `strategy` not null (an empty `agent` counts), a NON-EMPTY options schema or variant table.
# Do NOT mark by the presence of `options_schema` or `variants` (`model_dump` writes their
# defaults, so a dumped FSM document would reload as a pattern) and do NOT read
# `model_fields_set` (a preset is re-parsed from the dump of its base).
def adapter_label(document: object) -> str | None:
    """The adapter label (``Executable.kind``) of an envelope or a raw, unchecked document.

    A workflow body is ``workflow``; a graph body with ``extends``, ``agent``, declared
    options or variants is ``pattern``, else with ``strategy`` is ``strategy``; else
    ``metadata`` with ``provenance`` is ``procedure``; else ``fsm``. An empty ``agent`` or
    ``provenance`` counts, an empty options schema or variant table declares nothing. A raw
    1.x document is read by its ``kind`` (``""`` when that is not a string). ``None`` for a
    raw value that is no executable document (no mapping, or neither ``kind`` nor the
    format id, as an FSM definition). Never raises.
    """
    if isinstance(document, ExecutableEnvelope):
        body = document.body
        if isinstance(body, WorkflowBody):
            return "workflow"
        marks = (
            body.extends,
            body.agent,
            body.options_schema.properties or None,
            body.variants or None,
        )
        strategy: object = body.strategy
        metadata: Mapping[str, Any] = document.metadata
    else:
        if not isinstance(document, Mapping):
            return None
        if "kind" in document:  # a 1.x document
            kind = document["kind"]
            return kind if isinstance(kind, str) else ""
        if document.get("schema") != "fsm-llm/executable":
            return None
        raw = _mapping(document.get("body"))
        if "initial_step_id" in raw:
            return "workflow"
        schema = _mapping(raw.get("options_schema"))
        marks = (
            raw.get("extends"),
            raw.get("agent"),
            schema.get("properties") or None,
            raw.get("variants") or None,
        )
        strategy = raw.get("strategy")
        metadata = _mapping(document.get("metadata"))
    if any(mark is not None for mark in marks):
        return "pattern"
    if strategy is not None:
        return "strategy"
    return "procedure" if "provenance" in metadata else "fsm"


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


# ---- the envelope version table (its own, like `schema.FIELD_VERSIONS`) ----------------------

# model -> {introduced envelope version -> its field names, space separated}
_ENVELOPE_TABLE: dict[str, dict[str, str]] = {
    "ExecutableEnvelope": {
        "2.0": (
            "schema_ schema_version id version name description contract requires "
            "capabilities lifecycle variables body metadata"
        )
    },
    "Contract": {"2.0": "inputs outputs handler_only_keys input_templates"},
    "Requires": {"2.0": "tools callables executables"},
    **PATTERN_FIELD_VERSIONS,
    **WORKFLOW_FIELD_VERSIONS,
}

#: "Model.field" -> the envelope version that introduced it. A subclass inherits the entries
#: of its bases; a test walks the models and fails on a field that has none.
ENVELOPE_FIELD_VERSIONS: dict[str, str] = {
    f"{model}.{name}": version
    for model, tiers in _ENVELOPE_TABLE.items()
    for version, names in tiers.items()
    for name in names.split()
}


def newer_envelope_fields(envelope: ExecutableEnvelope) -> tuple[SchemaFinding, ...]:
    """The fields *envelope* sets that its declared ``schema_version`` predates.

    Reads ``schema_version`` (never the author label ``version``) and walks the header models;
    ``body.fsm`` is an FSM and keeps its own ``newer_fields``. Never raises on a parsed envelope.
    """
    text = envelope.schema_version
    declared = parse_version(text)
    found: dict[tuple[str, str], SchemaFinding] = {}
    if declared is not None:
        _walk(envelope, text, declared, found)
    return tuple(found.values())


def _walk(
    model: BaseModel,
    text: str,
    declared: tuple[int, int],
    found: dict[tuple[str, str], SchemaFinding],
) -> None:
    for name in type(model).model_fields:
        field = type(model).model_fields[name]
        if name not in model.model_fields_set:
            continue
        value = getattr(model, name)
        if value is None or (
            not field.is_required()
            and value == field.get_default(call_default_factory=True)
        ):
            continue
        owner, introduced = next(
            (
                (klass.__name__, ENVELOPE_FIELD_VERSIONS[f"{klass.__name__}.{name}"])
                for klass in type(model).__mro__
                if f"{klass.__name__}.{name}" in ENVELOPE_FIELD_VERSIONS
            ),
            (type(model).__name__, None),
        )
        parsed = parse_version(introduced)
        if parsed is not None and parsed > declared:
            found.setdefault(
                (owner, name), SchemaFinding(owner, name, str(introduced), text)
            )
            continue
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, BaseModel):
                _walk(child, text, declared, found)


# ---- the generated schema -------------------------------------------------------------------


def executable_json_schema() -> dict[str, Any]:
    """The JSON Schema of ``ExecutableEnvelope`` (a ``oneOf`` over the two body shapes)."""
    return ExecutableEnvelope.model_json_schema()


def schema_text() -> str:
    """The canonical text of the shipped schema: sorted keys, indent 2, ASCII, one newline."""
    return (
        json.dumps(
            executable_json_schema(), indent=2, sort_keys=True, ensure_ascii=True
        )
        + "\n"
    )


# ---- placeholders (read by the envelope validator, so they stay with the models) ------------


def scan_placeholders(node: Any) -> tuple[set[str], set[str]]:
    """``(names in string leaves, names in dict keys)`` of the ``{{name}}`` placeholders in *node*."""
    leaves: set[str] = set()
    keys: set[str] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            leaves.update(_PLACEHOLDER.findall(current))
        elif isinstance(current, Mapping):
            for key, item in current.items():
                if isinstance(key, str):
                    keys.update(_PLACEHOLDER.findall(key))
                stack.append(item)
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
    return leaves, keys
