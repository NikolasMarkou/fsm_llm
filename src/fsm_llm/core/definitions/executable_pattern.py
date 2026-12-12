"""The graph body of an executable: an FSM, or a template with options, variants and agent data.

``GraphBody`` holds exactly one of ``fsm`` and ``extends`` (the id of a base pattern),
``options_schema`` and ``options`` (the typed values a caller may give, and their defaults),
``variants`` (named RFC 6902 patches), ``agent`` (how an agent runs the FSM) and ``strategy``
(how reasoning selects and reads it). A body that carries template fields or ``agent`` is a
pattern; ``executable.adapter_label`` says which. This module holds the models and the pure
functions that turn a body and its options into a fresh FSM dict. The envelope class is in
``executable``, which imports this module, and the instantiation entry points in
``executable_instance``, which turns ``PatternBodyError`` into ``InstantiationError``. This
module imports neither.

The template:

- An option reaches the FSM one way only: a ``body.fsm`` with a ``template`` header reads it
  by an expression, ``{"$": {"var": "options.<name>"}}`` (``core.definitions.expand``). A
  ``{{name}}`` variable is a different, text-only channel.
- ``options_schema`` is a closed subset (``OptionSpec``): ``string``, ``integer``,
  ``number``, ``boolean`` and ``array``; the entries of an array are scalars, FLAT objects
  (scalar ``properties``, every one required, no extra key) or ``json`` (any NESTED JSON
  value up to ``MAX_JSON_DEPTH`` levels and ``MAX_JSON_NODES`` values). Bounds are
  ``minimum``, ``maximum``, ``maxLength``, ``maxItems`` and ``enum``; there is no ``$ref``
  and no top-level ``object``. Values are checked strictly (a bool is no integer), and an
  option with no entry in ``options`` has no default and is required.
- ``variants`` are chosen only by the caller of ``instantiate_body``, never by an option,
  and applied one patch each in DECLARATION order, before anything is filled or expanded.

Interface contract:

- ``resolve_options(body, given) -> dict``: every option (given, else default), validated;
  ``given`` is never mutated.
- ``apply_variants(body, selected) -> dict``: a new dict when a variant ran, else
  ``body.fsm`` itself (read only).

The walks are iterative. Refusals are ``PatternBodyError`` (an ``FSMError`` and a
``ValueError``) with a message that names options, variants and paths, never a value. Lazy:
nothing at ``import fsm_llm`` loads this module.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from fsm_llm.constants import has_internal_prefix, is_forbidden_context_entry
from fsm_llm.text import capped_line

from .errors import FSMError
from .limits import EXECUTABLE_MAX_ITEMS, EXECUTABLE_NAME_MAX_LENGTH
from .patch import JsonPatchError, apply_json_patch

__all__ = [
    "PATTERN_FIELD_VERSIONS",
    "AgentBlock",
    "GraphBody",
    "ItemSpec",
    "OptionSpec",
    "OptionsSchema",
    "PatternBodyError",
    "PropertySpec",
    "StrategyDecl",
    "apply_variants",
    "resolve_options",
]

MAX_OPTIONS = 64
MAX_VARIANTS = 16
MAX_OPTION_TEXT_CHARS = 10_000  # longest string option, and the cap of ``maxLength``
MAX_OPTION_ITEMS = 256  # most entries of a list option, and the cap of ``maxItems``
MAX_ITEM_PROPERTIES = (
    16  # most properties of the object entries of a list option (D-016)
)
MAX_JSON_DEPTH = 24  # levels of one ``json`` entry (D-021)
MAX_JSON_NODES = 20_000  # values of one ``json`` entry, containers included
MAX_VARIANT_OPS = 64
MAX_VARIANT_CHARS = 200_000
_MAX_PROBLEMS = 10  # lines one scan reports
_SHOWN_CHARS = 60

_NAME_PATTERN = r"^[a-z][a-z0-9_]*$"
_OPTION_NAME = re.compile(_NAME_PATTERN)
_Name = Annotated[str, Field(min_length=1, max_length=EXECUTABLE_NAME_MAX_LENGTH)]
_Names = Annotated[list[_Name], Field(max_length=EXECUTABLE_MAX_ITEMS)]
_OptionName = Annotated[str, Field(pattern=_NAME_PATTERN, max_length=64)]
_Scalar = str | int | float | bool | None
#: A float that is a number of the format: NaN and +-Infinity are refused (the model-origin and
#: JSON rules already say "finite"; ``json.loads`` of a file still reads the literals).
_FiniteFloat = Annotated[StrictFloat, Field(allow_inf_nan=False)]


#: The entry types an ``enum`` of each scalar option type may hold (a bool never reaches this
#: table: the ``enum`` field's own union holds no bool and refuses it first).
_ENUM_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
}


class PatternBodyError(FSMError, ValueError):
    """A pattern template, option or variant was refused (the message never holds a value)."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _shown(text: object) -> str:
    return repr(capped_line(text, _SHOWN_CHARS))


# ---- the options subset ---------------------------------------------------------------------


class _ScalarSpec(_Model):
    """The bounds one scalar value may carry; which apply depends on ``type``."""

    minimum: StrictInt | StrictFloat | None = Field(None, allow_inf_nan=False)
    maximum: StrictInt | StrictFloat | None = Field(None, allow_inf_nan=False)
    maxLength: int | None = Field(None, ge=0, le=MAX_OPTION_TEXT_CHARS)
    enum: list[StrictStr | StrictInt | _FiniteFloat] | None = Field(
        None, min_length=1, max_length=EXECUTABLE_MAX_ITEMS
    )

    def _check_bounds(self, kind: str) -> None:
        numeric = kind in ("integer", "number")
        if (self.minimum is not None or self.maximum is not None) and not numeric:
            raise ValueError("minimum and maximum bound an integer or a number")
        if self.maxLength is not None and kind != "string":
            raise ValueError("maxLength bounds a string")
        if self.enum is not None and kind == "boolean":
            raise ValueError("enum does not apply to a boolean")
        if self.enum is not None:
            accepted = _ENUM_TYPES[kind]
            for entry in self.enum:
                # An entry matches by exact type, so one its own type never takes is dead.
                if not isinstance(entry, accepted):
                    raise ValueError(
                        f"an enum entry of type {type(entry).__name__} can never "
                        f"match a {kind} option"
                    )
        low, high = self.minimum, self.maximum
        if low is not None and high is not None and low > high:
            raise ValueError("minimum is above maximum")
        if self.enum is not None:
            # The value check itself (one source of truth) says which entry its bounds refuse.
            bounded = TypeAdapter(self._bounded_annotation(kind))
            for entry in self.enum:
                try:
                    bounded.validate_python(entry)
                except ValidationError:
                    raise ValueError(
                        f"an enum entry of type {type(entry).__name__} is outside the "
                        f"bounds of its {kind} option, so it can never match"
                    ) from None

    def _bounded_annotation(self, kind: str) -> Any:
        """The annotation of a ``kind`` value with its bounds and without the ``enum`` list."""
        base: Any
        if kind == "string":
            # maxLength 0 is a bound (the empty text only), not "unset": test ``is None``.
            limit = MAX_OPTION_TEXT_CHARS if self.maxLength is None else self.maxLength
            base = Annotated[StrictStr, Field(max_length=limit)]
        elif kind == "boolean":
            base = StrictBool
        else:
            number = StrictInt if kind == "integer" else _FiniteFloat | StrictInt
            base = Annotated[number, Field(ge=self.minimum, le=self.maximum)]
        return base

    def scalar_annotation(self, kind: str) -> Any:
        base = self._bounded_annotation(kind)
        if self.enum is not None:
            allowed = self.enum

            def _listed(value: Any) -> Any:
                if not any(type(value) is type(a) and value == a for a in allowed):
                    raise ValueError("not one of the listed values")
                return value

            base = Annotated[base, AfterValidator(_listed)]
        return base


class PropertySpec(_ScalarSpec):
    """One property of an object entry (D-016): a scalar type and its bounds."""

    type: Literal["string", "integer", "number", "boolean"]

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        self._check_bounds(self.type)
        return self


def _json_entry(value: Any) -> Any:
    """*value* as a deep copy when it is bounded JSON, else ``ValueError``.

    Object keys are text, numbers are finite, and there is nothing but dict, list, text,
    number, boolean and null; at most ``MAX_JSON_DEPTH`` levels and ``MAX_JSON_NODES``
    values. One iterative walk.
    """
    stack = [(value, 1)]
    nodes = 0
    while stack:
        node, level = stack.pop()
        nodes += 1
        if nodes > MAX_JSON_NODES:
            raise ValueError("a json entry has too many values")
        if isinstance(node, (dict, list)):
            if level > MAX_JSON_DEPTH:
                raise ValueError("a json entry nests too deep")
            if isinstance(node, dict):
                if any(type(key) is not str for key in node):
                    raise ValueError("a json object has text keys")
                node = list(node.values())
            stack.extend((child, level + 1) for child in node)
        elif isinstance(node, float):
            if not math.isfinite(node):
                raise ValueError("a json number is finite")
        elif not (node is None or isinstance(node, (str, int))):
            raise ValueError("not a json value")
    return copy.deepcopy(value)


class ItemSpec(_ScalarSpec):
    """The entries of an ``array`` option: one scalar type and its bounds, a flat object or JSON.

    ``type = "object"`` declares ``properties`` (at most ``MAX_ITEM_PROPERTIES``, scalar only, no
    nesting): an entry is an object with exactly those keys, each required (D-016). ``type =
    "json"`` declares nothing: an entry is any bounded nested JSON value (D-021).
    """

    type: Literal["string", "integer", "number", "boolean", "object", "json"]
    properties: dict[_OptionName, PropertySpec] = Field(
        default_factory=dict, max_length=MAX_ITEM_PROPERTIES
    )

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        if self.type in ("object", "json"):
            if self.type == "object" and not self.properties:
                raise ValueError("an object entry declares its properties")
            if self.type == "json" and self.properties:
                raise ValueError("properties belong to an object entry")
            if (
                self.minimum is not None
                or self.maximum is not None
                or self.maxLength is not None
                or self.enum is not None
            ):
                raise ValueError("bounds of an object's values go in its properties")
        else:
            if self.properties:
                raise ValueError("properties belong to an object entry")
            self._check_bounds(self.type)
        return self

    def entry_annotation(self) -> Any:
        """The annotation that checks one entry: a scalar, a dict with exactly the properties, or JSON."""
        if self.type == "json":
            return Annotated[Any, AfterValidator(_json_entry)]
        if self.type != "object":
            return self.scalar_annotation(self.type)
        checks = {
            name: TypeAdapter(spec.scalar_annotation(spec.type))
            for name, spec in self.properties.items()
        }

        def _flat(entry: dict[str, Any]) -> dict[str, Any]:
            if set(entry) != set(checks):
                raise ValueError("an entry has exactly the declared properties")
            for name, check in checks.items():
                check.validate_python(entry[name])
            return entry

        return Annotated[dict[str, Any], AfterValidator(_flat)]


class OptionSpec(_ScalarSpec):
    """One option: a scalar, or an ``array`` of scalars (``items``)."""

    type: Literal["string", "integer", "number", "boolean", "array"]
    items: ItemSpec | None = None
    maxItems: int | None = Field(None, ge=0, le=MAX_OPTION_ITEMS)
    description: str = Field("", max_length=500)

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if self.type == "array":
            if self.items is None:
                raise ValueError("an array option declares its items")
            if (
                self.minimum is not None
                or self.maximum is not None
                or self.maxLength is not None
                or self.enum is not None
            ):
                raise ValueError("bounds of an array's entries go in items")
        else:
            if self.items is not None or self.maxItems is not None:
                raise ValueError("items and maxItems belong to an array option")
            self._check_bounds(self.type)
        return self

    def adapter(self) -> TypeAdapter[Any]:
        """The ``TypeAdapter`` that checks a value of this option (strict, bounded)."""
        if self.type == "array":
            assert self.items is not None
            entry = self.items.entry_annotation()
            cap = self.maxItems if self.maxItems is not None else MAX_OPTION_ITEMS
            listed = Annotated[list[entry], Field(max_length=cap)]  # type: ignore[valid-type]
            return TypeAdapter(listed)
        return TypeAdapter(self.scalar_annotation(self.type))


class OptionsSchema(_Model):
    """``{type: "object", properties: {name: OptionSpec}}``: the closed subset."""

    type: Literal["object"] = "object"
    properties: dict[_OptionName, OptionSpec] = Field(
        default_factory=dict, max_length=MAX_OPTIONS
    )


def check_option(name: str, spec: OptionSpec, value: object) -> Any:
    """*value* as the option *name* takes it (a copy), or ``PatternBodyError`` naming the option."""
    try:
        return spec.adapter().validate_python(value)
    except ValidationError as error:
        kinds = sorted({e["type"] for e in error.errors(include_input=False)})
        raise PatternBodyError(
            f"option {_shown(name)} is not valid ({', '.join(kinds)})"
        ) from None


# ---- the agent block and the strategy declaration --------------------------------------------


class AgentBlock(_Model):
    """How an agent runs the FSM: which keys carry the answer and the proof, and its seed."""

    answer_keys: _Names = Field(default_factory=list)
    success_keys: _Names = Field(default_factory=list)
    evidence_keys: _Names = Field(default_factory=list)
    judged: bool = False
    context_seed: dict[_Name, _Scalar | list[_Scalar]] = Field(
        default_factory=dict, max_length=EXECUTABLE_MAX_ITEMS
    )
    step_budget: int | None = Field(None, ge=1, le=10_000)

    @model_validator(mode="after")
    def _seed_is_public_data(self) -> Self:
        """A file seeds data, never a driver key or a secret (the grant is internal-prefixed)."""
        for key, value in self.context_seed.items():
            if has_internal_prefix(key) or is_forbidden_context_entry(key, value):
                raise ValueError(
                    f"context_seed key {_shown(key)} is internal or secret-looking"
                )
        return self


class StrategyDecl(_Model):
    """How reasoning selects and reads a ``strategy`` executable."""

    aliases: _Names = Field(default_factory=list)
    results: dict[_Name, _Name] = Field(
        default_factory=dict, description="orchestrator key -> key read from the FSM"
    )
    solution_key: _Name


# ---- the body -------------------------------------------------------------------------------


class GraphBody(_Model):
    """``{fsm | extends, options_schema, options, variants, agent, strategy}``.

    ``fsm`` is an object here; V2 loads and validates it as ``API`` would. A preset
    (``extends``) adds only options, and a strategy declaration never goes with a template
    field or ``agent``.
    """

    fsm: dict[str, Any] | None = Field(
        None,
        description=(
            "An FSM definition or its template, checked by the body loader and not by "
            "this schema; variants are applied to it"
        ),
    )
    extends: _Name | None = Field(
        None, description="A preset: the id of the pattern it builds on, instead of fsm"
    )
    options_schema: OptionsSchema = Field(default_factory=OptionsSchema)
    options: dict[_OptionName, Any] = Field(
        default_factory=dict,
        description="The default value of each option that has one",
        max_length=MAX_OPTIONS,
    )
    variants: dict[_OptionName, list[dict[str, Any]]] = Field(
        default_factory=dict, max_length=MAX_VARIANTS
    )
    agent: AgentBlock | None = None
    strategy: StrategyDecl | None = None

    @property
    def agent_block(self) -> AgentBlock:
        """``agent``, or the defaults when the body has none."""
        return self.agent if self.agent is not None else AgentBlock()

    @model_validator(mode="after")
    def _body_is_sound(self) -> Self:
        if (self.fsm is None) == (self.extends is None):
            raise ValueError("a graph body has exactly one of fsm and extends")
        properties = self.options_schema.properties
        if "model" in properties or "model" in self.options:
            raise ValueError("an option named 'model' is refused: one model resolver")
        template = self.variants or properties or self.agent is not None
        if self.strategy is not None and (template or self.extends is not None):
            raise ValueError(
                "a strategy declaration does not go with template fields or agent"
            )
        if self.extends is not None:  # a preset (D-033): the base owns the template
            if self.variants or self.agent is not None:
                raise ValueError("a preset adds only options")
            for name in set(self.options) & set(properties):
                check_option(name, properties[name], self.options[name])
            return self
        if unknown := sorted(set(self.options) - set(properties)):
            raise ValueError(f"options give defaults to undeclared options {unknown}")
        for name, value in self.options.items():
            check_option(name, properties[name], value)
        for name, ops in self.variants.items():
            if len(ops) > MAX_VARIANT_OPS:
                raise ValueError(f"variant {_shown(name)} has too many ops")
        return self


#: model -> {envelope version it was introduced in -> its field names}: merged into the envelope
#: table of ``executable``.
PATTERN_FIELD_VERSIONS: dict[str, dict[str, str]] = {
    "GraphBody": {"2.0": "fsm extends options_schema options variants agent strategy"},
    "AgentBlock": {
        "2.0": (
            "answer_keys success_keys evidence_keys judged context_seed step_budget"
        )
    },
    "StrategyDecl": {"2.0": "aliases results solution_key"},
    "OptionsSchema": {"2.0": "type properties"},
    "OptionSpec": {
        "2.0": "type items minimum maximum maxLength maxItems enum description"
    },
    "ItemSpec": {"2.0": "type properties minimum maximum maxLength enum"},
    "PropertySpec": {"2.0": "type minimum maximum maxLength enum"},
}


# ---- options, variants ----- ---------------------------------------------------------------


def resolve_options(body: GraphBody, given: Mapping[str, Any] | None) -> dict[str, Any]:
    """Every option of *body*, in schema order: given value, else default, each validated.

    Raises ``PatternBodyError`` for an option that is not declared, an invalid value and an
    option with neither a value nor a default. *given* is never mutated; every value returned
    is a copy.
    """
    properties = body.options_schema.properties
    values = dict(given or {})
    if unknown := sorted(n for n in values if n not in properties):
        raise PatternBodyError(
            f"unknown option(s) {', '.join(_shown(n) for n in unknown[:5])}"
        )
    out: dict[str, Any] = {}
    missing = []
    for name, spec in properties.items():
        if name in values:
            out[name] = check_option(name, spec, values[name])
        elif name in body.options:
            out[name] = check_option(name, spec, body.options[name])
        else:
            missing.append(name)
    if missing:
        raise PatternBodyError(f"option(s) {missing} have no value and no default")
    return out


def apply_variants(body: GraphBody, selected: Sequence[str]) -> dict[str, Any]:
    """The FSM of *body* with the *selected* variants applied in declaration order.

    One ``apply_json_patch`` per variant. Returns ``body.fsm`` itself when nothing is selected
    (read only: the instantiation copies it). Raises ``PatternBodyError`` for an undeclared name or a
    refused patch (the patch code and the variant name, never text of the patch).
    """
    assert body.fsm is not None
    if bad := [n for n in selected if not isinstance(n, str)]:
        raise PatternBodyError(f"a variant name is text, got {type(bad[0]).__name__}")
    wanted = set(selected)
    if unknown := sorted(wanted - set(body.variants)):
        raise PatternBodyError(f"unknown variant(s) {[_shown(n) for n in unknown[:5]]}")
    document = body.fsm
    for name, ops in body.variants.items():
        if name in wanted:
            try:
                document = apply_json_patch(
                    document, ops, max_ops=MAX_VARIANT_OPS, max_chars=MAX_VARIANT_CHARS
                )
            except JsonPatchError as error:
                at = "" if error.op is None else f" at op {error.op}"
                raise PatternBodyError(
                    f"variant {_shown(name)} was refused: {error.code}{at}"
                ) from None
    return document
