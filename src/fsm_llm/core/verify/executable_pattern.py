"""The rules ``load_executable`` adds for a ``pattern`` document.

``executable`` runs the load sequence; the pattern rules live here as pure functions
that return problem lines. V2 checks the DEFAULT instance and the one with EVERY
variant applied. V3 holds the ``hitl`` capability and a ``call`` or ``parallel`` state
that sets ``approval_required`` equal. V4 lets only a declared ``{{variable}}`` put text into
a template. V7 refuses the variants, declared options and context seed of a
model-written body.

A name that came from a document reaches a line only through ``capped_line``, and a
line never holds a value. Imported lazily, like ``executable``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from fsm_llm.core.definitions.executable import (
    Capability,
    ExecutableEnvelope,
    GraphBody,
    InstantiationError,
)
from fsm_llm.core.definitions.executable_instance import instantiate_body
from fsm_llm.core.definitions.expand import (
    TEMPLATE_KEY,
    TEMPLATE_SYNTAX_KEYS,
    option_reads,
)
from fsm_llm.text import capped_line
from fsm_llm.text import shown as _shown

__all__ = [
    "TEXT_KEYS",
    "PatternInstances",
    "build_instances",
    "hitl_problems",
    "hole_text_problems",
    "model_problems",
    "template_problems",
]

#: The keys under which a string is instruction or persona text that a model reads. An
#: expression may not put a free-text option under one of them (V4). Closed on purpose: a
#: field that is added to the definition models and read by a prompt joins this tuple.
#: ``persona`` and ``instructions`` are also the text keys of a ``roles`` entry, so an option
#: under a role is refused by the same scan.
TEXT_KEYS = (
    "description",
    "conversation",
    "purpose",
    "persona",
    "instructions",
    "extraction_instructions",
    "response_instructions",
)


@dataclass(frozen=True)
class PatternInstances:
    """The FSM dicts a pattern is checked on (V2) and the lines that building them produced."""

    default: dict[str, Any] | None = None
    every_variant: dict[str, Any] | None = None
    problems: list[str] = field(default_factory=list)

    def bodies(self) -> list[dict[str, Any]]:
        """Every instance that could be built, default first."""
        return [b for b in (self.default, self.every_variant) if b is not None]


def _why(error: Exception) -> str:
    # an InstantiationError message never holds a value; any other error shows its type only
    if isinstance(error, InstantiationError):
        return capped_line(str(error), 300)
    return f"({type(error).__name__})"


def build_instances(
    envelope: ExecutableEnvelope, variables: Mapping[str, str] | None
) -> PatternInstances:
    """V2: the default instance and the every-variant instance of *envelope*.

    The default instance takes every option default; the other applies EVERY
    variant once, in declaration order. *variables* ``None`` leaves each declared
    ``{{name}}`` as its own text; a mapping fills them. Never raises: an option
    with no default, a refused variant patch or a template that does not expand is
    one ``[body]`` error line.
    """
    body = envelope.body
    values = (
        dict(variables)
        if variables is not None
        else {name: "{{" + name + "}}" for name in envelope.variables}
    )
    try:
        default = instantiate_body(envelope, variables=values)
    except (ValueError, TypeError, RecursionError) as error:
        return PatternInstances(
            problems=[f"the default instance cannot be built: {_why(error)}"]
        )
    if not body.variants:
        return PatternInstances(default=default)
    try:
        everything = instantiate_body(
            envelope, variants=tuple(body.variants), variables=values
        )
    except (ValueError, TypeError, RecursionError) as error:
        return PatternInstances(
            default=default,
            problems=[
                f"the instance with every variant applied cannot be built: {_why(error)}"
            ],
        )
    return PatternInstances(default=default, every_variant=everything)


def _has_gate_call(fsm: Mapping[str, Any] | None) -> bool:
    """True when a ``call`` or ``parallel`` state of *fsm* sets ``approval_required`` to the
    constant true: the mark of a state whose tools a run with an approver asks about."""
    states = fsm.get("states") if isinstance(fsm, Mapping) else None
    if not isinstance(states, Mapping):
        return False
    for state in states.values():
        if isinstance(state, Mapping) and (
            state.get("call") is not None or state.get("parallel") is not None
        ):
            arrival = state.get("set")
            if (
                isinstance(arrival, Mapping)
                and arrival.get("approval_required") is True
            ):
                return True
    return False


def _gate_variants(envelope: ExecutableEnvelope) -> Iterator[dict[str, Any]]:
    """The instance of each variant that sets the mark, applied ALONE: the instance with every
    variant may have lost the state again (a variant for a run with no tools removes it)."""
    names = {name: "{{" + name + "}}" for name in envelope.variables}
    for variant, patch in envelope.body.variants.items():
        if "approval_required" in repr(patch):
            try:
                yield instantiate_body(envelope, variants=(variant,), variables=names)
            except (ValueError, TypeError, RecursionError):
                continue  # `build_instances` has said why


def hitl_problems(
    envelope: ExecutableEnvelope, bodies: Sequence[Mapping[str, Any] | None]
) -> list[str]:
    """V3: the ``hitl`` capability and a gated state agree.

    *bodies* are the template, the default instance and the every-variant instance
    (``None`` entries are skipped): the state counts when ANY of them, or the instance of
    one variant alone, has it.
    """
    # Judged on the bodies, never on a claim: do not trust `capabilities` and do not let an option decide whether the gate exists.
    # The one mark of a gate is the `approval_required` flag of a `call` or `parallel` state; the rule holds for every pattern body, not template bodies only.
    claimed = Capability.HITL in envelope.capabilities
    gated = any(_has_gate_call(b) for b in (*bodies, *_gate_variants(envelope)))
    if claimed and not gated:
        return [
            "capabilities claims hitl but no instance of the pattern has a call or "
            "parallel state that sets approval_required"
        ]
    if gated and not claimed:
        return ["a state sets approval_required but capabilities does not claim hitl"]
    return []


def _expressions_with_parent_key(
    node: Any, parent_key: str | None
) -> Iterator[tuple[Any, str | None]]:
    """``(expression, key it sits under)`` of every expression of a template in *node*.

    An expression is the value of a well-formed ``{"$": expr}`` node (judged under
    the key of its parent), the ``over`` of a ``$each`` spec and the ``$key`` of an
    object ``$each`` (under no key: they are not text). Iterative, document order;
    a malformed node is skipped (the expander refuses it).
    """
    stack: list[tuple[Any, str | None]] = [(node, parent_key)]
    while stack:
        current, key = stack.pop()
        if isinstance(current, Mapping):
            if "$" in current:
                if len(current) == 1:
                    yield current["$"], key
                continue
            pending: list[tuple[Any, str | None]] = []
            for name, child in current.items():
                if name == "$each":
                    for spec in child if isinstance(child, list) else [child]:
                        if isinstance(spec, Mapping):
                            yield spec.get("over"), None
                            pending.append((spec.get("do"), key))
                elif name == "$key":
                    yield child, None
                elif name == "$value":
                    pending.append((child, None))
                else:
                    pending.append((child, str(name)))
            stack.extend(reversed(pending))
        elif isinstance(current, list):
            stack.extend((child, key) for child in reversed(current))


def _option_reads_of(expression: Any) -> list[str]:
    try:
        return option_reads(expression)
    except ValueError:  # a malformed tree: the expander refuses it with its own code
        return []


def hole_text_problems(body: GraphBody) -> list[str]:
    """V4: one line per expression of a free-text option that sits under a text key.

    A string option with no ``enum`` is text the caller chose: only a declared
    ``{{variable}}`` may put text into instruction or persona text. An ``enum``
    string is a vocabulary the author listed and may sit anywhere. An op of a
    variant is judged with the last segment of its ``path`` as the key of its ``value``.
    """
    properties = body.options_schema.properties
    nodes: list[tuple[Any, str | None, str]] = [(body.fsm, None, "fsm")]
    for variant, ops in body.variants.items():
        for op in ops:
            path = op.get("path")
            leaf = path.rsplit("/", 1)[-1] if isinstance(path, str) else None
            nodes.append((op.get("value"), leaf, f"variant {_shown(variant)}"))
    problems = []
    for node, leaf, where in nodes:
        for expression, key in _expressions_with_parent_key(node, leaf):
            for name in _option_reads_of(expression):
                spec = properties.get(name)
                if (
                    spec is not None
                    and spec.type == "string"
                    and spec.enum is None
                    and key in TEXT_KEYS
                ):
                    problems.append(
                        f"the expression of option {_shown(name)} sits under {key!r} in "
                        f"{where}: only a declared {{{{variable}}}} may put text into "
                        "instruction text"
                    )
    return list(dict.fromkeys(problems))


#: The ``$`` keys that are data in a body with no template header: JSON Schema keywords of a
#: tool schema written literally.
_SCHEMA_KEYWORDS = frozenset({"$ref", "$defs", "$schema", "$id", "$anchor", "$comment"})


def _dollar_problems(fsm: Any, variants: Any) -> list[str]:
    """One line per ``$`` key of a pattern body that is no template syntax of it.

    A body with a ``template`` header has the syntax of the expander and nothing
    else; a body with none has no syntax at all, only the JSON Schema keywords as
    data. A variant is read through the value of its ops and the segments of their
    paths. Takes the two raw members of a body and never raises on a JSON value.
    """
    if not isinstance(fsm, Mapping):
        return []
    # Judge a body with no header too, and every `$` key: a stray `$` node would otherwise load and reach the model as data.
    allowed = TEMPLATE_SYNTAX_KEYS if TEMPLATE_KEY in fsm else _SCHEMA_KEYWORDS
    nodes: list[tuple[Any, str]] = [(fsm, "fsm")]
    for variant, ops in variants.items() if isinstance(variants, Mapping) else ():
        for op in ops if isinstance(ops, list) else ():
            if not isinstance(op, Mapping):
                continue
            planted = {part: None for part in str(op.get("path", "")).split("/")}
            nodes += [
                (planted, f"variant {_shown(variant)}"),
                (op.get("value"), f"variant {_shown(variant)}"),
            ]
    problems = []
    for node, where in nodes:
        stack = [node]
        while stack:
            current = stack.pop()
            if isinstance(current, Mapping):
                for key, value in current.items():
                    if not str(key).startswith("$") or key in allowed:
                        continue
                    named = len(current) == 1 and isinstance(value, str)
                    named = named and value.isidentifier()
                    option = capped_line(value, 64) if named else "NAME"
                    problems.append(
                        f"the key {_shown(key)} in {where} is no template syntax here: an "
                        f'option value is written {{"$": {{"var": "options.{option}"}}}} '
                        'in a body with a "template": {"id": ...} header'
                    )
                stack.extend(reversed(list(current.values())))
            elif isinstance(current, list):
                stack.extend(reversed(current))
    return list(dict.fromkeys(problems))


def template_problems(body: GraphBody) -> list[str]:
    """The template syntax of a body: stray ``$`` keys, the header, the options it reads.

    A body with no ``template`` header has only the lines of ``_dollar_problems``.
    Else one line for a header that is not exactly ``{id}`` (the options of a
    pattern are its ``options_schema``, never a second declaration) and one per
    expression that reads an option the schema does not declare. Static, so it
    holds when the default instance cannot be built.
    """
    fsm = body.fsm
    problems = _dollar_problems(body.fsm, body.variants)
    if not isinstance(fsm, Mapping) or TEMPLATE_KEY not in fsm:
        return problems
    header = fsm[TEMPLATE_KEY]
    if not isinstance(header, Mapping) or set(header) != {"id"}:
        problems.append(
            "the template header is {id}: the options of a pattern are its options_schema"
        )
    declared = set(body.options_schema.properties)
    nodes = [(fsm, "fsm")] + [
        (op.get("value"), f"variant {_shown(variant)}")
        for variant, ops in body.variants.items()
        for op in ops
    ]
    for node, where in nodes:
        for expression, _key in _expressions_with_parent_key(node, None):
            problems += [
                f"an expression of the template in {where} reads the option "
                f"{_shown(name)}, which options_schema does not declare"
                for name in _option_reads_of(expression)
                if name not in declared
            ]
    return list(dict.fromkeys(problems))


def model_problems(envelope: ExecutableEnvelope) -> list[str]:
    """V7: what a graph body written by a model may not carry."""
    # Judge the content and read no claim, with no early return: never refuse the kind as a whole or drop a field because another was refused.
    if not isinstance(envelope.body, GraphBody):
        return []
    body = envelope.body
    problems: list[str] = []
    if body.variants:
        problems.append(
            "body.variants is set: a variant is selected by the code that runs a "
            "template, never by a model's document"
        )
    if body.options_schema.properties:
        problems.append(
            "body.options_schema declares options: an option is a template feature, "
            "never a model's"
        )
    if body.agent is not None and body.agent.context_seed:
        problems.append("body.agent.context_seed is set: a seed reaches the driver")
    return problems
